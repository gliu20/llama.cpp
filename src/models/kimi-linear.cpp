#include "models.h"

#define CHUNK_SIZE 64

llm_build_kimi_linear::llm_build_kimi_linear(const llama_model & model, const llm_graph_params & params) :
    llm_build_qwen3next_ops(model, params) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.embed_tokens", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * causal_mask =
        ggml_tri(ctx0, ggml_fill_inplace(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ubatch.n_seq_tokens, ubatch.n_seq_tokens), 1.0f),
                    GGML_TRI_TYPE_LOWER);

    ggml_tensor * identity = ggml_diag(ctx0, ggml_fill_inplace(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, ubatch.n_seq_tokens), 1.0f));

    ggml_build_forward_expand(gf, causal_mask);
    ggml_build_forward_expand(gf, identity);

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recurrent(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, causal_mask, identity, il);
        } else {
            // Full attention layer (MLA - Multi-Latent Attention)
            // Kimi uses MLA for full attention layers
            cur = build_layer_attn_mla(inp->get_attn(), cur, inp_pos, il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // FFN layer (MoE or dense) - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_moe", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    // Final norm
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llm_build_kimi_linear::build_layer_attn_mla(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    // MLA logic adapted from DeepSeek-V2/V3
    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla;
    const int64_t n_embd_head_qk_rope = hparams.n_rot;
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank = hparams.n_lora_kv;

    // Standard scaling for attention
    const float kq_scale = 1.0f / sqrtf(float(n_embd_head_k));

    ggml_tensor * q = ggml_mul_mat(ctx0, model.layers[il].wq_a, cur);
    cb(q, "q", il);

    // split into {n_embd_head_qk_nope, n_head, n_tokens}
    ggml_tensor * q_nope =
        ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens, ggml_row_size(q->type, n_embd_head_k),
                     ggml_row_size(q->type, n_embd_head_k) * n_head, 0);
    cb(q_nope, "q_nope", il);

    // and {n_embd_head_qk_rope, n_head, n_tokens}
    ggml_tensor * q_pe = ggml_view_3d(
        ctx0, q, n_embd_head_qk_rope, n_head, n_tokens, ggml_row_size(q->type, n_embd_head_k),
        ggml_row_size(q->type, n_embd_head_k) * n_head, ggml_row_size(q->type, n_embd_head_qk_nope));
    cb(q_pe, "q_pe", il);

    ggml_tensor * kv_cmpr_pe = ggml_mul_mat(ctx0, model.layers[il].wkv_a_mqa, cur);
    cb(kv_cmpr_pe, "kv_cmpr_pe", il);

    // Kimi MLA: kv_a_layernorm
    // Split into k_pass (kv_cmpr) and k_rot (k_pe)
    // The model code says:
    // compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    // k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    // k_pass = self.kv_b_proj(self.kv_a_layernorm(k_pass)).view(key_shape).transpose(1, 2)

    // In GGML, build_lora_mm handles wkv_a_mqa
    // The tensor layout (from conversion) should be [qk_rope_head_dim + kv_lora_rank, ...]
    // Note: modeling_kimi.py splits into [kv_lora_rank, qk_rope_head_dim]
    // so kv_lora_rank comes FIRST in the tensor, then qk_rope_head_dim.

    // Check convert_hf_to_gguf mappings.
    // If convert script handles it correctly, I should assume standard ordering or check implementation details.
    // DeepSeek implementation assumes:
    // kv_cmpr = view(kv_cmpr_pe, kv_lora_rank, ...)
    // k_pe = view(kv_cmpr_pe, n_embd_head_qk_rope, ..., offset=kv_lora_rank)

    // Kimi: split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim])
    // So indices 0..kv_lora_rank-1 are kv_cmpr
    // Indices kv_lora_rank..end are k_pe

    // {kv_lora_rank, n_tokens}
    ggml_tensor * kv_cmpr =
        ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                     ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    cb(kv_cmpr, "kv_cmpr", il);

    // {n_embd_head_qk_rope, 1, n_tokens}
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
                                      ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                      ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
                                      ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
    cb(k_pe, "k_pe", il);

    // Kimi applies layernorm to kv_cmpr (k_pass) BEFORE projection
    // self.kv_b_proj(self.kv_a_layernorm(k_pass))
    kv_cmpr = build_norm(kv_cmpr, model.layers[il].attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr_norm", il);

    // Apply RoPE
    q_pe = ggml_rope_ext(ctx0, q_pe, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                         ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q_pe, "q_pe", il);

    k_pe = ggml_rope_ext(ctx0, k_pe, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                         ext_factor, attn_factor, beta_fast, beta_slow);
    cb(k_pe, "k_pe", il);

    // MLA logic
    // {n_embd_head_qk_nope, n_tokens, n_head}
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    cb(q_nope, "q_nope_perm", il);

    // We assume absorption optimization is possible if we are doing inference.
    // Kimi code: k_pass = self.kv_b_proj(k_pass)
    // Then splits k_pass into k_nope and value_states

    // In DeepSeek logic (with absorption):
    // q_nope_absorbed = wk_b @ q_nope
    // This effectively combines the query projection and the key up-projection.
    // If we use this optimization, we don't project kv_cmpr with wk_b directly.

    // {n_embd_head_qk_nope, kv_lora_rank, n_head} x {n_embd_head_qk_nope, n_tokens, n_head}
    // wk_b in GGML is usually transposed or handled such that mul_mat works.
    // In DeepSeek: q_nope_absorbed = ggml_mul_mat(ctx0, model.layers[il].wk_b, q_nope);

    // Note: Kimi's wk_b projects from kv_lora_rank to num_heads * (q_head_dim - rope + v_head_dim)
    // i.e., it outputs k_nope + v
    // DeepSeek optimization relies on the fact that we can project Q instead of K.
    // Score = Q @ K.T = (Q_nope @ K_nope.T) + (Q_pe @ K_pe.T)
    // K_nope = KV_compressed @ W_UK
    // Score_nope = Q_nope @ (KV_compressed @ W_UK).T = Q_nope @ W_UK.T @ KV_compressed.T
    // = (Q_nope @ W_UK.T) @ KV_compressed.T
    // So we can project Q_nope by W_UK.T.

    // However, W_UK (wk_b) also produces V.
    // V = KV_compressed @ W_UV
    // We need V separately.

    // So:
    // 1. Calculate Q_absorbed = Q_nope @ W_UK.T
    // 2. Calculate V = KV_compressed @ W_UV
    // 3. K_compressed acts as the "Key" for the absorbed Q.

    // But `model.layers[il].wk_b` in existing GGML DeepSeek impl seems to cover only the K part?
    // Or does it?
    // In `llm_build_deepseek2`:
    // q_nope_absorbed = ggml_mul_mat(ctx0, model.layers[il].wk_b, q_nope);
    // Vcur = kv_cmpr; (so V is just the compressed latent?)
    // build_attn(..., wv_b, ...)
    // It passes `wv_b` to `build_attn`. `build_attn` must handle the value projection (decompression) at the end if provided.

    // Kimi's `kv_b_proj` outputs both K_nope and V.
    // If we split `kv_b_proj` into `wk_b` (for K_nope) and `wv_b` (for V), we can use the DeepSeek logic.
    // Convert script should handle this splitting.

    ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, model.layers[il].wk_b, q_nope);
    cb(q_nope_absorbed, "q_nope_absorbed", il);

    // {kv_lora_rank, n_head, n_tokens}
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
    cb(q_nope_absorbed, "q_nope_absorbed_perm", il);

    // {n_embd_head_qk_rope + kv_lora_rank, n_head, n_tokens}
    ggml_tensor * Qcur = ggml_concat(ctx0, q_pe, q_nope_absorbed, 0);
    cb(Qcur, "Qcur", il);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    cb(kv_cmpr, "kv_cmpr_reshape", il);

    // {n_embd_head_qk_rope + kv_lora_rank, 1, n_tokens}
    ggml_tensor * Kcur = ggml_concat(ctx0, k_pe, kv_cmpr, 0);
    cb(Kcur, "Kcur", il);

    // {kv_lora_rank, 1, n_tokens}
    ggml_tensor * Vcur = kv_cmpr;
    cb(Vcur, "Vcur", il);

    // Pass wv_b (value up-projection) to build_attn to handle V decompression
    cur = build_attn(inp,
            model.layers[il].wo, NULL,
            Qcur, Kcur, Vcur, nullptr, nullptr, model.layers[il].wv_b, kq_scale, il);

    return cur;
}

ggml_tensor * llm_build_kimi_linear::build_delta_net_chunking_vector(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * beta,
        ggml_tensor * state,
        ggml_tensor * causal_mask,
        ggml_tensor * identity,
        int           il) {
    GGML_ASSERT(ggml_is_contiguous(q));
    GGML_ASSERT(ggml_is_contiguous(k));
    GGML_ASSERT(ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(g));
    GGML_ASSERT(ggml_is_contiguous(beta));
    GGML_ASSERT(ggml_is_contiguous(state));

    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(v->ne[2] == n_tokens);
    GGML_ASSERT(k->ne[2] == n_tokens);

    GGML_ASSERT(g->ne[0] == S_k && g->ne[1] == H_k && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(beta->ne[0] == 1 && beta->ne[1] == H_k && beta->ne[2] == n_tokens && beta->ne[3] == n_seqs);

    // Permute q, k, v, g to {S, T, H, Seq}
    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);
    g = ggml_permute(ctx0, g, 0, 2, 1, 3);
    beta = ggml_permute(ctx0, beta, 0, 2, 1, 3);

    state = ggml_reshape_4d(ctx0, state, S_v, S_v, H_v, n_seqs);

    const bool use_qk_l2norm = true;
    if (use_qk_l2norm) {
        const float eps_norm = hparams.f_norm_rms_eps;
        q = ggml_l2_norm(ctx0, q, eps_norm);
        k = ggml_l2_norm(ctx0, k, eps_norm);
    }

    const float scale = 1.0f / sqrtf(S_v);
    q = ggml_scale(ctx0, q, scale);
    beta = ggml_sigmoid(ctx0, beta);

    // beta broadcast to {S, T, H, Seq}
    beta = ggml_repeat_4d(ctx0, beta, S_v, 1, 1, 1);

    ggml_tensor * causal_diag_mask = ggml_add(ctx0, causal_mask, identity);

    const int64_t chunk_size = CHUNK_SIZE;
    const int64_t pad = (chunk_size - n_tokens % chunk_size) % chunk_size;
    const int64_t n_chunks = (n_tokens + pad) / chunk_size;

    q = ggml_pad(ctx0, q, 0, 0, 0, pad);
    k = ggml_pad(ctx0, k, 0, 0, 0, pad);
    v = ggml_pad(ctx0, v, 0, 0, 0, pad);
    g = ggml_pad(ctx0, g, 0, 0, 0, pad);
    beta = ggml_pad(ctx0, beta, 0, 0, 0, pad);

    ggml_tensor * v_beta = ggml_mul(ctx0, v, beta);
    ggml_tensor * k_beta = ggml_mul(ctx0, k, beta);

    ggml_tensor * chunked_mask =
        ggml_view_4d(ctx0, causal_mask, chunk_size,
                chunk_size,         causal_mask->ne[2], causal_mask->ne[3],
                causal_mask->nb[1], causal_mask->nb[2], causal_mask->nb[3], 0);

    ggml_tensor * chunked_diag_mask =
        ggml_view_4d(ctx0, causal_diag_mask, chunk_size,
                chunk_size,              causal_diag_mask->ne[2], causal_diag_mask->ne[3],
                causal_diag_mask->nb[1], causal_diag_mask->nb[2], causal_diag_mask->nb[3], 0);

    ggml_tensor * chunked_identity =
        ggml_view_4d(ctx0, identity, chunk_size,
            chunk_size,      identity->ne[2], identity->ne[3],
            identity->nb[1], identity->nb[2], identity->nb[3], 0);

    // Reshape to {S, chunk, n_chunks, H*Seq}
    int64_t n_h_seq = H_k * n_seqs;

    auto reshape_chunk = [&](ggml_tensor * t) {
        return ggml_reshape_4d(ctx0, t, S_v, chunk_size, n_chunks, n_h_seq);
    };

    q = reshape_chunk(q);
    k = reshape_chunk(k);
    v = reshape_chunk(v);
    k_beta = reshape_chunk(k_beta);
    v_beta = reshape_chunk(v_beta);
    g = reshape_chunk(g);

    // Cumsum g along dim 1 (chunk)
    ggml_tensor * g_perm = ggml_permute(ctx0, g, 1, 0, 2, 3); // {chunk, S, ...}
    ggml_tensor * g_cumsum_perm = ggml_cumsum(ctx0, g_perm);
    ggml_tensor * g_cumsum = ggml_permute(ctx0, g_cumsum_perm, 1, 0, 2, 3); // {S, chunk, ...}

    // Decay mask construction
    ggml_tensor * g_cumsum_flat = ggml_reshape_3d(ctx0, g_cumsum, S_v, chunk_size, n_chunks * n_h_seq);
    ggml_tensor * gcs_i = ggml_reshape_4d(ctx0, g_cumsum_flat, S_v, chunk_size, 1, n_chunks * n_h_seq);
    ggml_tensor * gcs_j = ggml_reshape_4d(ctx0, g_cumsum_flat, S_v, 1, chunk_size, n_chunks * n_h_seq);

    ggml_tensor * gcs_i_bc = ggml_repeat_4d(ctx0, gcs_i, S_v, chunk_size, chunk_size, n_chunks * n_h_seq);
    ggml_tensor * gcs_j_bc = ggml_repeat_4d(ctx0, gcs_j, S_v, chunk_size, chunk_size, n_chunks * n_h_seq);

    ggml_tensor * decay_mask = ggml_sub(ctx0, gcs_j_bc, gcs_i_bc);

    ggml_tensor * diag_mask_bc = ggml_reshape_4d(ctx0, chunked_diag_mask, 1, chunk_size, chunk_size, 1);
    diag_mask_bc = ggml_repeat_4d(ctx0, diag_mask_bc, S_v, chunk_size, chunk_size, n_chunks * n_h_seq);

    decay_mask = ggml_mul(ctx0, decay_mask, diag_mask_bc);
    decay_mask = ggml_exp(ctx0, decay_mask);
    decay_mask = ggml_mul(ctx0, decay_mask, diag_mask_bc);

    // Intra-chunk attention
    // q_bc: {S, chunk, chunk}
    ggml_tensor * q_bc = ggml_reshape_4d(ctx0, q, S_v, chunk_size, 1, n_chunks * n_h_seq);
    q_bc = ggml_repeat_4d(ctx0, q_bc, S_v, chunk_size, chunk_size, n_chunks * n_h_seq);

    // k_beta_bc: {S, chunk, chunk}
    ggml_tensor * k_beta_bc = ggml_reshape_4d(ctx0, k_beta, S_v, 1, chunk_size, n_chunks * n_h_seq);
    k_beta_bc = ggml_repeat_4d(ctx0, k_beta_bc, S_v, chunk_size, chunk_size, n_chunks * n_h_seq);

    ggml_tensor * term = ggml_mul(ctx0, q_bc, k_beta_bc);
    term = ggml_mul(ctx0, term, decay_mask);

    ggml_tensor * attn = ggml_sum_rows(ctx0, term); // {1, chunk, chunk, ...}
    attn = ggml_reshape_4d(ctx0, attn, chunk_size, chunk_size, n_chunks, n_h_seq);

    ggml_tensor * chunked_mask_rs = ggml_reshape_4d(ctx0, chunked_mask, chunk_size, chunk_size, 1, 1);
    chunked_mask_rs = ggml_repeat_4d(ctx0, chunked_mask_rs, chunk_size, chunk_size, n_chunks, n_h_seq);

    attn = ggml_neg(ctx0, ggml_mul(ctx0, attn, chunked_mask_rs));

    ggml_tensor * chunked_identity_rs = ggml_reshape_4d(ctx0, chunked_identity, chunk_size, chunk_size, 1, 1);
    chunked_identity_rs = ggml_repeat_4d(ctx0, chunked_identity_rs, chunk_size, chunk_size, n_chunks, n_h_seq);

    ggml_tensor * attn_lower = ggml_mul(ctx0, attn, chunked_mask_rs);
    ggml_tensor * lhs        = ggml_sub(ctx0, chunked_identity_rs, attn_lower);
    ggml_tensor * lin_solve  = ggml_solve_tri(ctx0, lhs, attn, true, true, false);
    attn                     = ggml_mul(ctx0, lin_solve, chunked_mask_rs);
    attn                     = ggml_add(ctx0, attn, chunked_identity_rs);

    ggml_tensor * attn_T = ggml_cont(ctx0, ggml_transpose(ctx0, attn));
    ggml_tensor * v_intra = ggml_mul_mat(ctx0, v_beta, attn_T); // {S, chunk}

    // Inter-chunk recurrence
    ggml_tensor * g_last = ggml_view_4d(ctx0, g_cumsum, S_v, 1, n_chunks, n_h_seq,
                                        g_cumsum->nb[1], g_cumsum->nb[2], g_cumsum->nb[3],
                                        ggml_element_size(g_cumsum) * S_v * (chunk_size - 1));
    ggml_tensor * g_last_exp = ggml_exp(ctx0, g_last);

    ggml_tensor * g_last_bc = ggml_repeat_4d(ctx0, g_last, S_v, chunk_size, n_chunks, n_h_seq);
    ggml_tensor * g_diff = ggml_sub(ctx0, g_last_bc, g_cumsum);
    ggml_tensor * g_diff_exp = ggml_exp(ctx0, g_diff);

    ggml_tensor * k_decayed = ggml_mul(ctx0, k, g_diff_exp); // {S, chunk, ...}

    // State contribution: K V^T
    ggml_tensor * state_contribution = ggml_mul_mat(ctx0, k_decayed, v);

    // Recurrent scan
    ggml_tensor * new_state = ggml_dup(ctx0, state);
    new_state = ggml_reshape_3d(ctx0, new_state, S_v, S_v, n_h_seq);

    ggml_tensor * core_attn_out = nullptr;

    for (int i = 0; i < n_chunks; ++i) {
        ggml_tensor * v_intra_chunk = ggml_view_3d(ctx0, v_intra, S_v, chunk_size, n_h_seq,
            v_intra->nb[1], v_intra->nb[2], i * v_intra->nb[2]);

        ggml_tensor * contrib_chunk = ggml_view_3d(ctx0, state_contribution, S_v, S_v, n_h_seq,
            state_contribution->nb[1], state_contribution->nb[2], i * state_contribution->nb[2]);

        ggml_tensor * g_last_exp_chunk = ggml_view_3d(ctx0, g_last_exp, S_v, 1, n_h_seq,
            g_last_exp->nb[1], g_last_exp->nb[2], i * g_last_exp->nb[2]);

        ggml_tensor * q_chunk = ggml_view_3d(ctx0, q, S_v, chunk_size, n_h_seq,
            q->nb[1], q->nb[2], i * q->nb[2]);

        ggml_tensor * g_cumsum_chunk = ggml_view_3d(ctx0, g_cumsum, S_v, chunk_size, n_h_seq,
            g_cumsum->nb[1], g_cumsum->nb[2], i * g_cumsum->nb[2]);

        ggml_tensor * q_decay = ggml_mul(ctx0, q_chunk, ggml_exp(ctx0, g_cumsum_chunk));

        ggml_tensor * attn_inter = ggml_mul_mat(ctx0, q_decay, new_state);

        ggml_tensor * chunk_out = ggml_add(ctx0, v_intra_chunk, attn_inter);

        if (core_attn_out == nullptr) {
            core_attn_out = chunk_out;
        } else {
            core_attn_out = ggml_concat(ctx0, core_attn_out, chunk_out, 1);
        }

        ggml_tensor * state_decayed = ggml_mul(ctx0, new_state, g_last_exp_chunk);
        new_state = ggml_add(ctx0, state_decayed, contrib_chunk);
    }

    core_attn_out = ggml_reshape_4d(ctx0, core_attn_out, S_v, n_tokens, H_v, n_seqs);
    core_attn_out = ggml_permute(ctx0, core_attn_out, 0, 2, 1, 3);
    core_attn_out = ggml_reshape_3d(ctx0, core_attn_out, S_v * H_v, n_tokens, n_seqs);

    ggml_tensor * flat_output = ggml_cont_1d(ctx0, core_attn_out, S_v * H_v * n_tokens * n_seqs);

    new_state = ggml_reshape_4d(ctx0, new_state, S_v * H_v, S_v, 1, n_seqs);
    ggml_tensor * flat_state = ggml_cont_1d(ctx0, new_state, S_v * H_v * S_v * n_seqs);

    return ggml_concat(ctx0, flat_output, flat_state, 0);
}

ggml_tensor * llm_build_kimi_linear::build_layer_attn_linear_kimi(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        ggml_tensor *        causal_mask,
        ggml_tensor *        identity,
        int                  il) {

    const auto * mctx_cur = inp->mctx;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // Load weights
    ggml_tensor * wq = model.layers[il].ssm_q;
    ggml_tensor * wk = model.layers[il].ssm_k;
    ggml_tensor * wv = model.layers[il].ssm_v;
    ggml_tensor * wg_a = model.layers[il].ssm_g_a;
    ggml_tensor * wg_b = model.layers[il].ssm_g_b;
    ggml_tensor * wf_a = model.layers[il].ssm_f_a;
    ggml_tensor * wf_b = model.layers[il].ssm_f_b;
    ggml_tensor * wb = model.layers[il].ssm_beta;
    ggml_tensor * wdt = model.layers[il].ssm_dt;
    ggml_tensor * conv_kernel = model.layers[il].ssm_conv1d;

    // Convolution
    // Update convolution state cache
    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = hparams.n_embd;
    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);

    ggml_tensor * cur_reshaped = ggml_reshape_3d(ctx0, cur, conv_channels, n_seq_tokens, n_seqs);
    cur_reshaped = ggml_permute(ctx0, cur_reshaped, 1, 0, 2, 3); // {tokens, channels, seqs}
    conv_states = ggml_permute(ctx0, conv_states, 0, 1, 2, 3); // {kernel-1, channels, seqs}

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, cur_reshaped, 0); // {kernel-1+tokens, channels, seqs}

    // Save state
    ggml_tensor * last_conv_states = ggml_view_3d(ctx0, conv_input, conv_kernel_size - 1, conv_channels, n_seqs,
        conv_input->nb[1], conv_input->nb[2], (conv_input->ne[0] - (conv_kernel_size-1))*ggml_element_size(conv_input));
    // permute back to state format
    last_conv_states = ggml_permute(ctx0, last_conv_states, 1, 0, 2, 3); // {channels, kernel-1, seqs} -> flattened
    last_conv_states = ggml_reshape_1d(ctx0, last_conv_states, (conv_kernel_size - 1) * conv_channels * n_seqs);

    ggml_tensor * state_update_target =
        ggml_view_1d(ctx0, conv_states_all, (conv_kernel_size - 1) * conv_channels * n_seqs,
                     mctx_cur->get_head() * (conv_kernel_size - 1) * conv_channels * ggml_element_size(conv_states_all));

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, last_conv_states, state_update_target));

    // Conv
    conv_input = ggml_permute(ctx0, conv_input, 1, 0, 2, 3); // {channels, time, seqs}
    ggml_tensor * cur_conv = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cur_conv = ggml_silu(ctx0, cur_conv); // activation
    cur_conv = ggml_permute(ctx0, cur_conv, 1, 0, 2, 3); // {time, channels, seqs} -> {channels, time, seqs}
    // Reshape to 2d for matmul
    cur_conv = ggml_reshape_2d(ctx0, cur_conv, conv_channels, n_seq_tokens * n_seqs);

    // Projections
    ggml_tensor * q = build_lora_mm(wq, cur_conv);
    ggml_tensor * k = build_lora_mm(wk, cur_conv);
    ggml_tensor * v = build_lora_mm(wv, cur_conv);
    ggml_tensor * beta = build_lora_mm(wb, cur_conv);

    ggml_tensor * g = build_lora_mm(wg_a, cur_conv);
    g = ggml_silu(ctx0, g);
    g = build_lora_mm(wg_b, g); // z

    ggml_tensor * alpha = build_lora_mm(wf_a, cur_conv);
    alpha = ggml_silu(ctx0, alpha);
    alpha = build_lora_mm(wf_b, alpha);

    // Add bias to alpha and softplus
    const int64_t head_dim = hparams.ssm_d_state;
    const int64_t num_heads = hparams.ssm_n_group;

    alpha = ggml_reshape_4d(ctx0, alpha, head_dim, num_heads, n_seq_tokens, n_seqs);
    ggml_tensor * dt = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, wdt, 1, num_heads, 1, 1), head_dim, num_heads, n_seq_tokens, n_seqs);
    alpha = ggml_add(ctx0, alpha, dt);
    alpha = ggml_softplus(ctx0, alpha);

    // -exp(A_log) * alpha
    ggml_tensor * a_log = model.layers[il].ssm_a; // {num_heads}
    ggml_tensor * a_val = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, a_log, 1, num_heads, 1, 1), head_dim, num_heads, n_seq_tokens, n_seqs);
    alpha = ggml_mul(ctx0, alpha, a_val); // This is gate 'g' for build_delta_net

    // SSM State
    ggml_tensor * ssm_states_all = mctx_cur->get_s_l(il);
    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);

    // Reshape q, k, v to 4d
    q = ggml_reshape_4d(ctx0, q, head_dim, num_heads, n_seq_tokens, n_seqs);
    k = ggml_reshape_4d(ctx0, k, head_dim, num_heads, n_seq_tokens, n_seqs);
    v = ggml_reshape_4d(ctx0, v, head_dim, num_heads, n_seq_tokens, n_seqs);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_heads, n_seq_tokens, n_seqs);

    ggml_tensor * out = build_delta_net_chunking_vector(q, k, v, alpha, beta, state, causal_mask, identity, il);

    // out contains {output, new_state}.
    // Extract output.
    int64_t out_size = head_dim * num_heads * n_seq_tokens * n_seqs;
    ggml_tensor * output = ggml_view_1d(ctx0, out, out_size, 0);
    output = ggml_reshape_2d(ctx0, output, head_dim * num_heads, n_seq_tokens * n_seqs);

    // Gated norm
    // g is Z.
    ggml_tensor * out_norm = build_norm_gated(output, model.layers[il].ssm_norm, g, il);

    // Output proj
    cur = build_lora_mm(model.layers[il].ssm_out, out_norm);

    return cur;
}
