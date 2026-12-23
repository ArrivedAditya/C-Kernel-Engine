/**
 * @file embedding_kernels_f16.c
 * @brief Token/position embedding lookup kernels for F16 weights with FP32 output
 *
 * CK-ENGINE KERNEL RULES:
 * =======================
 * 1. NO malloc/free - memory via bump allocator, pointers passed in
 * 2. NO OpenMP - parallelization at orchestrator/codegen layer
 * 3. API must define: inputs, outputs, workspace, and memory layouts
 * 4. Pure computation - deterministic, no side effects
 *
 * The stored F16 table is widened exactly to FP32 before the optional position
 * add. No activation rounding is introduced here; the FP32 stream remains the
 * same one produced by the FP32 embedding provider.
 */

#include <stdint.h>
#include <string.h>

#include "ckernel_quant.h" /* ck_fp16_to_fp32 */
#include "ckernel_engine.h"

void embedding_forward_f16_fp32(const int32_t *token_ids,
                                int token_count,
                                int vocab_size,
                                const uint16_t *token_embeddings,
                                const float *pos_embeddings,
                                float *output,
                                int embed_dim,
                                int aligned_embed_dim,
                                int context_window,
                                int add_pos)
{
    if (!token_ids || !token_embeddings || !output) {
        return;
    }

    int tokens = token_count;
    if (tokens < 0) tokens = 0;
    if (tokens > context_window) tokens = context_window;

    for (int t = 0; t < tokens; ++t) {
        int id = token_ids[t];
        if (id < 0 || id >= vocab_size) {
            id = 0;
        }

        const uint16_t *tok = token_embeddings + (size_t)id * (size_t)aligned_embed_dim;
        const float *pos = pos_embeddings ? (pos_embeddings + (size_t)t * (size_t)aligned_embed_dim) : NULL;
        float *out = output + (size_t)t * (size_t)aligned_embed_dim;

        if (add_pos && pos) {
            for (int d = 0; d < embed_dim; ++d) {
                out[d] = ck_fp16_to_fp32((ck_half)tok[d]) + pos[d];
            }
        } else {
            for (int d = 0; d < embed_dim; ++d) {
                out[d] = ck_fp16_to_fp32((ck_half)tok[d]);
            }
        }

        for (int d = embed_dim; d < aligned_embed_dim; ++d) {
            out[d] = 0.0f;
        }
    }

    for (int t = tokens; t < context_window; ++t) {
        float *out = output + (size_t)t * (size_t)aligned_embed_dim;
        memset(out, 0, (size_t)aligned_embed_dim * sizeof(float));
    }
}
