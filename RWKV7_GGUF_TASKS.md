# RWKV-7 GGUF Implementation Task List (Temporary)

## Phase 1 — Native F16/BF16 GGUF (complete; stop here for external testing)
- [x] Parse trained context from `general.name` (`ctx<N>`) and validate against GGUF `rwkv7.context_length` and circuit `hard_context_limit`.
- [x] Enforce native low-precision source policy: pass BF16 or F16 linear/channelmix weights through unchanged with their source dtype; never recast F16 to BF16 or widen F16 weights to FP32; widen F32/F16/BF16 non-weight tensors to FP32 exactly; fail closed on unsupported/quantized source dtypes.
- [x] Preserve low-rank matrices natively: transpose and widen non-F32 sources exactly to FP32.
- [x] Remove the draft channelmix-to-BF16 dequantization path from the RWKV-7 GGUF contract and converter.
- [x] Add native F16 dense decode provider (`gemv_f16` map + `f16_weight_fp32_input_fp32_dot_fp32_output` contract) with exact F16→FP32 widening and FP32 activation; prefill stays on the existing `gemm_nt_f16` llama.cpp contract, and RWKV-7 uses `sequential_decode` so decode is the operative path.
- [x] Add native F16 embedding kernel/map (`embedding_forward_f16_fp32`).
- [x] Add native F16 channelmix serial provider, row primitives, parallel dispatcher, kernel map, `rwkv7_channelmix_decode_f16` contract, circuit selector, and `CK_PARALLEL_DECODE` override.
- [x] Validate tokenizer, special tokens, chat template, config, and manifest fields for F16 and BF16 GGUF.
- [x] Add synthetic BF16 and mixed F16/F32 GGUF tests covering plan-only, full conversion, manifest payload fidelity, context validation, lowering selection, and fail-closed dtype checks.
- [x] Add F16 channelmix bitwise-parity (serial vs FP32, serial vs parallel, in-place carry, macro override) tests.
- [x] Verify a 24-layer real-G1n-shaped F16 GGUF plan matches the certified manifest structure (798 entries, 146 F16 slots, low-rank transposes, synthetic layer-0 v0/v1/v2, context 65536).
- [x] Run focused RWKV-7, GGUF, ABI, contract, and interface tests; regenerate the kernel registry and numerical-coverage fixtures.

## Phase 2 — Native Q8_0 GGUF (pending)
- [ ] Pass Q8_0 linear/embedding/lm_head/channelmix tensors through unchanged.
- [ ] Add `rwkv7_channelmix_decode_q8_0` kernel map, numerical contract, circuit selector, row primitives, serial provider, and parallel dispatcher.
- [ ] Add conversion, lowering-selection, numerical parity, and serial/parallel bitwise-identity tests.

## Phase 3 — Native Q6_K GGUF (pending)
- [ ] Replace draft Q6_K-to-BF16 channelmix dequantization with native Q6_K pass-through.
- [ ] Add row-range Q6_K GEMV API, Q6_K channelmix primitives, serial provider, and parallel dispatcher.
- [ ] Add `rwkv7_channelmix_decode_q6_k` contract/map/selector and registry/fixture updates.
- [ ] Validate against local G1k/G1l/G1m Q6_K files.

## Phase 4 — Native Q4_K_M GGUF (pending)
- [ ] Support per-tensor Q4_K/Q6_K mixture and pass supported tensors through unchanged.
- [ ] Add native Q4_K channelmix provider/dispatcher, contract/map/selector.
- [ ] Add mixed-format manifest/lowering and parity tests.
