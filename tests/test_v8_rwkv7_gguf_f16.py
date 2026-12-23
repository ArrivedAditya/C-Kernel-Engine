"""Native F16 GGUF conversion for RWKV-7 G1 checkpoints.

The real G1n FP16 GGUF stores linear/channel-mix/low-rank weights as F16 while
norms and other vectors stay F32. This test mirrors that layout: F16 source
weights must be preserved bit-for-bit, F32 sources stay F32, and the lowering
must select the native F16 decode/channelmix/embedding providers.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BF16_TEST_PATH = ROOT / "tests" / "test_v8_rwkv7_gguf_bf16.py"
CONVERTER_PATH = ROOT / "version" / "v8" / "scripts" / "convert_gguf_to_bump_v8.py"
BUILD_IR_PATH = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"


def _load_helper():
    name = "test_v8_rwkv7_gguf_bf16_helpers"
    module = sys.modules.get(name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(name, BF16_TEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


h = _load_helper()
GGML_F16 = h.GGML_F16
GGML_F32 = h.GGML_F32
GGML_Q6_K = h.GGML_Q6_K
GGML_Q8_0 = h.GGML_Q8_0
ATTN_PROJECTIONS = h.ATTN_PROJECTIONS


def _load_converter():
    name = "convert_gguf_to_bump_v8_rwkv7_f16_test"
    module = sys.modules.get(name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(name, CONVERTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _f16_model(**kwargs):
    kwargs.setdefault("linear_type", GGML_F16)
    kwargs.setdefault("channel_key_type", GGML_F16)
    kwargs.setdefault("channel_value_type", GGML_F16)
    return h._rwkv7_model(**kwargs)


G1N_LAYERS = 24
G1N_EMBED = 2048
G1N_INTERMEDIATE = 8192
G1N_VOCAB = 65536
G1N_HEAD_SIZE = 64
G1N_DECAY_RANK = 96
G1N_KEY_RANK = 96
G1N_VALUE_RANK = 64
G1N_GATE_RANK = 256
G1N_CONTEXT = 65536


def _g1n_specs():
    """Spec list mirroring the real G1n FP16 GGUF tensor layout (no payloads)."""
    specs: list[tuple[str, tuple[int, ...], int]] = []

    def add(name: str, dims: tuple[int, ...], ggml_type: int) -> None:
        specs.append((name, dims, ggml_type))

    add("token_embd.weight", (G1N_EMBED, G1N_VOCAB), GGML_F16)
    add("output.weight", (G1N_EMBED, G1N_VOCAB), GGML_F16)
    add("output_norm.weight", (G1N_EMBED,), GGML_F32)
    add("output_norm.bias", (G1N_EMBED,), GGML_F32)
    add("token_embd_norm.weight", (G1N_EMBED,), GGML_F32)
    add("token_embd_norm.bias", (G1N_EMBED,), GGML_F32)
    for layer in range(G1N_LAYERS):
        prefix = f"blk.{layer}"
        for suffix in (
            "attn_norm.weight",
            "attn_norm.bias",
            "attn_norm_2.weight",
            "attn_norm_2.bias",
            "time_mix_ln.weight",
            "time_mix_ln.bias",
        ):
            add(f"{prefix}.{suffix}", (G1N_EMBED,), GGML_F32)
        for projection in ATTN_PROJECTIONS:
            add(
                f"{prefix}.time_mix_{projection}.weight",
                (G1N_EMBED, G1N_EMBED),
                GGML_F16,
            )
        add(f"{prefix}.time_mix_w0.weight", (G1N_EMBED,), GGML_F32)
        add(
            f"{prefix}.time_mix_w1.weight",
            (G1N_EMBED, G1N_DECAY_RANK),
            GGML_F32,
        )
        add(
            f"{prefix}.time_mix_w2.weight",
            (G1N_DECAY_RANK, G1N_EMBED),
            GGML_F32,
        )
        add(f"{prefix}.time_mix_a0.weight", (G1N_EMBED,), GGML_F32)
        add(
            f"{prefix}.time_mix_a1.weight",
            (G1N_EMBED, G1N_KEY_RANK),
            GGML_F32,
        )
        add(
            f"{prefix}.time_mix_a2.weight",
            (G1N_KEY_RANK, G1N_EMBED),
            GGML_F32,
        )
        add(f"{prefix}.time_mix_v0.weight", (G1N_EMBED,), GGML_F32)
        if layer == 0:
            add(
                f"{prefix}.time_mix_v1.weight",
                (G1N_EMBED, G1N_DECAY_RANK),
                GGML_F32,
            )
            add(
                f"{prefix}.time_mix_v2.weight",
                (G1N_DECAY_RANK, G1N_EMBED),
                GGML_F32,
            )
        else:
            add(
                f"{prefix}.time_mix_v1.weight",
                (G1N_EMBED, G1N_VALUE_RANK),
                GGML_F32,
            )
            add(
                f"{prefix}.time_mix_v2.weight",
                (G1N_VALUE_RANK, G1N_EMBED),
                GGML_F32,
            )
        add(
            f"{prefix}.time_mix_g1.weight",
            (G1N_EMBED, G1N_GATE_RANK),
            GGML_F32,
        )
        add(
            f"{prefix}.time_mix_g2.weight",
            (G1N_GATE_RANK, G1N_EMBED),
            GGML_F32,
        )
        add(
            f"{prefix}.time_mix_lerp_fused.weight",
            (G1N_EMBED, 1, 1, 6),
            GGML_F32,
        )
        add(f"{prefix}.time_mix_k_k.weight", (G1N_EMBED,), GGML_F32)
        add(f"{prefix}.time_mix_k_a.weight", (G1N_EMBED,), GGML_F32)
        add(f"{prefix}.time_mix_r_k.weight", (G1N_EMBED,), GGML_F32)
        add(f"{prefix}.channel_mix_lerp_k.weight", (G1N_EMBED,), GGML_F32)
        add(
            f"{prefix}.channel_mix_key.weight",
            (G1N_EMBED, G1N_INTERMEDIATE),
            GGML_F16,
        )
        add(
            f"{prefix}.channel_mix_value.weight",
            (G1N_INTERMEDIATE, G1N_EMBED),
            GGML_F16,
        )
    return specs


def _g1n_meta() -> dict[str, object]:
    tokens = [f"tok{index}" for index in range(G1N_VOCAB)]
    return {
        "general.architecture": "rwkv7",
        "general.name": "rwkv7-g1n-1.5b-20261212-ctx65536.pth",
        "rwkv7.block_count": G1N_LAYERS,
        "rwkv7.context_length": G1N_CONTEXT,
        "rwkv7.embedding_length": G1N_EMBED,
        "rwkv7.feed_forward_length": G1N_INTERMEDIATE,
        "rwkv7.attention.layer_norm_epsilon": 1e-5,
        "rwkv7.attention.head_count": 0,
        "rwkv7.wkv.head_size": G1N_HEAD_SIZE,
        "rwkv7.attention.decay_lora_rank": G1N_DECAY_RANK,
        "rwkv7.attention.iclr_lora_rank": G1N_KEY_RANK,
        "rwkv7.attention.value_residual_mix_lora_rank": G1N_VALUE_RANK,
        "rwkv7.attention.gate_lora_rank": G1N_GATE_RANK,
        "tokenizer.ggml.model": "rwkv",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": [1] * G1N_VOCAB,
    }


def test_g1n_shaped_f16_plan_matches_certified_manifest_structure() -> None:
    """A 24-layer G1n FP16 GGUF plan must match the certified manifest shape."""
    converter = _load_converter()
    tensors = {
        name: converter.TensorInfo(name, dims, ggml_type, 0)
        for name, dims, ggml_type in _g1n_specs()
    }
    plan = converter.build_rwkv7_gguf_plan(
        tensors, _g1n_meta(), hard_context_limit=1048576
    )
    assert plan["coverage"]["unconsumed_source_tensors"] == []
    assert plan["coverage"]["total_source_tensors"] == 678
    assert plan["geometry"]["context_length"] == G1N_CONTEXT
    assert plan["geometry"]["context_source"] == "general.name:ctx"

    entries = {entry["name"]: entry for entry in plan["plan"]}
    # The certified 24-layer manifest has 798 weight entries.
    assert len(entries) == 798

    expected_fp16 = {"token_emb", "lm_head"}
    for layer in range(G1N_LAYERS):
        expected_fp16.update(
            f"rwkv7.blocks.{layer}.att.{projection}.weight"
            for projection in ATTN_PROJECTIONS
        )
        expected_fp16.update(
            {
                f"rwkv7.blocks.{layer}.ffn.key.weight",
                f"rwkv7.blocks.{layer}.ffn.value.weight",
            }
        )
    assert {
        name for name, entry in entries.items() if entry["dtype"] == "fp16"
    } == expected_fp16
    assert {
        name for name, entry in entries.items() if entry["dtype"] == "fp32"
    } == set(entries) - expected_fp16

    # Low-rank matrices are stored (rank, dim) in GGUF and transposed to
    # (dim, rank) in the certified manifest.
    assert entries["rwkv7.blocks.0.att.w1"]["shape"] == [G1N_EMBED, G1N_DECAY_RANK]
    assert entries["rwkv7.blocks.0.att.a1"]["shape"] == [G1N_EMBED, G1N_KEY_RANK]
    assert entries["rwkv7.blocks.5.att.v1"]["shape"] == [G1N_EMBED, G1N_VALUE_RANK]
    assert entries["rwkv7.blocks.0.att.g1"]["shape"] == [G1N_EMBED, G1N_GATE_RANK]
    assert entries["rwkv7.blocks.0.att.x_r"]["shape"] == [1, 1, G1N_EMBED]
    assert entries["rwkv7.blocks.0.ffn.key.weight"]["shape"] == [
        G1N_INTERMEDIATE,
        G1N_EMBED,
    ]
    assert entries["rwkv7.blocks.0.ffn.value.weight"]["shape"] == [
        G1N_EMBED,
        G1N_INTERMEDIATE,
    ]
    assert entries["token_emb"]["shape"] == [G1N_VOCAB, G1N_EMBED]

    # Layer 0 synthesizes v0/v1/v2 from the layer-0 duplicate tensors.
    for name in ("v0", "v1", "v2"):
        entry = entries[f"rwkv7.blocks.0.att.{name}"]
        assert entry["dtype"] == "fp32"


def test_gguf_contract_preserves_either_native_low_precision_dtype() -> None:
    contract = json.loads(
        (ROOT / "version" / "v8" / "model_maps" / "gguf_ck_map.json").read_text()
    )["architectures"]["rwkv7"]
    assert "blk.{L}.time_mix_receptance.weight" in contract[
        "linear_weight_patterns"
    ]
    assert "blk.{L}.channel_mix_key.weight" in contract[
        "channel_mix_bf16_patterns"
    ]
    assert "F16" in contract["notes"]
    assert "BF16" in contract["notes"]
    assert "recasts" in contract["notes"]
    assert "fail closed" in contract["notes"]


def test_f16_gguf_plan_preserves_native_f16_slots() -> None:
    converter = _load_converter()
    model = _f16_model(layers=2)
    plan = converter.build_rwkv7_gguf_plan(
        h._tensor_info_map(converter, model),
        dict(model["meta"]),
        hard_context_limit=1048576,
    )
    entries = {entry["name"]: entry for entry in plan["plan"]}

    expected_fp16 = {"token_emb", "lm_head"}
    for layer in range(2):
        expected_fp16.update(
            f"rwkv7.blocks.{layer}.att.{projection}.weight"
            for projection in ATTN_PROJECTIONS
        )
        expected_fp16.update(
            {
                f"rwkv7.blocks.{layer}.ffn.key.weight",
                f"rwkv7.blocks.{layer}.ffn.value.weight",
            }
        )
    assert {
        name for name, entry in entries.items() if entry["dtype"] == "fp16"
    } == expected_fp16
    assert {
        name for name, entry in entries.items() if entry["dtype"] == "fp32"
    } == set(entries) - expected_fp16

    # Low-rank matrices are F32 in the G1n layout and stay F32 after transpose.
    for name in (
        "rwkv7.blocks.0.att.w1",
        "rwkv7.blocks.1.att.a1",
        "rwkv7.blocks.0.att.g1",
        "rwkv7.blocks.0.att.v1",
    ):
        assert entries[name]["dtype"] == "fp32"
    assert entries["rwkv7.blocks.0.ffn.key.weight"]["shape"] == [8, 4]
    assert entries["rwkv7.blocks.0.ffn.value.weight"]["shape"] == [4, 8]


def test_mixed_f16_f32_conversion_writes_exact_payloads(tmp_path: Path) -> None:
    converter = _load_converter()
    model = _f16_model(layers=2)
    source = tmp_path / "model-f16.gguf"
    h._write_gguf(source, model)
    output = tmp_path / "weights.bump"
    manifest_path = tmp_path / "weights_manifest.json"
    result = subprocess.run(
        [
            sys.executable,
            str(CONVERTER_PATH),
            "--gguf",
            str(source),
            "--output",
            str(output),
            "--manifest-out",
            str(manifest_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads(manifest_path.read_text())
    by_name = {entry["name"]: entry for entry in manifest["entries"]}
    assert manifest["quant_summary"]["token_emb"] == "fp16"
    assert manifest["quant_summary"]["lm_head"] == "fp16"
    assert manifest["quant_summary"]["rwkv7.blocks.1.ffn.value.weight"] == "fp16"
    assert manifest["quant_summary"]["rwkv7.blocks.0.att.w1"] == "fp32"
    h._assert_manifest_payloads(output.read_bytes(), manifest, model)

    # The F16 native weights are raw copies, never recast.
    blob = output.read_bytes()
    for name in (
        "token_emb",
        "lm_head",
        "rwkv7.blocks.0.att.receptance.weight",
        "rwkv7.blocks.0.ffn.key.weight",
    ):
        entry = by_name[name]
        assert entry["dtype"] == "fp16"
        raw = blob[entry["file_offset"] : entry["file_offset"] + entry["size"]]
        assert raw == model["payloads"][entry["source_name"]], name


@pytest.mark.parametrize(
    "tensor_name,override_type,match",
    [
        (
            "blk.0.time_mix_key.weight",
            GGML_Q8_0,
            "native weight slot rwkv7.blocks.0.att.key.weight",
        ),
        (
            "blk.0.channel_mix_key.weight",
            GGML_Q6_K,
            "native weight slot rwkv7.blocks.0.ffn.key.weight",
        ),
        (
            "token_embd.weight",
            GGML_F32,
            "native weight slot token_emb",
        ),
        (
            "blk.0.time_mix_w1.weight",
            GGML_Q6_K,
            "expected F32/F16/BF16 for the FP32 weight contract",
        ),
    ],
)
def test_f16_native_slots_reject_other_source_dtypes(
    tensor_name: str,
    override_type: int,
    match: str,
) -> None:
    converter = _load_converter()
    model = _f16_model(layers=1, type_overrides={tensor_name: override_type})
    with pytest.raises(converter.GGUFError, match=match):
        converter.build_rwkv7_gguf_plan(
            h._tensor_info_map(converter, model),
            dict(model["meta"]),
            hard_context_limit=1048576,
        )


def test_f16_gguf_manifest_lowers_to_f16_providers(tmp_path: Path) -> None:
    model = _f16_model(layers=2)
    source = tmp_path / "model-f16.gguf"
    h._write_gguf(source, model)
    output = tmp_path / "weights.bump"
    manifest_path = tmp_path / "weights_manifest.json"
    converted = subprocess.run(
        [
            sys.executable,
            str(CONVERTER_PATH),
            "--gguf",
            str(source),
            "--output",
            str(output),
            "--manifest-out",
            str(manifest_path),
        ],
        capture_output=True,
        text=True,
    )
    assert converted.returncode == 0, converted.stderr

    ir_path = tmp_path / "ir1_decode.json"
    built = subprocess.run(
        [
            sys.executable,
            str(BUILD_IR_PATH),
            "--manifest",
            str(manifest_path),
            "--mode",
            "decode",
            "--output",
            str(ir_path),
        ],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    ops = json.loads(ir_path.read_text())["ops"]

    channelmix = [op for op in ops if op["op"] == "rwkv7_channelmix_decode"]
    assert len(channelmix) == 2
    for op in channelmix:
        assert op["kernel"] == "rwkv7_channelmix_decode_f16"
        assert op["weights"]["ffn_Wk"]["dtype"] == "fp16"
        assert op["weights"]["ffn_Wv"]["dtype"] == "fp16"
        assert op["weights"]["ffn_mu"]["dtype"] == "fp32"

    projections = [
        op
        for op in ops
        if op["op"]
        in {
            "rwkv7_r_proj",
            "rwkv7_k_proj",
            "rwkv7_v_proj",
            "rwkv7_out_proj",
        }
    ]
    assert len(projections) == 8
    assert {op["kernel"] for op in projections} == {"gemv_f16"}

    embeddings = [op for op in ops if op["op"] == "dense_embedding_lookup"]
    assert embeddings
    assert {op["kernel"] for op in embeddings} == {"embedding_forward_f16_fp32"}

    # Prefill keeps the llama.cpp F16 contract: gemm_nt_f16 rounds the
    # activation to F16. RWKV-7 uses sequential_decode prefill, so this path is
    # structural only; the operative decode path above stays exact-widen.
    prefill_path = tmp_path / "ir1_prefill.json"
    prefill = subprocess.run(
        [
            sys.executable,
            str(BUILD_IR_PATH),
            "--manifest",
            str(manifest_path),
            "--mode",
            "prefill",
            "--output",
            str(prefill_path),
        ],
        capture_output=True,
        text=True,
    )
    assert prefill.returncode == 0, prefill.stdout + prefill.stderr
    prefill_ops = json.loads(prefill_path.read_text())["ops"]
    prefill_projections = [
        op
        for op in prefill_ops
        if op["op"]
        in {
            "rwkv7_r_proj",
            "rwkv7_k_proj",
            "rwkv7_v_proj",
            "rwkv7_out_proj",
        }
    ]
    assert {op["kernel"] for op in prefill_projections} == {"gemm_nt_f16"}
    prefill_embeddings = [
        op for op in prefill_ops if op["op"] == "dense_embedding_lookup"
    ]
    assert {op["kernel"] for op in prefill_embeddings} == {
        "embedding_forward_f16_fp32"
    }
