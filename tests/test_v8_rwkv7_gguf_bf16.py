"""Native BF16 GGUF conversion for RWKV-7 G1 checkpoints."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "version" / "v8" / "scripts" / "convert_gguf_to_bump_v8.py"
BUILD_IR_PATH = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_BF16 = 30

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

SYNTHETIC_ZERO_TARGETS = {
    "rwkv7.blocks.0.att.v0",
    "rwkv7.blocks.0.att.v1",
    "rwkv7.blocks.0.att.v2",
}
FUSED_SPLIT_PARTS = {
    "x_r": 0,
    "x_w": 1,
    "x_k": 2,
    "x_v": 3,
    "x_a": 4,
    "x_g": 5,
}
ATTN_PROJECTIONS = ("receptance", "key", "value", "output")


def _load_converter():
    name = "convert_gguf_to_bump_v8_rwkv7_bf16_test"
    module = sys.modules.get(name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(name, CONVERTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _gguf_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _gguf_metadata_value(kind: int, value: object) -> bytes:
    if kind == GGUF_TYPE_STRING:
        return _gguf_string(str(value))
    if kind == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(value))
    if kind == GGUF_TYPE_INT32:
        return struct.pack("<i", int(value))
    if kind == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(value))
    if kind == GGUF_TYPE_ARRAY:
        item_kind, items = value  # type: ignore[misc]
        out = struct.pack("<IQ", int(item_kind), len(items))
        for item in items:
            if item_kind == GGUF_TYPE_STRING:
                out += _gguf_string(str(item))
            elif item_kind == GGUF_TYPE_INT32:
                out += struct.pack("<i", int(item))
            else:
                raise AssertionError(f"unsupported fixture array kind {item_kind}")
        return out
    raise AssertionError(f"unsupported fixture metadata kind {kind}")


def _tokenizer_vocab(vocab_size: int) -> tuple[list[str], list[int]]:
    assert vocab_size >= 257
    tokens = ["<s>"]
    token_types = [3]
    for byte in range(256):
        if byte == 0x5C:
            token = "\\\\"
        elif 32 <= byte < 127:
            token = chr(byte)
        else:
            token = f"\\x{byte:02x}"
        tokens.append(token)
        token_types.append(1)
    extra = 0
    while len(tokens) < vocab_size:
        token = f"\\x{0x80 + (extra >> 8):02x}\\x{extra & 0xFF:02x}"
        tokens.append(token)
        token_types.append(1)
        extra += 1
    return tokens, token_types


def _fixture_payload(dims: tuple[int, ...], ggml_type: int, seed: int) -> bytes:
    numel = math.prod(dims)
    if ggml_type in (GGML_F32, GGML_F16, GGML_BF16):
        values = (
            (np.arange(numel, dtype=np.int64) * 3 + seed * 5) % 17 - 8
        ).astype(np.float32) * np.float32(0.25)
        if ggml_type == GGML_F32:
            return values.astype("<f4").tobytes()
        if ggml_type == GGML_F16:
            return values.astype("<f2").tobytes()
        words = (values.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        return words.astype("<u2").tobytes()
    # Negative plan-only fixtures only need a nonempty placeholder payload.
    return bytes((seed + index) % 251 for index in range(min(max(numel, 1), 64)))


def _rwkv7_model(
    *,
    layers: int = 2,
    name: str = "rwkv7-g1k-1.5b-20260930-ctx25600.pth",
    declared_context: int = 1048576,
    embed_dim: int = 4,
    intermediate_size: int = 8,
    head_size: int = 2,
    decay_rank: int = 3,
    key_rank: int = 3,
    value_rank: int = 4,
    gate_rank: int = 2,
    vocab_size: int = 257,
    linear_type: int = GGML_BF16,
    channel_key_type: int = GGML_BF16,
    channel_value_type: int = GGML_BF16,
    norm_type: int = GGML_F32,
    fused_type: int = GGML_F32,
    type_overrides: dict[str, int] | None = None,
) -> dict[str, object]:
    tokens, token_types = _tokenizer_vocab(vocab_size)
    eps = 1e-5
    meta: dict[str, object] = {
        "general.architecture": "rwkv7",
        "general.name": name,
        "general.alignment": 32,
        "rwkv7.block_count": layers,
        "rwkv7.context_length": declared_context,
        "rwkv7.embedding_length": embed_dim,
        "rwkv7.feed_forward_length": intermediate_size,
        "rwkv7.attention.layer_norm_epsilon": eps,
        "rwkv7.attention.head_count": embed_dim // head_size,
        "rwkv7.wkv.head_size": head_size,
        "rwkv7.attention.decay_lora_rank": decay_rank,
        "rwkv7.attention.iclr_lora_rank": key_rank,
        "rwkv7.attention.value_residual_mix_lora_rank": value_rank,
        "rwkv7.attention.gate_lora_rank": gate_rank,
        "tokenizer.ggml.model": "rwkv",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": token_types,
    }
    metadata_entries: list[tuple[str, int, object]] = [
        ("general.architecture", GGUF_TYPE_STRING, "rwkv7"),
        ("general.name", GGUF_TYPE_STRING, name),
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("rwkv7.block_count", GGUF_TYPE_UINT32, layers),
        ("rwkv7.context_length", GGUF_TYPE_UINT32, declared_context),
        ("rwkv7.embedding_length", GGUF_TYPE_UINT32, embed_dim),
        ("rwkv7.feed_forward_length", GGUF_TYPE_UINT32, intermediate_size),
        ("rwkv7.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, eps),
        ("rwkv7.attention.head_count", GGUF_TYPE_UINT32, embed_dim // head_size),
        ("rwkv7.wkv.head_size", GGUF_TYPE_UINT32, head_size),
        ("rwkv7.attention.decay_lora_rank", GGUF_TYPE_UINT32, decay_rank),
        ("rwkv7.attention.iclr_lora_rank", GGUF_TYPE_UINT32, key_rank),
        (
            "rwkv7.attention.value_residual_mix_lora_rank",
            GGUF_TYPE_UINT32,
            value_rank,
        ),
        ("rwkv7.attention.gate_lora_rank", GGUF_TYPE_UINT32, gate_rank),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "rwkv"),
        (
            "tokenizer.ggml.tokens",
            GGUF_TYPE_ARRAY,
            (GGUF_TYPE_STRING, tokens),
        ),
        (
            "tokenizer.ggml.token_type",
            GGUF_TYPE_ARRAY,
            (GGUF_TYPE_INT32, token_types),
        ),
    ]

    specs: list[dict[str, object]] = []

    def add(tensor_name: str, dims: tuple[int, ...], ggml_type: int) -> None:
        specs.append(
            {
                "name": tensor_name,
                "dims": dims,
                "ggml_type": ggml_type,
            }
        )

    add("token_embd.weight", (embed_dim, vocab_size), linear_type)
    add("output.weight", (embed_dim, vocab_size), linear_type)
    add("output_norm.weight", (embed_dim,), norm_type)
    add("output_norm.bias", (embed_dim,), norm_type)
    add("token_embd_norm.weight", (embed_dim,), norm_type)
    add("token_embd_norm.bias", (embed_dim,), norm_type)
    for layer in range(layers):
        prefix = f"blk.{layer}"
        for suffix in (
            "attn_norm.weight",
            "attn_norm.bias",
            "attn_norm_2.weight",
            "attn_norm_2.bias",
            "time_mix_ln.weight",
            "time_mix_ln.bias",
        ):
            add(f"{prefix}.{suffix}", (embed_dim,), norm_type)
        for projection in ATTN_PROJECTIONS:
            add(
                f"{prefix}.time_mix_{projection}.weight",
                (embed_dim, embed_dim),
                linear_type,
            )
        add(f"{prefix}.time_mix_w0.weight", (embed_dim,), norm_type)
        add(f"{prefix}.time_mix_w1.weight", (embed_dim, decay_rank), norm_type)
        add(f"{prefix}.time_mix_w2.weight", (decay_rank, embed_dim), norm_type)
        add(f"{prefix}.time_mix_a0.weight", (embed_dim,), norm_type)
        add(f"{prefix}.time_mix_a1.weight", (embed_dim, key_rank), norm_type)
        add(f"{prefix}.time_mix_a2.weight", (key_rank, embed_dim), norm_type)
        add(f"{prefix}.time_mix_v0.weight", (embed_dim,), norm_type)
        if layer == 0:
            add(f"{prefix}.time_mix_v1.weight", (embed_dim, decay_rank), norm_type)
            add(f"{prefix}.time_mix_v2.weight", (decay_rank, embed_dim), norm_type)
        else:
            add(f"{prefix}.time_mix_v1.weight", (embed_dim, value_rank), norm_type)
            add(f"{prefix}.time_mix_v2.weight", (value_rank, embed_dim), norm_type)
        add(f"{prefix}.time_mix_g1.weight", (embed_dim, gate_rank), norm_type)
        add(f"{prefix}.time_mix_g2.weight", (gate_rank, embed_dim), norm_type)
        add(
            f"{prefix}.time_mix_lerp_fused.weight",
            (embed_dim, 1, 1, 6),
            fused_type,
        )
        add(f"{prefix}.time_mix_k_k.weight", (embed_dim,), norm_type)
        add(f"{prefix}.time_mix_k_a.weight", (embed_dim,), norm_type)
        add(f"{prefix}.time_mix_r_k.weight", (embed_dim,), norm_type)
        add(f"{prefix}.channel_mix_lerp_k.weight", (embed_dim,), norm_type)
        add(
            f"{prefix}.channel_mix_key.weight",
            (embed_dim, intermediate_size),
            channel_key_type,
        )
        add(
            f"{prefix}.channel_mix_value.weight",
            (intermediate_size, embed_dim),
            channel_value_type,
        )

    overrides = type_overrides or {}
    payloads: dict[str, bytes] = {}
    spec_by_name: dict[str, dict[str, object]] = {}
    for seed, spec in enumerate(specs):
        tensor_name = str(spec["name"])
        if tensor_name in overrides:
            spec["ggml_type"] = overrides[tensor_name]
        payload = _fixture_payload(
            spec["dims"], int(spec["ggml_type"]), seed
        )
        spec["payload"] = payload
        spec["offset"] = 0
        payloads[tensor_name] = payload
        spec_by_name[tensor_name] = spec
    return {
        "metadata_entries": metadata_entries,
        "meta": meta,
        "specs": specs,
        "payloads": payloads,
        "spec_by_name": spec_by_name,
    }


def _write_gguf(
    path: Path,
    model: dict[str, object],
) -> None:
    metadata_entries = model["metadata_entries"]
    specs = model["specs"]
    assert isinstance(metadata_entries, list) and isinstance(specs, list)
    offsets: list[int] = []
    payload_blob = bytearray()
    for spec in specs:
        offset = (len(payload_blob) + 31) // 32 * 32
        payload_blob.extend(b"\x00" * (offset - len(payload_blob)))
        offsets.append(offset)
        payload_blob.extend(spec["payload"])
        spec["offset"] = offset
    header = b"GGUF" + struct.pack(
        "<IQQ", 3, len(specs), len(metadata_entries)
    )
    for key, kind, value in metadata_entries:
        header += _gguf_string(str(key))
        header += struct.pack("<I", int(kind))
        header += _gguf_metadata_value(int(kind), value)
    for spec, offset in zip(specs, offsets):
        dims = tuple(int(value) for value in spec["dims"])
        header += _gguf_string(str(spec["name"]))
        header += struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims)
        header += struct.pack("<IQ", int(spec["ggml_type"]), offset)
    header += b"\x00" * (-len(header) % 32)
    path.write_bytes(header + bytes(payload_blob))


def _tensor_info_map(converter, model: dict[str, object]):
    specs = model["specs"]
    assert isinstance(specs, list)
    return {
        str(spec["name"]): converter.TensorInfo(
            str(spec["name"]),
            tuple(int(value) for value in spec["dims"]),
            int(spec["ggml_type"]),
            16 * index,
        )
        for index, spec in enumerate(specs)
    }


def _plan(
    converter,
    model: dict[str, object],
    *,
    hard_context_limit: int | None = 1048576,
    context_override: int | None = None,
):
    return converter.build_rwkv7_gguf_plan(
        _tensor_info_map(converter, model),
        dict(model["meta"]),
        hard_context_limit=hard_context_limit,
        context_override=context_override,
    )


def _source_values(payload: bytes, ggml_type: int) -> np.ndarray:
    if ggml_type == GGML_F32:
        return np.frombuffer(payload, dtype="<f4").copy()
    if ggml_type == GGML_F16:
        return np.frombuffer(payload, dtype="<f2").astype(np.float32)
    if ggml_type == GGML_BF16:
        words = np.frombuffer(payload, dtype="<u2").astype(np.uint32)
        return (words << np.uint32(16)).view(np.float32).copy()
    raise AssertionError(f"no value decoder for ggml_type {ggml_type}")


def _expected_fp32_payload(
    entry: dict[str, object],
    model: dict[str, object],
) -> bytes:
    name = str(entry["name"])
    size = int(entry["size"])
    if name in SYNTHETIC_ZERO_TARGETS:
        return bytes(size)
    source_name = str(entry["source_name"])
    spec_by_name = model["spec_by_name"]
    assert isinstance(spec_by_name, dict)
    spec = spec_by_name[source_name]
    values = _source_values(
        bytes(spec["payload"]), int(spec["ggml_type"])
    )
    transform = entry.get("transform")
    if transform == "transpose_2d":
        ne0, ne1 = (int(value) for value in spec["dims"])
        values = values.reshape(ne1, ne0).T.reshape(-1)
    elif transform == "fused_split":
        suffix = name.rsplit(".", 1)[1]
        part = FUSED_SPLIT_PARTS[suffix]
        part_elems = math.prod(int(value) for value in spec["dims"][:-1])
        values = values[
            part * part_elems : (part + 1) * part_elems
        ]
    return np.ascontiguousarray(values).astype("<f4").tobytes()


def _assert_manifest_payloads(
    blob: bytes,
    manifest: dict[str, object],
    model: dict[str, object],
) -> None:
    entries = manifest["entries"]
    assert isinstance(entries, list)
    payloads = model["payloads"]
    assert isinstance(payloads, dict)
    for entry in entries:
        name = str(entry["name"])
        offset = int(entry["file_offset"])
        size = int(entry["size"])
        dtype = str(entry["dtype"])
        raw = blob[offset : offset + size]
        assert len(raw) == size, name
        if name.startswith("vocab_"):
            continue
        if dtype in ("bf16", "fp16"):
            source = str(entry["source_name"])
            assert raw == payloads[source], name
            assert int(entry["shape"][0]) * math.prod(
                int(v) for v in entry["shape"][1:]
            ) * 2 == size, name
        elif dtype == "fp32":
            expected = _expected_fp32_payload(entry, model)
            assert raw == expected, name
            assert len(expected) == size, name
        else:
            raise AssertionError(f"unexpected non-tokenizer dtype {dtype} for {name}")


def _run_converter(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CONVERTER_PATH), *args],
        capture_output=True,
        text=True,
    )


def test_gguf_contract_declares_native_f16_and_bf16() -> None:
    contract = json.loads(
        (ROOT / "version" / "v8" / "model_maps" / "gguf_ck_map.json").read_text()
    )["architectures"]["rwkv7"]
    assert "quant_passthrough_dtypes" not in contract
    assert "blk.{L}.time_mix_receptance.weight" in contract[
        "linear_weight_patterns"
    ]
    assert "blk.{L}.channel_mix_key.weight" in contract[
        "channel_mix_bf16_patterns"
    ]
    assert "BF16" in contract["notes"]
    assert "F16" in contract["notes"]
    assert "fail closed" in contract["notes"]


def test_bf16_gguf_plan_matches_certified_manifest_policy() -> None:
    converter = _load_converter()
    model = _rwkv7_model(layers=2)
    plan = _plan(converter, model)
    geometry = plan["geometry"]
    assert geometry["context_length"] == 25600
    assert geometry["trained_context_length"] == 25600
    assert geometry["declared_context_length"] == 1048576
    assert geometry["context_source"] == "general.name:ctx"
    assert plan["coverage"]["consumed_source_tensors"] == 62
    assert plan["coverage"]["total_source_tensors"] == 62
    assert plan["coverage"]["unconsumed_source_tensors"] == []

    entries = {entry["name"]: entry for entry in plan["plan"]}
    expected_bf16 = {"token_emb", "lm_head"}
    for layer in range(2):
        expected_bf16.update(
            f"rwkv7.blocks.{layer}.att.{projection}.weight"
            for projection in ATTN_PROJECTIONS
        )
        expected_bf16.update(
            {
                f"rwkv7.blocks.{layer}.ffn.key.weight",
                f"rwkv7.blocks.{layer}.ffn.value.weight",
            }
        )
    assert {
        name for name, entry in entries.items() if entry["dtype"] == "bf16"
    } == expected_bf16
    assert {
        name for name, entry in entries.items() if entry["dtype"] == "fp32"
    } == set(entries) - expected_bf16
    assert entries["rwkv7.blocks.0.att.w1"]["shape"] == [4, 3]
    assert entries["rwkv7.blocks.1.att.v1"]["shape"] == [4, 4]
    assert entries["rwkv7.blocks.0.att.v1"]["shape"] == [4, 4]
    assert entries["rwkv7.blocks.0.att.v1"]["_size"] == 64
    assert entries["rwkv7.blocks.0.att.x_r"]["shape"] == [1, 1, 4]
    assert entries["rwkv7.blocks.0.ffn.key.weight"]["shape"] == [8, 4]
    assert entries["rwkv7.blocks.0.ffn.value.weight"]["shape"] == [4, 8]
    assert entries["token_emb"]["shape"] == [257, 4]
    assert entries["rwkv7.blocks.0.att.x_r"]["source_name"] == (
        "blk.0.time_mix_lerp_fused.weight"
    )


@pytest.mark.parametrize(
    "name,declared_context,expected",
    [
        ("rwkv7-g1k-1.5b-20260930-ctx25600.pth", 1048576, 25600),
        ("rwkv7-g1l-1.5b-20260930-ctx34304.pth", 1048576, 34304),
        ("rwkv7-g1m-1.5b-20260930-ctx65536.pth", 65536, 65536),
    ],
)
def test_trained_context_markers_resolve_without_guessing(
    name: str,
    declared_context: int,
    expected: int,
) -> None:
    converter = _load_converter()
    model = _rwkv7_model(name=name, declared_context=declared_context)
    geometry = _plan(converter, model)["geometry"]
    assert geometry["context_length"] == expected
    assert geometry["trained_context_length"] == expected
    assert geometry["declared_context_length"] == declared_context
    assert geometry["context_source"] == "general.name:ctx"


@pytest.mark.parametrize(
    "name,declared_context,hard_limit,override,match",
    [
        (
            "rwkv7-g1k-1.5b-20260930.pth",
            1048576,
            1048576,
            None,
            "has no trained context marker ctx<N>",
        ),
        (
            "rwkv7-g1k-1.5b-ctx25600-ctx34304",
            1048576,
            1048576,
            None,
            "conflicting context markers",
        ),
        (
            "rwkv7-g1k-ctx25600",
            16384,
            1048576,
            None,
            "trained context 25600 exceeds GGUF context_length 16384",
        ),
        (
            "rwkv7-g1k-ctx65536",
            1048576,
            32768,
            None,
            "exceeds circuit hard_context_limit 32768",
        ),
        (
            "rwkv7-g1k-ctx25600",
            1048576,
            1048576,
            0,
            "--context override must be a positive integer",
        ),
        (
            "rwkv7-g1k-ctx25600",
            2097152,
            1048576,
            1048577,
            "--context 1048577 exceeds circuit hard_context_limit 1048576",
        ),
        (
            "rwkv7-g1k-ctx25600",
            1048576,
            1048576,
            2097152,
            "--context 2097152 exceeds GGUF context_length 1048576",
        ),
    ],
)
def test_gguf_context_validation_fails_closed(
    name: str,
    declared_context: int,
    hard_limit: int,
    override: int | None,
    match: str,
) -> None:
    converter = _load_converter()
    model = _rwkv7_model(name=name, declared_context=declared_context)
    with pytest.raises(converter.GGUFError, match=match):
        _plan(
            converter,
            model,
            hard_context_limit=hard_limit,
            context_override=override,
        )


def test_context_override_is_explicit_and_bounded() -> None:
    converter = _load_converter()
    model = _rwkv7_model()
    geometry = _plan(converter, model, context_override=34304)["geometry"]
    assert geometry["context_length"] == 34304
    assert geometry["trained_context_length"] == 25600
    assert geometry["declared_context_length"] == 1048576
    assert geometry["context_source"] == "cli_override:context"


@pytest.mark.parametrize(
    "tensor_name,override_type,match",
    [
        (
            "blk.0.channel_mix_key.weight",
            GGML_Q6_K,
            "native weight slot rwkv7.blocks.0.ffn.key.weight",
        ),
        (
            "blk.0.channel_mix_value.weight",
            GGML_Q4_K,
            "native weight slot rwkv7.blocks.0.ffn.value.weight",
        ),
        (
            "blk.0.time_mix_receptance.weight",
            GGML_Q8_0,
            "native weight slot rwkv7.blocks.0.att.receptance.weight",
        ),
        (
            "token_embd.weight",
            GGML_F32,
            "native weight slot token_emb",
        ),
        (
            "blk.0.time_mix_key.weight",
            GGML_F32,
            "native weight slot rwkv7.blocks.0.att.key.weight",
        ),
        (
            "blk.0.time_mix_w1.weight",
            GGML_Q6_K,
            "expected F32/F16/BF16 for the FP32 weight contract",
        ),
        (
            "blk.0.time_mix_lerp_fused.weight",
            GGML_Q6_K,
            "must be F32/F16/BF16 for the fused lerp split",
        ),
    ],
)
def test_unsupported_gguf_source_dtypes_fail_closed(
    tensor_name: str,
    override_type: int,
    match: str,
) -> None:
    converter = _load_converter()
    model = _rwkv7_model(layers=1, type_overrides={tensor_name: override_type})
    with pytest.raises(converter.GGUFError, match=match):
        _plan(converter, model)


def test_native_bf16_gguf_conversion_writes_exact_payloads(tmp_path: Path) -> None:
    converter = _load_converter()
    model = _rwkv7_model(layers=2)
    source = tmp_path / "model-bf16.gguf"
    _write_gguf(source, model)
    output = tmp_path / "weights.bump"
    manifest_path = tmp_path / "weights_manifest.json"
    config_path = tmp_path / "config.json"
    audit_path = tmp_path / "audit.json"
    result = _run_converter(
        "--gguf",
        str(source),
        "--output",
        str(output),
        "--manifest-out",
        str(manifest_path),
        "--config-out",
        str(config_path),
        "--audit-out",
        str(audit_path),
    )
    assert result.returncode == 0, result.stderr
    assert output.exists()

    manifest = json.loads(manifest_path.read_text())
    config = json.loads(config_path.read_text())
    audit = json.loads(audit_path.read_text())
    assert manifest["model"] == "rwkv7"
    assert manifest["source_format"] == "gguf"
    assert manifest["context_length"] == 25600
    assert manifest["config"]["context_length"] == 25600
    assert manifest["config"]["max_seq_len"] == 25600
    assert manifest["config"]["context_length_source"] == (
        "gguf_metadata:general.name:ctx"
    )
    assert manifest["config"]["hard_context_limit"] == 1048576
    assert manifest["config"]["prefill_policy"] == "sequential_decode"
    assert manifest["config"]["tokenizer"] == "rwkv_world_trie"
    assert manifest["config"]["tie_word_embeddings"] is False
    assert config["context_length"] == 25600
    assert audit["verdict"] == "pass"
    assert audit["unmapped_source_tensors"] == []
    assert audit["consumed_source_count"] == 62
    assert audit["ignored_source_tensors"] == [
        {
            "source": "blk.0.time_mix_v0.weight",
            "reason": "layer0_v_gate_weight_unused_synthetic_zero",
        },
        {
            "source": "blk.0.time_mix_v1.weight",
            "reason": "layer0_v_gate_weight_unused_synthetic_zero",
        },
        {
            "source": "blk.0.time_mix_v2.weight",
            "reason": "layer0_v_gate_weight_unused_synthetic_zero",
        },
    ]
    assert {item["transform"] for item in audit["transforms"]} >= {
        "synthetic_zero",
        "transpose_2d",
        "fused_split",
    }

    entries = manifest["entries"]
    by_name = {entry["name"]: entry for entry in entries}
    assert len(entries) == 75
    dtypes = {
        dtype: sum(1 for entry in entries if entry["dtype"] == dtype)
        for dtype in ("bf16", "fp32", "i32", "u8")
    }
    assert dtypes == {"bf16": 14, "fp32": 58, "i32": 2, "u8": 1}
    assert manifest["context_length"] == 25600
    assert manifest["quant_summary"]["token_emb"] == "bf16"
    assert manifest["quant_summary"]["lm_head"] == "bf16"
    assert manifest["quant_summary"]["rwkv7.blocks.1.ffn.value.weight"] == (
        "bf16"
    )
    for entry in entries:
        assert manifest["quant_summary"][entry["name"]] == entry["dtype"]
    assert manifest["tokenizer_contract"] == {
        "tokenizer_type": "rwkv_world_trie",
        "backend": "rwkv_world_trie",
        "vocab_source_type": "wordpiece",
        "source": "gguf_metadata",
    }
    assert manifest["special_tokens"]["eos_token"] == "<|endoftext|>"
    assert manifest["special_tokens"]["stop_token_ids"] == [0]
    assert manifest["special_tokens"]["tokenizer_model"] == "rwkv_world_trie"

    offsets_entry = by_name["vocab_offsets"]
    strings_entry = by_name["vocab_strings"]
    merges_entry = by_name["vocab_merges"]
    assert offsets_entry["dtype"] == "i32"
    assert offsets_entry["shape"] == [257]
    assert offsets_entry["size"] == 257 * 4
    assert merges_entry["shape"] == [0] and merges_entry["size"] == 0
    assert strings_entry["dtype"] == "u8"
    blob = output.read_bytes()
    strings_blob = blob[
        strings_entry["file_offset"] : strings_entry["file_offset"]
        + strings_entry["size"]
    ]
    assert strings_blob.endswith(b"\0")
    assert strings_blob.count(b"\0") == 257
    assert strings_blob.split(b"\0")[0] == b"<|endoftext|>"
    offsets = struct.unpack(
        "<257i",
        blob[
            offsets_entry["file_offset"] : offsets_entry["file_offset"]
            + offsets_entry["size"]
        ],
    )
    assert list(offsets) == sorted(offsets)
    assert offsets[0] == 0

    _assert_manifest_payloads(blob, manifest, model)


@pytest.mark.parametrize("widening_type", [GGML_F16, GGML_BF16])
def test_f16_and_bf16_nonweight_sources_widen_exactly(
    tmp_path: Path,
    widening_type: int,
) -> None:
    model = _rwkv7_model(
        layers=1,
        norm_type=widening_type,
        fused_type=widening_type,
    )
    source = tmp_path / f"model-{widening_type}.gguf"
    _write_gguf(source, model)
    output = tmp_path / "weights.bump"
    manifest_path = tmp_path / "weights_manifest.json"
    result = _run_converter(
        "--gguf",
        str(source),
        "--output",
        str(output),
        "--manifest-out",
        str(manifest_path),
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads(manifest_path.read_text())
    by_name = {entry["name"]: entry for entry in manifest["entries"]}
    assert by_name["rwkv7.blocks.0.att.w1"]["dtype"] == "fp32"
    assert by_name["rwkv7.blocks.0.att.x_r"]["dtype"] == "fp32"
    assert by_name["rwkv7.blocks.0.att.ln_x.weight"]["dtype"] == "fp32"
    assert by_name["rwkv7.blocks.0.att.v1"]["dtype"] == "fp32"
    _assert_manifest_payloads(output.read_bytes(), manifest, model)


def test_cli_context_override_is_recorded_explicitly(tmp_path: Path) -> None:
    model = _rwkv7_model(layers=1)
    source = tmp_path / "model.gguf"
    _write_gguf(source, model)
    output = tmp_path / "weights.bump"
    manifest_path = tmp_path / "weights_manifest.json"
    result = _run_converter(
        "--gguf",
        str(source),
        "--output",
        str(output),
        "--manifest-out",
        str(manifest_path),
        "--context",
        "1024",
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads(manifest_path.read_text())
    assert manifest["context_length"] == 1024
    assert manifest["config"]["context_length"] == 1024
    assert manifest["config"]["max_seq_len"] == 1024
    assert manifest["config"]["context_length_source"] == "cli_override:context"
    assert manifest["config"]["hard_context_limit"] == 1048576


def test_gguf_cli_plan_only_and_quantized_fail_closed(tmp_path: Path) -> None:
    model = _rwkv7_model(layers=2)
    source = tmp_path / "model-bf16.gguf"
    _write_gguf(source, model)
    valid = _run_converter("--gguf", str(source), "--plan-only")
    assert valid.returncode == 0, valid.stderr
    assert "[rwkv7-plan] source=62/62 entries=72 tokenizer_entries=3" in (
        valid.stdout
    )
    assert "ctx=25600 ctx_source=gguf_metadata:general.name:ctx" in (
        valid.stdout
    )
    assert "dtypes={'bf16': 14, 'fp32': 58}" in valid.stdout

    quantized = _rwkv7_model(
        layers=2,
        type_overrides={"blk.0.time_mix_w1.weight": GGML_Q6_K},
    )
    bad_source = tmp_path / "model-q6k.gguf"
    _write_gguf(bad_source, quantized)
    bad_output = tmp_path / "bad.bump"
    rejected = _run_converter(
        "--gguf",
        str(bad_source),
        "--output",
        str(bad_output),
        "--plan-only",
    )
    assert rejected.returncode != 0
    assert "expected F32/F16/BF16 for the FP32 weight contract" in (
        rejected.stderr
    )
    assert not bad_output.exists()


def test_bf16_gguf_manifest_lowers_to_bf16_providers(tmp_path: Path) -> None:
    model = _rwkv7_model(layers=2)
    source = tmp_path / "model-bf16.gguf"
    _write_gguf(source, model)
    output = tmp_path / "weights.bump"
    manifest_path = tmp_path / "weights_manifest.json"
    converted = _run_converter(
        "--gguf",
        str(source),
        "--output",
        str(output),
        "--manifest-out",
        str(manifest_path),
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
    ir1 = json.loads(ir_path.read_text())
    ops = ir1["ops"]
    channelmix = [
        op for op in ops if op["op"] == "rwkv7_channelmix_decode"
    ]
    assert len(channelmix) == 2
    for op in channelmix:
        assert op["kernel"] == "rwkv7_channelmix_decode_bf16"
        assert op["weights"]["ffn_Wk"]["dtype"] == "bf16"
        assert op["weights"]["ffn_Wv"]["dtype"] == "bf16"
        assert op["weights"]["ffn_mu"]["dtype"] == "fp32"
    projections = [
        op for op in ops if op["op"] in {
            "rwkv7_r_proj",
            "rwkv7_k_proj",
            "rwkv7_v_proj",
            "rwkv7_out_proj",
        }
    ]
    assert len(projections) == 8
    assert {op["kernel"] for op in projections} == {"gemv_bf16"}
