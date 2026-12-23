"""RWKV-7 channelmix: F16-stored weights must be bitwise identical to FP32.

The F16 provider widens every stored weight with ``ck_fp16_to_fp32`` -- an
exact F16 -> FP32 upcast -- and then runs the *same* multiply and serial
reduction as the FP32 provider. When the FP32 storage is itself an exact F16
upcast the two providers must therefore agree bit-for-bit; the test asserts
that with no tolerance. The row-parallel F16 dispatcher only splits output
rows, so it must agree with the serial F16 provider exactly too.

The wiring test pins the declarative contract: the GGUF model map preserves
F16 source weights, the F16 kernel map advertises F16 weight storage, and the
circuit selects it through a uniform-storage selector while keeping the FP32
and BF16 providers available.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "version" / "v8" / "src" / "ck_parallel_decode_v8.c"
THREADPOOL = ROOT / "src" / "ck_threadpool.c"
KERNEL = ROOT / "src" / "kernels" / "rwkv7_decode.c"

F32 = ctypes.c_float
U16 = ctypes.c_uint16
P = ctypes.POINTER(F32)
PU = ctypes.POINTER(U16)

F16_ARGS = [
    P, P, P, PU, PU, P, P,
    ctypes.c_int, ctypes.c_int, P, ctypes.c_size_t,
]
FP32_ARGS = [
    P, P, P, P, P, P, P,
    ctypes.c_int, ctypes.c_int, P, ctypes.c_size_t,
]

DIM = 2048
HIDDEN = 8192
THREADS = 4

UNUSED_KERNEL_PREFIXES = ("gemv_", "quantize_row_", "gated_deltanet_")


def _helper():
    path = ROOT / "tests" / "test_v8_rwkv7_channelmix_bf16.py"
    name = "test_v8_rwkv7_channelmix_bf16_helpers"
    module = sys.modules.get(name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


h = _helper()


def _build(tmp_path: Path) -> Path:
    compiler = h._compiler()
    common = [
        "-std=c11", "-O3", "-march=native", "-fPIC",
        "-I", str(ROOT / "include"),
        "-I", str(ROOT / "version" / "v8" / "src"),
    ]
    objects = []
    for source in (KERNEL, THREADPOOL, WRAPPER):
        obj = tmp_path / (source.stem + ".o")
        h._cc(compiler, [*common, "-c", str(source), "-o", str(obj)])
        objects.append(obj)

    unused = sorted(
        symbol
        for symbol in h._undefined_symbols(compiler, tmp_path / "ck_parallel_decode_v8.o")
        if symbol.startswith(UNUSED_KERNEL_PREFIXES)
    )
    assert unused, "expected the wrapper to reference other GEMV kernels"

    stubs = tmp_path / "stubs.c"
    stubs.write_text(
        "#include <stddef.h>\n"
        f"int ck_get_num_threads(void) {{ return {THREADS}; }}\n"
        f"int ck_get_physical_cores(void) {{ return {THREADS}; }}\n"
        "int ck_topology_heterogeneous(void) { return 0; }\n"
        "int ck_topology_big_cpus(int *cpus, int max_cpus) {\n"
        "    (void)cpus; (void)max_cpus; return 0;\n"
        "}\n"
        "/* Never called: this test only exercises the channelmix provider. */\n"
        + "".join(f"void {symbol}(void) {{}}\n" for symbol in unused),
        encoding="utf-8",
    )
    stub_obj = tmp_path / "stubs.o"
    h._cc(compiler, [*common, "-c", str(stubs), "-o", str(stub_obj)])

    library = tmp_path / "librwkv7_channelmix_f16.so"
    h._cc(
        compiler,
        [
            "-shared", "-o", str(library),
            *[str(obj) for obj in objects], str(stub_obj),
            "-lm", "-lpthread",
        ],
    )
    return library


@pytest.fixture(scope="module")
def lib(tmp_path_factory: pytest.TempPathFactory):
    os.environ["CK_NUM_THREADS"] = str(THREADS)
    path = _build(tmp_path_factory.mktemp("channelmix_f16"))
    module = ctypes.CDLL(str(path))
    for name in (
        "ck_rwkv7_channelmix_decode",
        "ck_rwkv7_channelmix_decode_parallel",
        "ck_rwkv7_channelmix_decode_f16",
        "ck_rwkv7_channelmix_decode_f16_parallel",
    ):
        fn = getattr(module, name)
        fn.argtypes = F16_ARGS if "f16" in name else FP32_ARGS
        fn.restype = ctypes.c_int
    ok32 = module.ck_rwkv7_channelmix_parallel_binding_ok
    ok32.argtypes = [P] * 8 + [ctypes.c_int, ctypes.c_int]
    ok32.restype = ctypes.c_int
    ok16 = module.ck_rwkv7_channelmix_f16_parallel_binding_ok
    ok16.argtypes = [P] * 3 + [PU, PU, P, P, P, ctypes.c_int, ctypes.c_int]
    ok16.restype = ctypes.c_int
    global_pool = module.ck_threadpool_global
    global_pool.restype = ctypes.c_void_p
    n_threads = module.ck_threadpool_n_threads
    n_threads.argtypes = [ctypes.c_void_p]
    n_threads.restype = ctypes.c_int
    handle = global_pool()
    if not handle or n_threads(handle) <= 1:
        pytest.skip("thread pool did not start with more than one worker")
    assert n_threads(handle) == THREADS
    yield module
    module.ck_threadpool_global_destroy()


def _f32(values) -> ctypes.Array:
    return values.ctypes.data_as(P)


def _u16(values) -> ctypes.Array:
    return values.ctypes.data_as(PU)


def _bits(array):
    return array.view("uint16")


def _f16_bits(values, np):
    """Round an FP32 array to F16 with round-to-nearest-even and return bits."""
    return values.astype(np.float16).view(np.uint16)


def _upcast(bits, shape, np):
    return bits.view(np.float16).astype(np.float32).reshape(shape)


def _inputs(np, *, dim: int, hidden: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(dim, dtype=np.float32)
    shift = rng.standard_normal(dim, dtype=np.float32)
    mu = rng.random(dim, dtype=np.float32)
    wk_f = rng.standard_normal((hidden, dim), dtype=np.float32) * 0.2
    wv_f = rng.standard_normal((dim, hidden), dtype=np.float32) * 0.05
    wk_b = _f16_bits(wk_f.ravel(), np).reshape(hidden, dim)
    wv_b = _f16_bits(wv_f.ravel(), np).reshape(dim, hidden)
    # Exact F16 upcast: the FP32 provider sees the same values the F16
    # provider reads, so their arithmetic must agree bit-for-bit.
    wk_exact = _upcast(wk_b, (hidden, dim), np)
    wv_exact = _upcast(wv_b, (dim, hidden), np)
    return x, shift, mu, wk_b, wv_b, wk_exact, wv_exact


def _run_fp32(np, fn, x, shift, mu, wk, wv, *, shift_out=None, out=None):
    dim = x.shape[0]
    hidden = wk.shape[0]
    shift_out = np.zeros(dim, np.float32) if shift_out is None else shift_out
    out = np.zeros(dim, np.float32) if out is None else out
    scratch = np.zeros(dim + hidden + 8, dtype=np.float32)
    rc = fn(
        _f32(x), _f32(shift), _f32(mu), _f32(wk), _f32(wv),
        _f32(shift_out), _f32(out),
        dim, hidden, _f32(scratch), scratch.size,
    )
    assert rc == 0
    return shift_out, out


def _run_f16(np, fn, x, shift, mu, wk_b, wv_b, *, shift_out=None, out=None):
    dim = x.shape[0]
    hidden = wk_b.shape[0]
    shift_out = np.zeros(dim, np.float32) if shift_out is None else shift_out
    out = np.zeros(dim, np.float32) if out is None else out
    scratch = np.zeros(dim + hidden + 8, dtype=np.float32)
    rc = fn(
        _f32(x), _f32(shift), _f32(mu), _u16(wk_b), _u16(wv_b),
        _f32(shift_out), _f32(out),
        dim, hidden, _f32(scratch), scratch.size,
    )
    assert rc == 0
    return shift_out, out


@pytest.mark.parametrize("dim,hidden", [(8, 32), (64, 128), (DIM, HIDDEN)])
def test_f16_serial_is_bitwise_fp32_parity(lib, dim, hidden) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, wk_exact, wv_exact = _inputs(
        np, dim=dim, hidden=hidden
    )
    fp32_shift, fp32_out = _run_fp32(
        np, lib.ck_rwkv7_channelmix_decode, x, shift, mu, wk_exact, wv_exact
    )
    f16_shift, f16_out = _run_f16(
        np, lib.ck_rwkv7_channelmix_decode_f16, x, shift, mu, wk_b, wv_b
    )
    np.testing.assert_array_equal(fp32_shift.view("uint32"), f16_shift.view("uint32"))
    np.testing.assert_array_equal(fp32_out.view("uint32"), f16_out.view("uint32"))
    assert np.isfinite(f16_out).all()


def test_f16_parallel_is_bitwise_serial_parity(lib) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, _, _ = _inputs(np, dim=DIM, hidden=HIDDEN, seed=9)

    serial_shift, serial_out = _run_f16(
        np, lib.ck_rwkv7_channelmix_decode_f16, x, shift, mu, wk_b, wv_b
    )
    parallel_shift, parallel_out = _run_f16(
        np, lib.ck_rwkv7_channelmix_decode_f16_parallel, x, shift, mu, wk_b, wv_b
    )
    np.testing.assert_array_equal(_bits(parallel_shift), _bits(serial_shift))
    np.testing.assert_array_equal(_bits(parallel_out), _bits(serial_out))
    assert np.isfinite(parallel_out).all()


def test_f16_parallel_preserves_in_place_carry(lib) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, _, _ = _inputs(np, dim=DIM, hidden=HIDDEN, seed=11)

    serial_shift, serial_out = _run_f16(
        np, lib.ck_rwkv7_channelmix_decode_f16, x, shift, mu, wk_b, wv_b
    )
    inplace = shift.copy()
    parallel_shift, parallel_out = _run_f16(
        np, lib.ck_rwkv7_channelmix_decode_f16_parallel,
        x, inplace, mu, wk_b, wv_b, shift_out=inplace,
    )
    np.testing.assert_array_equal(_bits(parallel_shift), _bits(serial_shift))
    np.testing.assert_array_equal(_bits(parallel_out), _bits(serial_out))


def test_f16_rejects_bad_scratch_like_serial(lib) -> None:
    np = pytest.importorskip("numpy")
    x, shift, mu, wk_b, wv_b, _, _ = _inputs(np, dim=64, hidden=128)
    scratch = np.zeros(8, dtype=np.float32)
    for name in (
        "ck_rwkv7_channelmix_decode_f16",
        "ck_rwkv7_channelmix_decode_f16_parallel",
    ):
        fn = getattr(lib, name)
        rc = fn(
            _f32(x), _f32(shift), _f32(mu), _u16(wk_b), _u16(wv_b),
            _f32(x.copy()), _f32(np.zeros(64, np.float32)),
            64, 128, _f32(scratch), scratch.size,
        )
        assert rc == -1, name


def _preprocess(tmp_path: Path, *, parallel_define: bool) -> str:
    compiler = h._compiler()
    source = tmp_path / ("call_parallel.c" if parallel_define else "call_plain.c")
    source.write_text(
        ("#define CK_PARALLEL_DECODE 1\n" if parallel_define else "")
        + '#include "ck_parallel_decode_v8.h"\n'
        "int probe(const float *x, const float *s, const float *mu,\n"
        "          const unsigned short *wk, const unsigned short *wv,\n"
        "          float *so, float *o, int dim, int hidden,\n"
        "          float *scratch, unsigned long n) {\n"
        "    return ck_rwkv7_channelmix_decode_f16(\n"
        "        x, s, mu, wk, wv, so, o, dim, hidden, scratch, n);\n"
        "}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            compiler, "-E", "-P", "-std=c11",
            "-I", str(ROOT / "include"),
            "-I", str(ROOT / "version" / "v8" / "src"),
            str(source),
        ],
        check=True, capture_output=True, text=True,
    )
    return result.stdout


def test_macro_override_reaches_f16_parallel_provider(tmp_path: Path) -> None:
    rewritten = _preprocess(tmp_path, parallel_define=True)
    assert "return ck_rwkv7_channelmix_decode_f16_parallel(" in rewritten
    assert not re.search(r"return ck_rwkv7_channelmix_decode_f16\(", rewritten)

    plain = _preprocess(tmp_path, parallel_define=False)
    assert "return ck_rwkv7_channelmix_decode_f16(" in plain


def _load_build_ir():
    path = ROOT / "version" / "v8" / "scripts" / "build_ir_v8.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("build_ir_v8_cm_f16", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_contract_config_derives_rwkv7_f16_slot_dtypes() -> None:
    build_ir = _load_build_ir()
    circuit = json.loads((ROOT / "version/v8/circuits/rwkv7.json").read_text())

    def manifest(key, value):
        return {"template": circuit, "entries": [
            {"name": f"rwkv7.blocks.{layer}.ffn.{name}.weight", "dtype": dtype}
            for layer in range(2) for name, dtype in (("key", key), ("value", value))
        ]}

    expected_contract = {
        "fp32": "rwkv7_channelmix_decode_fp32",
        "bf16": "rwkv7_channelmix_decode_bf16",
        "fp16": "rwkv7_channelmix_decode_f16",
    }
    for storage, contract_id in expected_contract.items():
        plans = build_ir._resolve_manifest_execution_contracts(
            manifest(storage, storage), "decode"
        )
        chosen = [
            p["contract"]["id"] for p in plans
            if "rwkv7_channelmix_decode" in p["template_ops"]
        ]
        assert chosen == [contract_id]

    mixed_layers = manifest("fp16", "fp16")
    mixed_layers["entries"][0]["dtype"] = "fp32"
    mixed_layers["quant_summary"] = {"layer.0": {"unrelated": "fp32"}}
    for invalid in (mixed_layers, manifest("fp32", "fp16"), manifest("fp16", "fp32")):
        with pytest.raises(RuntimeError, match="rwkv7_channelmix_decode.decode requires exactly one"):
            build_ir._resolve_manifest_execution_contracts(invalid, "decode")


def test_f16_provider_wiring_is_explicit_and_keeps_fp32_bf16() -> None:
    f16_map = json.loads(
        (ROOT / "version" / "v8" / "kernel_maps"
         / "rwkv7_channelmix_decode_f16.json").read_text()
    )
    assert f16_map["op"] == "rwkv7_channelmix_decode"
    assert f16_map["quant"]["weight"] == "fp16"
    assert f16_map["numerical_contract"]["id"] == "rwkv7_channelmix_decode_f16"
    weights = {weight["name"]: weight["dtype"] for weight in f16_map["weights"]}
    assert weights["Wk"] == "fp16" and weights["Wv"] == "fp16"
    assert weights["mu"] == "fp32"
    assert f16_map["numerical_capabilities"][0]["implementation"]["threading"][
        "runtime"
    ] == "serial"

    bf16_map = json.loads(
        (ROOT / "version" / "v8" / "kernel_maps"
         / "rwkv7_channelmix_decode_bf16.json").read_text()
    )
    fp32_map = json.loads(
        (ROOT / "version" / "v8" / "kernel_maps"
         / "rwkv7_channelmix_decode_f32.json").read_text()
    )
    assert len({
        fp32_map["operation_interface"],
        bf16_map["operation_interface"],
        f16_map["operation_interface"],
    }) == 3

    circuit = json.loads(
        (ROOT / "version" / "v8" / "circuits" / "rwkv7.json").read_text()
    )
    entries = circuit["required_numerical_contracts"]
    f16_entry = entries["decoder.rwkv7_channelmix_f16"]
    assert f16_entry["selector"]["config_equals"] == {
        "layer_weight_dtypes.ffn_Wk": "fp16",
        "layer_weight_dtypes.ffn_Wv": "fp16",
    }
    assert f16_entry["phases"]["decode"]["contract_id"] == (
        "rwkv7_channelmix_decode_f16"
    )
    accepted = circuit["contract"]["provider_numerical_requirements"][
        "rwkv7_channelmix_decode"
    ]
    assert "rwkv7_channelmix_decode_fp32" in accepted
    assert "rwkv7_channelmix_decode_bf16" in accepted
    assert "rwkv7_channelmix_decode_f16" in accepted
