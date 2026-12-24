"""API contract tests for flash_kda (Mars HTHPCC port).

Conditions (file-header requirements):
  - Offline real-card machine with Mars torch + hcTriton installed.
  - ``export HPCC_PATH=/opt/hpcc`` before running (triton mars driver locates
    the SDK through it). The one-click runner does this automatically.
  - Validation-contract cases (negative + positive) run on CPU tensors only
    and need no GPU. The GPU smoke section is skipped automatically when no
    CUDA device is visible.
  - One-click entry: ``bash mars/tests/run_functional_tests.sh`` (recommended);
    standalone: ``CUDA_VISIBLE_DEVICES=1 python mars/tests/test_api_contract.py``

Coverage: public API surface (``fwd`` argument contract, ``scale=None``
default, ``workspace=None`` auto-allocation, ``lower_bound=None`` unbounded
gate form, ``get_workspace_size``) and the input-validation contract
(``_impl.validate_inputs``): rank / K=V=128 / GVA rejection / beta & gate
shapes / dtypes / contiguity / varlen rules / state rules.
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", ".."))

import flash_kda  # noqa: E402
from flash_kda import _impl  # noqa: E402

PASS, FAIL = 0, 0


def check(name, fn):
    global PASS, FAIL
    try:
        fn()
        PASS += 1
        print(f"  [PASS] {name}")
    except Exception as e:  # noqa: BLE001
        FAIL += 1
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")


def expect_raises(name, fn, match=None):
    def _run():
        try:
            fn()
        except ValueError as e:
            if match is not None and match not in str(e):
                raise AssertionError(f"expected error containing {match!r}, got {e}")
            return
        raise AssertionError("expected ValueError, none raised")
    check(name, _run)


def cpu_inputs(B=1, T=4, H=2, D=128, dtype=torch.bfloat16):
    torch.manual_seed(0)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    g = torch.randn(B, T, H, D, dtype=dtype)
    beta = torch.randn(B, T, H, dtype=dtype)
    A_log = torch.rand(H, dtype=torch.float32)
    dt_bias = torch.rand(H, D, dtype=torch.float32)
    return q, k, v, g, beta, A_log, dt_bias


def main():
    print("== public API surface ==")

    def _version_ok():
        assert isinstance(flash_kda.__version__, str), "version not a string"
    check("__version__ present", _version_ok)

    def _ws_fixed():
        assert flash_kda.get_workspace_size(16, 2, 1) == 0, "ws != 0"
    check("get_workspace_size == 0 (T=16,H=2,N=1)", _ws_fixed)

    def _ws_varlen():
        assert flash_kda.get_workspace_size(16, 2, 3) == 0, "ws != 0"
    check("get_workspace_size varlen (T=16,H=2,N=3)", _ws_varlen)

    print("== input validation: positive ==")
    q, k, v, g, beta, A_log, dt_bias = cpu_inputs()
    check("valid fixed-batch inputs accepted",
          lambda: _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias))
    cu = torch.tensor([0, 2, 4], dtype=torch.long)
    st = torch.zeros(2, 2, 128, 128, dtype=torch.bfloat16)
    check("valid varlen inputs + bf16 state accepted",
          lambda: _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias,
                                        initial_state=st, final_state=st.clone(),
                                        cu_seqlens=cu))
    st32 = torch.zeros(1, 2, 128, 128, dtype=torch.float32)
    check("fp32 state accepted",
          lambda: _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias,
                                        initial_state=st32, final_state=st32))

    print("== input validation: negative (contract rejections) ==")
    q3 = q.unsqueeze(0)  # 5D
    expect_raises("rank != 4 rejected",
                  lambda: _impl.validate_inputs(q3, k, v, g, beta, A_log, dt_bias),
                  "4D")
    q64 = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    v64 = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    g64 = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    expect_raises("K != 128 rejected",
                  lambda: _impl.validate_inputs(q64, q64, v64, g64, beta,
                                                A_log, torch.rand(2, 64)),
                  "K = V = 128")
    v_gva = torch.randn(1, 4, 1, 128, dtype=torch.bfloat16)
    expect_raises("GVA (H_v != H) rejected",
                  lambda: _impl.validate_inputs(q, k, v_gva, g, beta, A_log, dt_bias),
                  "GVA")
    expect_raises("beta shape rejected",
                  lambda: _impl.validate_inputs(q, k, v, g, beta[:, 0], A_log, dt_bias),
                  "beta")
    expect_raises("A_log shape rejected",
                  lambda: _impl.validate_inputs(q, k, v, g, beta, A_log[:1], dt_bias),
                  "A_log")
    expect_raises("dt_bias shape rejected",
                  lambda: _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias[0]),
                  "dt_bias")
    expect_raises("q fp32 dtype rejected",
                  lambda: _impl.validate_inputs(q.float(), k, v, g, beta, A_log, dt_bias),
                  "bfloat16")
    expect_raises("A_log bf16 dtype rejected",
                  lambda: _impl.validate_inputs(q, k, v, g, beta,
                                                A_log.to(torch.bfloat16), dt_bias),
                  "float32")
    q_nc = torch.randn(1, 4, 128, 2, dtype=torch.bfloat16).permute(0, 1, 3, 2)
    expect_raises("non-contiguous q rejected",
                  lambda: _impl.validate_inputs(q_nc, k, v, g, beta, A_log, dt_bias),
                  "contiguous")
    qB2 = torch.randn(2, 2, 2, 128, dtype=torch.bfloat16)
    cu2 = torch.tensor([0, 2], dtype=torch.long)
    expect_raises("cu_seqlens with B != 1 rejected",
                  lambda: _impl.validate_inputs(qB2, qB2, qB2, qB2,
                                                torch.randn(2, 2, 2, dtype=torch.bfloat16),
                                                A_log, dt_bias, cu_seqlens=cu2),
                  "B must be 1")
    cu32 = torch.tensor([0, 4], dtype=torch.int32)
    expect_raises("cu_seqlens int32 rejected",
                  lambda: _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias,
                                                cu_seqlens=cu32),
                  "int64")
    st_bad = torch.zeros(1, 2, 64, 128, dtype=torch.bfloat16)
    expect_raises("state shape rejected",
                  lambda: _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias,
                                                initial_state=st_bad),
                  "[N, H, V, K]")
    st_fp16 = torch.zeros(1, 2, 128, 128, dtype=torch.float16)
    expect_raises("state fp16 dtype rejected",
                  lambda: _impl.validate_inputs(q, k, v, g, beta, A_log, dt_bias,
                                                initial_state=st_fp16),
                  "bf16 or fp32")

    print("== GPU smoke (skipped without CUDA device) ==")
    if not torch.cuda.is_available():
        print("  [SKIP] no CUDA device visible")
    else:
        D = 128
        torch.manual_seed(7)
        qg = torch.nn.functional.normalize(
            torch.randn(1, 8, 2, D, device='cuda'), p=2, dim=-1).to(torch.bfloat16)
        kg = torch.nn.functional.normalize(
            torch.randn(1, 8, 2, D, device='cuda'), p=2, dim=-1).to(torch.bfloat16)
        vg = torch.randn(1, 8, 2, D, device='cuda', dtype=torch.bfloat16)
        gg = torch.randn(1, 8, 2, D, device='cuda', dtype=torch.bfloat16)
        bg = torch.randn(1, 8, 2, device='cuda', dtype=torch.bfloat16)
        alog = torch.rand(2, device='cuda')
        dtb = torch.rand(2, D, device='cuda')
        out = torch.zeros_like(qg)

        def smoke_scale_none():
            r = flash_kda.fwd(qg, kg, vg, gg, bg, None, out, alog, dtb, -5.0)
            torch.cuda.synchronize()
            assert r is out and torch.isfinite(out).all()
        check("fwd scale=None default (K**-0.5), returns out", smoke_scale_none)

        def smoke_workspace_none():
            o2 = torch.zeros_like(qg)
            flash_kda.fwd(qg, kg, vg, gg, bg, 1.0 / math.sqrt(D), o2, alog, dtb,
                          -5.0, workspace=None)
            torch.cuda.synchronize()
            assert torch.isfinite(o2).all()
        check("fwd workspace=None auto-path", smoke_workspace_none)

        def smoke_lower_bound_none():
            o3 = torch.zeros_like(qg)
            flash_kda.fwd(qg, kg, vg, gg, bg, 1.0 / math.sqrt(D), o3, alog, dtb,
                          None)  # unbounded gate form, pure-triton softplus
            torch.cuda.synchronize()
            assert torch.isfinite(o3).all()
        check("fwd lower_bound=None unbounded gate", smoke_lower_bound_none)

        def smoke_explicit_workspace():
            o4 = torch.zeros_like(qg)
            ws = torch.empty(flash_kda.get_workspace_size(8, 2, 1),
                             dtype=torch.uint8, device='cuda')
            flash_kda.fwd(qg, kg, vg, gg, bg, 1.0 / math.sqrt(D), o4, alog, dtb,
                          -5.0, workspace=ws)
            torch.cuda.synchronize()
            assert torch.isfinite(o4).all()
        check("fwd explicit workspace keyword accepted", smoke_explicit_workspace)

    print(f"\nRESULT: {PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
