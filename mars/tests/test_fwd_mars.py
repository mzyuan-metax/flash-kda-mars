"""Real-card verification for flash_kda (Mars HTHPCC port).

Two-track validation:
  1. Pure-torch reference (tests/torch_ref_kda.py, adapted from upstream
     FlashKDA torch_ref) — tolerance-based (err_ratio = RMS diff / RMS ref).
  2. Vendor native wheel oracle: the prebuilt ``flash_kda_C`` extension .so
     (path via env KDA_VENDOR_SO). Same inputs, output/final-state compared.
     Note: the vendor fp32-state paths are known-broken on this SDK (traps /
     NaN); the oracle comparison therefore uses bf16 states or no state.

Run (offline real-card machine) — one-click entry preferred:
  bash mars/tests/run_functional_tests.sh
Standalone:
  export HPCC_PATH=/opt/hpcc
  export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
  export KDA_VENDOR_SO=/path/to/flash_kda_C.cpython-312-x86_64-linux-gnu.so  # optional
  CUDA_VISIBLE_DEVICES=0 python mars/tests/test_fwd_mars.py
"""

import importlib.util
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flash_kda  # noqa: E402  (package under test)
from torch_ref_kda import torch_ref  # noqa: E402

LOWER_BOUND = -5.0


def get_err_ratio(x, y):
    err = (x.detach() - y.detach()).flatten().square().mean().sqrt().item()
    base = (x.detach()).flatten().square().mean().sqrt().item()
    return err / (base + 1e-8)


def load_vendor():
    path = os.environ.get("KDA_VENDOR_SO", "")
    if not path or not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("flash_kda_C", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vendor_fwd(vmod, q, k, v, g, beta, scale, out, A_log, dt_bias,
               initial_state=None, final_state=None, cu_seqlens=None):
    T_total = q.shape[0] * q.shape[1]
    N = (cu_seqlens.numel() - 1) if cu_seqlens is not None else q.shape[0]
    ws = torch.empty(vmod.get_workspace_size(T_total, q.shape[2], N),
                     dtype=torch.uint8, device=q.device)
    vmod.fwd(q, k, v, g, beta, float(scale), out, ws, A_log, dt_bias, LOWER_BOUND,
             initial_state=initial_state, final_state=final_state, cu_seqlens=cu_seqlens)


def make_inputs(B, T, H, D, seed, g_scale=1.0):
    torch.manual_seed(seed)
    q = torch.nn.functional.normalize(
        torch.randn((B, T, H, D), dtype=torch.float32, device='cuda'), p=2, dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn((B, T, H, D), dtype=torch.float32, device='cuda'), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn((B, T, H, D), dtype=torch.bfloat16, device='cuda')
    g = (torch.randn((B, T, H, D), dtype=torch.bfloat16, device='cuda') * g_scale)
    beta = torch.randn((B, T, H), dtype=torch.bfloat16, device='cuda')
    A_log = torch.rand(H, dtype=torch.float32, device='cuda')
    dt_bias = torch.rand(H, D, dtype=torch.float32, device='cuda')
    return q, k, v, g, beta, A_log, dt_bias


def run_case(name, q, k, v, g, beta, A_log, dt_bias,
             initial_state=None, final_state_out=None, cu_seqlens=None, vmod=None):
    scale = 1.0 / math.sqrt(q.shape[-1])
    results = {}

    # our implementation
    out_ours = torch.zeros_like(q)
    fs_ours = torch.zeros_like(final_state_out) if final_state_out is not None else None
    t0 = time.time()
    flash_kda.fwd(q, k, v, g, beta, scale, out_ours, A_log, dt_bias, LOWER_BOUND,
                  initial_state=initial_state.clone() if initial_state is not None else None,
                  final_state=fs_ours, cu_seqlens=cu_seqlens)
    torch.cuda.synchronize()
    results['ours_time'] = time.time() - t0
    results['out_ours'], results['fs_ours'] = out_ours, fs_ours

    # torch reference
    out_ref = torch.zeros_like(q)
    fs_ref = torch.zeros_like(final_state_out) if final_state_out is not None else None
    torch_ref(q, k, v, g, beta, scale, out_ref, A_log, dt_bias, LOWER_BOUND,
              initial_state=initial_state.clone() if initial_state is not None else None,
              final_state=fs_ref, cu_seqlens=cu_seqlens)
    results['out_ref'], results['fs_ref'] = out_ref, fs_ref

    # vendor oracle
    if vmod is not None:
        out_v = torch.zeros_like(q)
        fs_v = torch.zeros_like(final_state_out) if final_state_out is not None else None
        try:
            vendor_fwd(vmod, q, k, v, g, beta, scale, out_v, A_log, dt_bias,
                       initial_state=initial_state.clone() if initial_state is not None else None,
                       final_state=fs_v, cu_seqlens=cu_seqlens)
            torch.cuda.synchronize()
            results['out_vendor'], results['fs_vendor'] = out_v, fs_v
        except Exception as e:
            results['vendor_error'] = str(e).split('\n')[0][:100]

    return results


def compare(name, a, b):
    d = (a.float() - b.float()).abs()
    ra = a.float().abs()
    return dict(max_abs=d.max().item(), mean_abs=d.mean().item(),
                avg_rtol=(d.mean() / (ra.mean() + 1e-8)).item(),
                max_rtol=(d.max() / (ra.max() + 1e-8)).item(),
                err_ratio=get_err_ratio(b, a))


def main():
    vmod = load_vendor()
    print(f"vendor oracle: {'ENABLED' if vmod else 'disabled (set KDA_VENDOR_SO)'}")
    D = 128
    failures = []
    rows = []

    # ---- case definitions -------------------------------------------------
    cases = []

    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 128, 2, D, seed=0)
    cases.append(("nostate_T128_H2", dict(q=q, k=k, v=v, g=g, beta=beta,
                A_log=A_log, dt_bias=dt_bias)))

    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 512, 4, D, seed=1)
    cases.append(("nostate_T512_H4", dict(q=q, k=k, v=v, g=g, beta=beta,
                A_log=A_log, dt_bias=dt_bias)))

    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 256, 2, D, seed=2)
    h0 = (torch.randn(1, 2, D, D, device='cuda') * 0.01).to(torch.bfloat16)
    cases.append(("state_bf16_T256_H2", dict(q=q, k=k, v=v, g=g, beta=beta,
                A_log=A_log, dt_bias=dt_bias, initial_state=h0,
                final_state_out=torch.zeros_like(h0))))

    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 430, 2, D, seed=3)
    seq_lens = [130, 300]
    cu = torch.tensor([0, 130, 430], dtype=torch.long, device='cuda')
    h0v = (torch.randn(2, 2, D, D, device='cuda') * 0.01).to(torch.bfloat16)
    cases.append(("varlen_[130,300]_H2", dict(q=q, k=k, v=v, g=g, beta=beta,
                A_log=A_log, dt_bias=dt_bias, initial_state=h0v,
                final_state_out=torch.zeros_like(h0v), cu_seqlens=cu)))

    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 256, 2, D, seed=4, g_scale=8.0)
    cases.append(("gN0_8_T256_H2", dict(q=q, k=k, v=v, g=g, beta=beta,
                A_log=A_log, dt_bias=dt_bias)))

    # ---- run --------------------------------------------------------------
    for name, kw in cases:
        cu = kw.get('cu_seqlens')
        res = run_case(name, kw['q'], kw['k'], kw['v'], kw['g'], kw['beta'],
                       kw['A_log'], kw['dt_bias'],
                       initial_state=kw.get('initial_state'),
                       final_state_out=kw.get('final_state_out'),
                       cu_seqlens=cu, vmod=vmod)

        line = [f"{name:24s}"]
        c_ref = compare(name, res['out_ref'], res['out_ours'])
        line.append(f"vs_ref: err_ratio={c_ref['err_ratio']:.2e} max_abs={c_ref['max_abs']:.2e}")
        if c_ref['err_ratio'] > 1e-2:
            failures.append(f"{name}: out err_ratio vs torch_ref {c_ref['err_ratio']:.2e} > 1e-2")

        if res['fs_ours'] is not None:
            c_fs = compare(name, res['fs_ref'], res['fs_ours'])
            line.append(f"state: err_ratio={c_fs['err_ratio']:.2e}")
            if c_fs['err_ratio'] > 2e-2:
                failures.append(f"{name}: state err_ratio vs torch_ref {c_fs['err_ratio']:.2e} > 2e-2")

        if 'out_vendor' in res:
            c_v = compare(name, res['out_vendor'], res['out_ours'])
            line.append(f"vs_vendor: err_ratio={c_v['err_ratio']:.2e} max_abs={c_v['max_abs']:.2e} max_rtol={c_v['max_rtol']:.2e}")
            if c_v['max_abs'] > 5e-2 or c_v['err_ratio'] > 1e-2:
                failures.append(f"{name}: vendor mismatch max_abs={c_v['max_abs']:.2e} err_ratio={c_v['err_ratio']:.2e}")
            if 'fs_vendor' in res and res['fs_vendor'] is not None:
                c_fsv = compare(name, res['fs_vendor'], res['fs_ours'])
                line.append(f"fstate vs_vendor: err_ratio={c_fsv['err_ratio']:.2e} max_abs={c_fsv['max_abs']:.2e}")
                if c_fsv['max_abs'] > 5e-2:
                    failures.append(f"{name}: vendor final_state mismatch max_abs={c_fsv['max_abs']:.2e}")
        elif 'vendor_error' in res:
            line.append(f"vendor: ERROR {res['vendor_error']}")

        finite = torch.isfinite(res['out_ours']).all().item()
        if not finite:
            failures.append(f"{name}: non-finite output")
        line.append(f"t={res['ours_time']:.2f}s finite={finite}")
        rows.append("  ".join(line))

    print("\n=== RESULTS ===")
    for r in rows:
        print(r)
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("\nALL PASS")


if __name__ == "__main__":
    main()