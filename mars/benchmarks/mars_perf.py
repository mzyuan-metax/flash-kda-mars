#!/usr/bin/env python3
"""flash-kda-mars perf baseline (FlashKDA forward kernel latency)."""
import statistics
import time

import torch
import flash_kda

B, T, H, K, V = 1, 2048, 8, 128, 128
DT = torch.bfloat16
q = torch.randn(B, T, H, K, device="cuda", dtype=DT)
k = torch.randn(B, T, H, K, device="cuda", dtype=DT)
v = torch.randn(B, T, H, V, device="cuda", dtype=DT)
g = torch.randn(B, T, H, K, device="cuda", dtype=DT)
beta = torch.randn(B, T, H, device="cuda", dtype=DT)
A_log = torch.randn(H, device="cuda", dtype=torch.float32) * 0.1
dt_bias = torch.randn(H, K, device="cuda", dtype=torch.float32) * 0.1
out = torch.empty_like(v)

def med(fn, iters=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

for TT in (512, 1024, 2048):
    qq, kk, vv, gg, bb = (x[:, :TT] for x in (q, k, v, g, beta))
    oo = out[:, :TT]
    t = med(lambda: flash_kda.fwd(qq, kk, vv, gg, bb, None, oo, A_log, dt_bias, None))
    print(f"flashkda_fwd_ms={t:.3f} T={TT} H={H} K={V} us_per_tok={t*1000/TT:.2f}")
print("FKDA_PERF_OK")
