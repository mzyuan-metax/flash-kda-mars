# PERF — flash-kda-mars 性能台账（2026-12-26 优化轮 #27）

> 方法：`mars/benchmarks/mars_perf.py`（flash_kda.fwd 前向时延中位 n=20；
> B=1 H=8 K=V=128 bf16；T ∈ {512, 1024, 2048} 扫描证序贯线性）。真机：Mars GPU0 pin，
> fa-venv + triton-mars 3.6（PYTHONPATH 源口径）。
> 复现：`PYTHONPATH=<flash_kda-pkg> CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，B1 H8 K128 bf16）

| T | 时延 ms | µs/token |
|---|---|---|
| 512 | 11.666 | 22.79 |
| 1024 | 23.201 | 22.66 |
| 2048 | 45.395 | 22.17 |

## 解读与优化结论

1. **µs/token 恒定（22.2–22.8）= 时延对 T 严格线性**——序贯 delta-rule 递推
   （逐 token 状态依赖）的 latency-bound 特征实证；非异常慢，是核类别固有面。
2. **chunk 并行扫描路线阻塞在案**（chunk_kda 编译失败实证，AGENTS §定论）——交付核
   = fused_recurrent 序贯路线；本台账即交付路线基线。
3. 与并行注意力类（hstu/flash 族 ms 级 @ 同 T 量级）对照 = **核类别差**（序贯递推
   vs 可并行注意力）——跨类口径入档防误读；KDA 语义面（gate/beta 递推）为产品契约。
4. 批维/头维并行面（B/H 扫描的吞吐扩展）待后续轮补。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc PYTHONPATH=<flash_kda-pkg>
export LD_LIBRARY_PATH=<torch/lib>:/opt/hpcc/ompi/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
