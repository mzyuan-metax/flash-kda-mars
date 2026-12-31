# flash-kda-mars

[中文版](README_CN.md)

## 1. Overview

flash_kda (Flash Kimi Delta Attention) provides a fused forward computation
interface for KDA (Kimi Delta Attention) linear attention. This repository is
its Mars HTHPCC (hpcc) source port: a pure Python + Triton package (no native
extension) that adopts the upstream API contract and test criteria, with the
kernel implemented as the hcTriton token-level recurrent route of the vendored
flash-linear-attention `fused_recurrent_kda` (mathematically equivalent to the
upstream chunked implementation), functionally verified on real Mars GPUs.

> Upstream: [MoonshotAI/FlashKDA](https://github.com/MoonshotAI/FlashKDA) (MIT, API contract and test criteria);
> kernel implementation vendored from [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 0.0.1 | Upstream API contract + Triton token-level recurrent kernel, all cases pass on real hardware |

Version-line details (including the mars version identifier) see [AGENTS.md](AGENTS.md) and tags.

## 2. Features

**Supported**:

1. `fwd` fused forward (KDA delta-rule, fp32 state accumulation), in-place `out` write
2. `get_workspace_size` contract (this implementation needs no workspace; returns 0)
3. bf16 / fp32 dtypes; varlen (B==1, `cu_seqlens` int64)
4. initial/final state (`[N, H, V, K]`, bf16 or fp32; final_state cast back to the caller's dtype)
5. contract-based input validation (K=V=128, contiguous, state shape, etc.)
6. test criteria aligned with the upstream err_ratio metric (vs pure-torch reference ≤ 1e-2)

**Unsupported / known limits**:

1. forward only (no backward; contract-inherent)
2. K=V=128 fixed; GVA (H_v≠H) rejected
3. token-level recurrent path (not the upstream chunked-parallel one): throughput below
   chunked implementations on long sequences (T≫1k); the chunked route is blocked by an
   hcTriton toolchain gap (evidence in AGENTS.md and `mars/reports/ops-coverage.md`)
4. torch.compile unavailable (mars torch inductor gap; unused in this tree, no impact)
5. the upstream large-shape test (T=8192, H=96) is not included in verification (token-level
   recurrent is too slow); verified shapes cover H∈{2,4}, T∈{128..512}, varlen, bf16 state,
   and a gate-extreme scan

## 3. Functionality

1. Fused KDA linear-attention forward (`flash_kda.fwd`): q/k L2 normalization, KDA gating
   (`A_log`/`dt_bias`/`lower_bound`), beta sigmoid, delta-rule state recurrence and output
   write are fused within the kernel path.
2. Variable-length sequences (varlen) and initial/final recurrent-state read/write are supported.

**Test coverage** (lists in `mars/reports/`, reproducible via `mars/tests/run_functional_tests.sh`):

| Category | Coverage | List |
|---|---|---|
| Operators | 1/1 supported (100%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 2/2 supported (100%) | [api-coverage.md](mars/reports/api-coverage.md) |

1. Operators: the `fused_recurrent_kda` Triton kernel passes on real hardware; 5 numerical
   case groups + 4 GPU smoke items all PASS (vs torch_ref err_ratio ≤ 1e-2; vendor-oracle
   agreement at bf16 noise level); the chunked route and the upstream SM90 csrc route are
   unsupported (evidence in `mars/reports/ops-coverage.md`).
2. Function API: the `fwd` / `get_workspace_size` contract surface passes full-parameter
   validation (including the scale=None, workspace=None, lower_bound=None branches and 16
   input-validation negative cases), see `mars/reports/api-coverage.md`.

## 4. Prompt

```text
On a Mars HTHPCC offline real-card machine: check ht-smi for a free GPU → clone
flash-kda-mars → build with python3 setup.py bdist_wheel -d dist → install via
bash mars/scripts/install_deps.sh (isolated venv) → export HPCC_PATH=/opt/hpcc then
run CUDA_VISIBLE_DEVICES=<gpu> bash mars/tests/run_functional_tests.sh as the one-shot
test entry → confirm via ht-smi that no leftover processes remain.
```

Full version and constraints see [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

Pure Python package; no GPU/compiler required (any machine with setuptools can build);
runtime needs Mars torch + triton (full dependencies in section 8).

```bash
python3 setup.py bdist_wheel -d dist
```

Full build environment, dependencies and real-machine notes see [AGENTS.md](AGENTS.md).

## 6. Verification

```bash
export HPCC_PATH=/opt/hpcc
CUDA_VISIBLE_DEVICES=<gpu> bash mars/tests/run_functional_tests.sh
```

1. Test condition: real Mars GPU; `HPCC_PATH` must be exported (the triton mars driver
   relies on it to locate the SDK; the script exports it automatically).
2. All cases agree with the pure-torch reference within the upstream err_ratio criterion,
   outputs are finite, no runtime errors; optional `KDA_VENDOR_SO` injects a second
   reference for comparison.
3. Per-item test data and criteria see [AGENTS.md](AGENTS.md).

## 7. Run (Demo)

Minimal usage example (Demo); the full walkthrough is section 5 of [mars/PROMPT.md](mars/PROMPT.md):

```python
import torch, flash_kda
B, T, H, D = 1, 128, 2, 128
q = torch.nn.functional.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device='cuda'), p=2, dim=-1).to(torch.bfloat16)
k = q.clone(); v = torch.randn_like(q); g = torch.randn_like(q)
beta = torch.randn(B, T, H, device='cuda', dtype=torch.bfloat16)
A_log = torch.rand(H, device='cuda'); dt_bias = torch.rand(H, D, device='cuda')
out = torch.zeros_like(q)
flash_kda.fwd(q, k, v, g, beta, D ** -0.5, out, A_log, dt_bias, -5.0)
print(out.abs().mean().item())
```

Install and runtime environment setup (isolated venv bridging + SDK environment variables)
see [AGENTS.md](AGENTS.md).

## 8. Requirements

1. **Hardware**: Mars GPU.
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2.6.
3. **Key dependencies** (exact version locks in [mars/requirements.txt](mars/requirements.txt);
   offline install script [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)):

| Dependency | Version | Notes |
|---|---|---|
| torch (hcPyTorch) | 2.13.x | Mars HTHPCC build, provided with the SDK environment |
| triton (hcTriton) | 3.6.x | Mars HTHPCC build, provided with the SDK environment |

## 9. Release Status

1. Each version is released as a tag with a prebuilt wheel attached; see the
   [Releases](../../releases) page.
2. License and citation: see [LICENSE](LICENSE) (MIT; the FlashKDA API contract and test
   reference, and the fla kernel, are all MIT with dual attribution retained); if this
   helps your research, please cite the original work.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
