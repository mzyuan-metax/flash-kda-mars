# flash-kda-mars

[English](README.md)

## 1. 概述

flash_kda（Flash Kimi Delta Attention）提供 KDA（Kimi Delta Attention）线性注意力的
融合前向计算接口。本仓库是其 Mars HTHPCC（hpcc）源码移植版：纯 Python + Triton 包
（无 native extension），采用上游的 API 契约与测试判据，内核实现为 vendored
flash-linear-attention `fused_recurrent_kda` 的 hcTriton token 级递归路线
（数学语义与上游分块实现等价），并已在真实 Mars GPU 上完成功能验证。

> 上游源：[MoonshotAI/FlashKDA](https://github.com/MoonshotAI/FlashKDA)（MIT，API 契约与测试判据）；
> 内核实现 vendored 自 [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.0.1 | 上游 API 契约 + Triton token 级递归内核，真卡全用例通过 |

版本线详情（含 mars 版本标识）见 [AGENTS.md](AGENTS.md) 与 tags。

## 2. 特性

**支持**：

1. `fwd` 融合前向（KDA delta-rule，fp32 状态累加），`out` 原地写入
2. `get_workspace_size` 契约（本实现无需 workspace，返回 0）
3. bf16 / fp32 dtype；varlen（B==1，`cu_seqlens` int64）
4. initial/final state（`[N, H, V, K]`，bf16 或 fp32；final_state 回转调用方 dtype）
5. 输入校验按契约执行（K=V=128、contiguous、state 形状等）
6. 测试判据对齐上游 err_ratio 口径（vs 纯 torch 参考 ≤ 1e-2）

**不支持 / 已知限制**：

1. 仅前向（无 backward，契约固有）
2. K=V=128 固定；不支持 GVA（H_v≠H 拒绝）
3. 算法路径为 token 级递归（非上游分块并行）：长序列（T≫1k）吞吐低于 chunked 实现；
   chunked 路径受 hcTriton 工具链缺口阻塞（实证见 AGENTS.md 与 `mars/reports/ops-coverage.md`）
4. torch.compile 不可用（mars torch inductor 缺口；本树未使用，无影响）
5. 上游大 shape 测试（T=8192、H=96）未纳入验证（token 级递归过慢）；已验证 shape
   覆盖 H∈{2,4}、T∈{128..512}、varlen、bf16 state、门控极值扫描

## 3. 功能

1. KDA 线性注意力融合前向计算（`flash_kda.fwd`）：q/k L2 归一化、KDA 门控
   （`A_log`/`dt_bias`/`lower_bound`）、beta sigmoid、delta-rule 状态递推与输出写入
   在 kernel 路径内融合完成。
2. 支持变长序列（varlen）与初始/最终循环状态读写。

**测试覆盖情况**（清单见 `mars/reports/`，复现入口 `mars/tests/run_functional_tests.sh`）：

| 类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 1/1 支持（100%） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 2/2 支持（100%） | [api-coverage.md](mars/reports/api-coverage.md) |

1. 算子：`fused_recurrent_kda` Triton kernel 真卡通过；5 组数值用例 + 4 项 GPU 冒烟
   全部 PASS（vs torch_ref err_ratio ≤ 1e-2，vs 厂商 oracle bf16 噪声级一致）；
   chunked 路线与上游 SM90 csrc 路线不支持（实证原因见 `mars/reports/ops-coverage.md`）。
2. 函数 API：`fwd` / `get_workspace_size` 契约面全参数验证通过（含 scale=None、
   workspace=None、lower_bound=None 分支与 16 项输入校验负例），
   见 `mars/reports/api-coverage.md`。

## 4. 提示词

```text
在 Mars HTHPCC 离线真卡机上：检测 ht-smi GPU 空闲 → clone flash-kda-mars →
python3 setup.py bdist_wheel -d dist 构建 → bash mars/scripts/install_deps.sh
安装（独立 venv）→ export HPCC_PATH=/opt/hpcc 后
CUDA_VISIBLE_DEVICES=<gpu> bash mars/tests/run_functional_tests.sh 一键测试 →
ht-smi 确认无残留进程。
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

纯 Python 包，无需 GPU/编译器（任何有 setuptools 的机器可构建）；
运行需 Mars 版 torch + triton（完整依赖见第 8 节）。

```bash
python3 setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
export HPCC_PATH=/opt/hpcc
CUDA_VISIBLE_DEVICES=<gpu> bash mars/tests/run_functional_tests.sh
```

1. 测试条件：Mars GPU 真卡；需 export `HPCC_PATH`（triton mars driver 依赖其定位 SDK，
   脚本自动导出）。
2. 全部用例与纯 torch 参考在上游 err_ratio 判据内一致、输出有限、无运行时报错；
   可选 `KDA_VENDOR_SO` 注入第二参照对比。
3. 逐项测试数据与判据见 [AGENTS.md](AGENTS.md)。

## 7. 运行（Demo）

最小使用示例（Demo）；完整操作走法见 [mars/PROMPT.md](mars/PROMPT.md) 第 5 节：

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

安装与运行环境建法（独立 venv 桥接 + SDK 环境变量）见 [AGENTS.md](AGENTS.md)。

## 8. Requirements

1. **硬件**：Mars GPU。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6。
3. **关键依赖**（精确版本锁定见 [mars/requirements.txt](mars/requirements.txt)；
   离线安装脚本 [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（hcPyTorch） | 2.13.x | Mars HTHPCC 构建，随 SDK 环境提供 |
| triton（hcTriton） | 3.6.x | Mars HTHPCC 构建，随 SDK 环境提供 |

## 9. Release 情况

1. 各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
2. 许可与引用：见 [LICENSE](LICENSE)（MIT；FlashKDA API 契约与测试参考、fla 内核均为
   MIT，双署名保留）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
