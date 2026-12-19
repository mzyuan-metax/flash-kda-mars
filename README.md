# flash-kda-mars

## 概述

flash_kda（Flash Kimi Delta Attention）提供 KDA（Kimi Delta Attention）线性注意力的
融合前向计算接口。本仓库是其 Mars HTHPCC（hpcc）源码移植版：纯 Python + Triton 包
（无 native extension），采用上游的 API 契约与测试判据，内核实现为 vendored
flash-linear-attention `fused_recurrent_kda` 的 hcTriton token 级递归路线
（数学语义与上游分块实现等价），并已在真实 Mars GPU 上完成功能验证。

> 上游源：[MoonshotAI/FlashKDA](https://github.com/MoonshotAI/FlashKDA)（MIT，API 契约与测试判据）；
> 内核实现 vendored 自 [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）。
> **Mars 版本**：`flash-kda0.0.1-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `fwd` 融合前向（KDA delta-rule，fp32 状态累加），`out` 原地写入
- `get_workspace_size` 契约（本实现无需 workspace，返回 0）
- bf16 / fp32 dtype；varlen（B==1，`cu_seqlens` int64）
- initial/final state（`[N, H, V, K]`，bf16 或 fp32；final_state 回转调用方 dtype）
- 输入校验按契约执行（K=V=128、contiguous、state 形状等）
- 测试判据对齐上游 err_ratio 口径（vs 纯 torch 参考 ≤ 1e-2）

**不支持 / 已知限制**：
- 仅前向（无 backward，契约固有）
- K=V=128 固定；不支持 GVA（H_v≠H 拒绝）
- 算法路径为 token 级递归（非上游分块并行）：长序列（T≫1k）吞吐低于 chunked 实现；
  chunked 路径受 hcTriton 工具链缺口阻塞（详见 AGENTS.md）
- torch.compile 不可用（mars torch inductor 缺口；本树未使用，无影响）
- 上游大 shape 测试（T=8192、H=96）未纳入验证（token 级递归过慢）；已验证 shape
  覆盖 H∈{2,4}、T∈{128..512}、varlen、bf16 state、门控极值扫描

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.0.1 | 上游 API 契约 + Triton token 级递归内核，真卡全用例通过 |

## 编译

前置条件：纯 Python 包，无需 GPU/编译器（任何有 setuptools 的机器可构建）；
运行需 torch + triton（hpcc 版）；完整环境见 AGENTS.md。

```bash
python3 setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python tests/test_fwd_mars.py
```

测试条件：Mars GPU 真卡；需 export `HPCC_PATH`（triton mars driver 依赖其定位 SDK）；
全部用例与纯 torch 参考在上游 err_ratio 判据内一致、输出有限、无运行时报错；
可选 `KDA_VENDOR_SO` 注入第二参照对比；逐项测试数据在 [AGENTS.md](AGENTS.md)。

## 运行

安装与运行环境建法（独立 venv 桥接 + SDK 环境变量）见 [AGENTS.md](AGENTS.md)；
部署、Demo、模型与算子性能信息见 AGENTS.md。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT；FlashKDA API 契约与测试参考、fla 内核均为
MIT，双署名保留）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.