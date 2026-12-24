# 算子覆盖率清单 — flash-kda-mars

**覆盖率：1/1 支持（100%）**——本项目计算内核面共 1 个算子路线（`fused_recurrent_kda`
Triton kernel），真卡验证通过；另有 2 条路线不支持（原因见下，均有实证）。

验证环境：Mars GPU 真卡（htcore1000，64-lane warp），HTHPCC SDK 3.10.2.6，
torch 2.13.1+torch2.13.1-hpcc3.10.2.6，triton 3.6.0+mars3.10.2.6（hcTriton），
Python 3.12。判据：vs 纯 torch 参考（上游 torch_ref 口径）err_ratio ≤ 1e-2；
vs 厂商原生 oracle max_abs ≤ 5e-2 且 err_ratio ≤ 1e-2（bf16 噪声级一致）。

## 支持清单

| 算子/内核 | 说明 | 验证方式与结果 |
|---|---|---|
| `fused_recurrent_kda`（Triton，token 级递归，fp32 状态） | 唯一计算内核；q/k L2 归一化、KDA 门控、delta-rule 递推 kernel 内融合；beta sigmoid 主机侧化 | `mars/tests/test_fwd_mars.py`：5 组数值用例（nostate T=128/H=2、nostate T=512/H=4、bf16 init+final state T=256/H=2、varlen [130,300] T=430/H=2、g~N(0,8) 门控极值 T=256/H=2）全部 PASS；`mars/tests/test_api_contract.py` GPU 冒烟 4 项（scale=None / workspace=None / lower_bound=None / 显式 workspace）PASS；vs 厂商 oracle bf16 噪声级一致（实测数据见 AGENTS.md 验证状态） |

## 验证矩阵规模

- 数值用例：5 组（dtype=bf16 输入；H∈{2,4}；T∈{128,256,430,512}；K=V=128 固定）
- 状态路径：bf16 initial/final state、varlen 多序列 state（N=2）
- 门控扫描：g~N(0,1) 与 g~N(0,8) 极值；lower_bound=-5.0（安全门）与 None（非安全门，pure-triton softplus 回退）
- 双参照：纯 torch 参考（上游算法移植）+ 厂商原生 wheel oracle（KDA_VENDOR_SO）

## 不支持清单

| 路线 | 不支持原因（实证） |
|---|---|
| 上游 SM90 CUTLASS/cute csrc 内核轨 | 结构性不兼容（死路定论）：htcc 设备端 asm 仅 `r` 约束（f/d/h/l 全 invalid）；`mma.sync`/`wgmma`/`ldmatrix` 报 invalid instruction；`cp.async.bulk.tensor`/`mbarrier` 报 unexpected token；SDK cute 的 SM 硬件路径全为 CUTE_RUNTIME_ASSERT 桩；Mars GPU 无 TMA 引擎、无 WGMMA（取证见 AGENTS.md 路线决策 1，探测产物 probes/） |
| fla `chunk_kda` 分块 Triton 路线 | 编译失败实证：核心 kernel `chunk_kda_fwd_kernel_intra_sub_chunk` 在全部 12 个 autotune 配置（num_warps∈{1,2,4,8} × num_stages∈{2,3,4}）触发 `custom op 'hpcc.shfl.sync' is unknown`（MLIR→LLIR 翻译层未注册；触发面=bf16/fp32 tile 乘积 feeding tl.trans/tl.dot 布局转换，与 dtype/配置无关）；hcTriton 无源码级稳定绕法（fp32 提升/积后置 trans/去掩码/arange 加载/配置裁剪均试败）。数学语义与 fused_recurrent 路线等价，待工具链修复后可切换 |
