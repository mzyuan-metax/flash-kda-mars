# AGENTS.md — flash-kda-mars

flash_kda 0.0.1 在 **Mars HTHPCC（hpcc/mars）栈** 上的移植树。
纯 Python + Triton 包，**无 CUDA C++/native extension**，wheel 为 `py3-none-any`。

- **上游源**：`https://github.com/MoonshotAI/FlashKDA.git`（MoonshotAI/FlashKDA，
  移植基线 commit `b8a96a6`，version 0.0.1，与厂商镜像版本线一致）。
  上游 csrc 为 SM90-only CUTLASS/cute 实现（TMA + GMMA + warp 特化流水线，
  仅支持 `90a/100a/103a/120a`），**在 htcore1000 上结构性不兼容**（见「路线决策」）。
  本树采用上游的 **API 契约**（`fwd`/`get_workspace_size` 语义与参数面）与
  **测试判据**（`tests/torch_ref.py` 的算法参考），内核实现改为 Triton。
- **内核来源**：flash-linear-attention（fla）0.5.0 的 `fused_recurrent_kda`
  Triton kernel（MIT 许可，vendored 于 `flash_kda/_vendor/`，含
  `fla/ops/utils/{op,softplus}` 最小依赖与 `compat.py` 内联 shim）。
- **验证环境**：Mars GPU（htcore1000，64-lane warp）真卡，HTHPCC SDK 3.10.2.6，
  torch 2.13.1+torch2.13.1-hpcc3.10.2.6，triton 3.6.0+mars3.10.2.6（hcTriton），
  Python 3.12。真卡功能验证全部通过（见「验证数据」与「测试覆盖明细」）。


> **Mars 版本**：`flash-kda0.0.1-hpcc3.10.2.6`。

## 路线决策（为什么是这个实现）

1. **上游 SM90 源码经 cu-bridge 移植 = 死路（已实证）**。htcc 设备端 asm 仅支持
   `r` 约束（`f/d/h/l` 全部 invalid）；`mma.sync.m16n8k16`/`wgmma.*`/`ldmatrix`/
   `stmatrix` 报 `invalid instruction`，`cp.async.bulk.tensor`/`mbarrier.*` 报
   `unexpected token`；SDK 自带 cute 的 SM75/80/90 硬件路径全部是
   `CUTE_RUNTIME_ASSERT` 桩（强制定义 `CUTE_ARCH_*_ENABLED` 宏也无效——函数体
   本身就是桩）。Mars GPU 无 TMA 引擎、无 WGMMA。
2. **fla 的 chunk_kda Triton 路径（wy 表示 + 三角求解多 kernel 管线）在 Mars GPU 上
   不可编译**：核心 kernel `chunk_kda_fwd_kernel_intra_sub_chunk` 在全部 12 个
   autotune 配置（num_warps∈{1,2,4,8} × num_stages∈{2,3,4}）下均触发
   `custom op 'hpcc.shfl.sync' is unknown`（MLIR→LLIR 翻译层，SDK mlir-translate
   未注册该 op；捆绑 mlir-opt 无 hpcc→LLVM pass 可替代）。逐段二分定位：触发面为
   bf16/fp32 tile 乘积 feeding `tl.trans`/`tl.dot` 的布局转换（与 dtype、
   autotune 配置、block_ptr/arange 加载方式均无关）；同管线中 gate/l2norm/
   token_parallel kernel 可正常编译，仅 intra 核命中。hcTriton 侧无源码级稳定
   绕法（已试：fp32 提升、积后置 trans、去掩码广播、arange 加载、配置裁剪）。
3. **选定：fla `fused_recurrent_kda`（token 级递归单 kernel，fp32 状态）**。
   结构更简单（无 wy 表示/无三角求解/无 trans 布局转换），在 Mars GPU 上直接编译
   通过，且与厂商原生 wheel 输出在 bf16 噪声级一致（验证数据见下）。
   数学语义与上游 chunked 实现完全等价（同一 KDA delta-rule 前向）。

## 构建（wheel）

无需 GPU、无需 cu-bridge，任何有 setuptools 的机器可构建：

```bash
cd <tree-root>
python3 setup.py bdist_wheel -d dist
# 产物: dist/flash_kda-0.0.1+mars3.10.2.6torch2.13-py3-none-any.whl
```

## 安装与运行（离线真卡机）

运行依赖 torch（hcPyTorch）与 triton（hcTriton），精确版本锁定见
`mars/requirements.txt`。**不要往共享 `~/fa-venv` 里 pip install**；
用独立 venv + `.pth` 借用 fa-venv site-packages（一键脚本自动完成）：

```bash
bash mars/scripts/install_deps.sh    # 离线感知：检查基础环境 → 建独立 venv → 离线装 wheel
```

手工等价步骤（排错用）：

```bash
~/fa-venv/bin/python -m venv --system-site-packages ~/venv-kda-ours
echo "$HOME/fa-venv/lib/python3.12/site-packages" \
    > ~/venv-kda-ours/lib/python3.12/site-packages/_base_env.pth
~/venv-kda-ours/bin/pip install --no-index --no-deps \
    ~/flash-kda-wheels/flash_kda-0.0.1+mars3.10.2.6torch2.13-py3-none-any.whl
```

一键功能测试（环境自动导出：HPCC_PATH / LD_LIBRARY_PATH /
HTCC_TOOLCHAIN_PROGRAM_TIMEOUT；mars torch 以 `USE_HPCC = bool(os.getenv("HPCC_PATH"))`
门控，**HPCC_PATH 必须 export**，否则走不到 hpcc 设备路径）：

```bash
ht-smi   # 先确认目标卡空闲
# 共享机排队（flock 锁）+ 长任务防超时（nohup + 轮询日志）：
flock -w 7200 /home/test/.gpu-test.lock \
  env CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_functional_tests.sh
# 或：nohup ... > /home/test/kda-test.log 2>&1 & disown
```

测试内容：`mars/tests/test_api_contract.py`（API 契约 + 输入校验负例 + GPU 冒烟）
与 `mars/tests/test_fwd_mars.py`（数值对拍：torch_ref + 厂商 oracle）。
厂商 oracle 对比（可选）：`export KDA_VENDOR_SO=<flash_kda_C .so 路径>`
（runner 默认探测 venv-kda-vendor site-packages），测试脚本会把厂商原生实现
作为第二参照同输入对比。

## 真卡验证数据（Mars GPU，CUDA_VISIBLE_DEVICES=1，2026-12-18）

判据（对齐上游 test_fwd.py 的 err_ratio = RMS diff / RMS ref 口径）：
vs 纯 torch 参考 err_ratio ≤ 1e-2（上游对 fp64 gold 的 assert_close 阈值为 0.006，
本参考为 fp32 且含 bf16 量化，取 1e-2）；vs 厂商 oracle max_abs ≤ 5e-2 且
err_ratio ≤ 1e-2。全部用例输出有限、stderr 零 HCR 报错。

| 用例 | vs torch_ref err_ratio | state vs ref | vs 厂商 err_ratio | vs 厂商 max_abs | vs 厂商 max_rtol | final_state vs 厂商 (err_ratio / max_abs) | 结果 |
|---|---|---|---|---|---|---|---|
| nostate B=1 T=128 H=2 | 4.13e-03 | — | 5.35e-03 | 2.44e-04 | 6.67e-03 | — | PASS |
| nostate B=1 T=512 H=4 | 4.01e-03 | — | 4.77e-03 | 4.88e-04 | 6.76e-03 | — | PASS |
| bf16 init+final B=1 T=256 H=2 | 4.07e-03 | 3.12e-03 | 4.97e-03 | 2.44e-04 | 5.59e-03 | 3.79e-03 / 1.95e-03 | PASS |
| varlen [130,300] B=1 T=430 H=2 | 4.01e-03 | 3.19e-03 | 4.94e-03 | 4.88e-04 | 8.10e-03 | 3.86e-03 / 3.91e-03 | PASS |
| g~N(0,8) B=1 T=256 H=2 | 4.02e-03 | — | 4.99e-03 | 2.44e-04 | 5.00e-03 | — | PASS |

附加冒烟：`lower_bound=None`（非安全门形式 `-exp(A_log)*softplus(g+dt_bias)`，
走 pure-triton softplus 回退）输出有限，通过。

输入构造对齐上游 test_fwd.py：q/k 为 L2 归一化（fp32 normalize → bf16），
v/g/beta bf16 randn，A_log=U(0,1)，dt_bias=U(0,1)，lower_bound=-5.0，
scale=1/sqrt(128)；state 用例 initial_state=randn*0.01→bf16 [N,H,V,K]。

### 2026-12-24 复验（功能测试闭环）

- **环境核实**：venv-kda-ours 安装物与 HEAD 树逐文件 md5 一致；本轮负例测试
  发现 `validate_inputs` 在 rank 检查前先解包 shape（5D 输入报 unpack 错误而
  非契约消息）——已修复（dim 检查前置），wheel 重建并重装机上 venv
  （日志 `/home/test/kda-reinstall.log`），安装物复验与 HEAD 一致。
- **一键测试**：`mars/tests/run_functional_tests.sh`（flock 排队 + GPU1）：
  - API 契约（`mars/tests/test_api_contract.py`）：**23/23 PASS**——
    API 面 3 项 + 校验正例 3 项 + 校验负例 13 项 + GPU 冒烟 4 项
    （scale=None / workspace=None / lower_bound=None / 显式 workspace）。
  - 数值对拍（`mars/tests/test_fwd_mars.py`，厂商 oracle ENABLED）：
    **5/5 PASS**，逐项数据与 2026-12-18 表完全一致（确定性复现）。

### 测试覆盖明细

- **覆盖率清单**：算子 1/1（100%）→ `mars/reports/ops-coverage.md`；
  函数 API 2/2（100%）→ `mars/reports/api-coverage.md`（不支持项含实证原因）。
- **测试代码**（一键复现，条件注明于文件头）：`mars/tests/run_functional_tests.sh`
  （入口，自动导出 HPCC_PATH 等环境）→ `test_api_contract.py` + `test_fwd_mars.py`
  + `torch_ref_kda.py`（上游 torch_ref 移植参考）。
- **验证矩阵规模**：数值用例 5 组（H∈{2,4}、T∈{128,256,430,512}、varlen、
  bf16 state、g 极值）+ API/校验 23 项；双参照（torch_ref + 厂商 oracle）。

## 适配清单（上游/来源 → 本树）

1. **内核实现替换**：上游 SM90 CUTLASS/cute csrc（不可移植，见路线决策 1）→
   vendored fla `fused_recurrent_kda` Triton kernel。API 契约（`fwd` 参数面、
   in-place `out`、`get_workspace_size`）与厂商 `flash_kda/__init__.py` 逐参对齐
   （含 `workspace=None` 关键字；本实现无需 workspace，`get_workspace_size` 返回 0）。
2. **fla 依赖内联化**（flash_prefill-mars 先例模式）：新增
   `flash_kda/_vendor/compat.py` 内联 `input_guard`（轻量透传；输入校验由
   `flash_kda._impl.validate_inputs` 承担）与能力旗标
   `IS_GATHER_SUPPORTED=False`、`IS_NVIDIA=False`（softplus 因此走 pure-triton
   回退而非 PTX asm——Mars GPU 上 asm fp32 约束不可用）、`IS_AMD/IS_TF32_SUPPORTED=False`。
   vendored 三文件（`fused_recurrent.py`/`op.py`/`softplus.py`）仅改 import 行。
3. **beta sigmoid 主机侧化**：参考原生 kernel 在 kernel 内融合 beta sigmoid；
   fla kernel 期望 post-sigmoid beta，故 `_impl.fwd` 在 launch 前做
   `torch.sigmoid(beta.float()).to(bf16)`。数值差异在 bf16 噪声级（vs 厂商
   max_abs ≤ 4.9e-4 已含此效应）。
4. **state 布局/类型映射**：契约 state 为 `[N, H, V, K]`（bf16 或 fp32）；
   以 `transpose_state_layout=True` 对接 fla（其 `[N, HV, V, K]` 布局同构）；
   `final_state` 由 kernel fp32 输出 `copy_` 回转调用方 dtype。GVA（H_v≠H）
   拒绝（与厂商 backend verifier 一致）。
5. **上游测试参考移植**：`mars/tests/torch_ref_kda.py` 来自上游 `tests/torch_ref.py`
   （MoonshotAI/FlashKDA，MIT）。上游用 inline PTX CUDA extension 做近似 sigmoid
   以逐位对齐 kernel——htcc 不支持 fp32 asm 约束，无法编译；本版本以
   `torch.sigmoid`（fp32）替代，参考实现精度反而高于 kernel 路径，判据为
   tolerance 而非 bit-exact。`torch.mm(out_dtype=fp32)` 改写为显式 fp32 matmul。
6. **输入校验**：K=V=128、bf16/fp32 dtype、contiguous、varlen B==1、
   state 形状 `[N,H,V,K]` 等按契约校验（`_impl.validate_inputs`）。

## 已知限制

- **算法路径为 token 级递归**（fused recurrent，O(T) 顺序步/程序），非上游的
  分块并行实现。正确性已验证；长序列（T≫1k）下吞吐低于 chunked 实现。
  chunked Triton 路径的 hcTriton 阻塞（hpcc.shfl.sync 布局转换缺口）修复后可切换。
- **hcTriton 缺口（上游栈问题，非本树引入）**：tile 乘积 feeding trans/dot 的
  布局转换触发 `hpcc.shfl.sync`，SDK mlir-translate 不识别；bf16 tile 级
  `tl.sum` 另有 lowering 缺口（flash_prefill-mars 已记录）。本实现已绕开两者。
- **厂商原生 oracle 的 fp32 state 路径在本 SDK 上有缺陷**（实测：fp32
  final_state → ATU trap；非零 fp32 initial_state → NaN 输出；bf16 state 正常）。
  本实现经 fla fp32 计算路径无此问题；与厂商对比请使用 bf16 state 或无 state。
- **torch.compile 不可用**（mars torch 2.13 inductor 缺口，flash_prefill 先例）：
  本树未使用 torch.compile，无影响。
- **算子约束（契约固有）**：仅前向（无 backward）；K=V=128；不支持 GVA；
  varlen 要求 B==1 且 cu_seqlens int64。
- **上游大 shape 测试（B=1,T=8192,H=96）未纳入本树验证**：token 级递归在
  H=96 下过慢，超出算子级移植验证范围；已验证 shape 覆盖 H∈{2,4}、T∈{128..512}、
  varlen、bf16 state、g~N(0,8) 门控极值扫描。

## 铁律自查

- 全树无团队受限字样（大小写不敏感 grep 为零；硬件/栈名一律
  "Mars GPU"、"HTHPCC / hpcc / mars"）。
- 无任何 CI 配置（.github/、.gitlab-ci.yml、azure-pipelines.yml、.travis.yml、.ci/）。
- 不含离线机 IP/口令等运维信息。