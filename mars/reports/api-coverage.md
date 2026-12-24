# 函数 API 覆盖率清单 — flash-kda-mars

**覆盖率：2/2 支持（100%）**——上游 API 契约面（`fwd` / `get_workspace_size`）
全部验证通过；契约外能力见不支持清单。

复现入口：`bash mars/tests/run_functional_tests.sh`（一键；条件注明于各测试文件头）。

## 支持清单

| API | 说明 | 验证方式与结果 |
|---|---|---|
| `flash_kda.fwd(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound, initial_state=None, final_state=None, cu_seqlens=None, workspace=None)` | KDA 融合前向，out 原地写入；参数面与上游/厂商契约逐参对齐 | `mars/tests/test_fwd_mars.py` 5 组数值用例 PASS（vs torch_ref err_ratio ≤ 1e-2；vs 厂商 oracle bf16 噪声级一致）；`mars/tests/test_api_contract.py` GPU 冒烟覆盖 `scale=None` 默认（K^-0.5）、`workspace=None` 自动路径、`lower_bound=None` 非安全门、显式 workspace 关键字、返回值 identity（返回 out）——4/4 PASS |
| `flash_kda.get_workspace_size(T_total, H, N)` | workspace 字节数契约（本实现无需 workspace） | 返回 0（固定与 varlen 两形态），API 契约测试 PASS |

附加契约面（非上游公开 API，本树内部契约）：

| 项 | 验证结果 |
|---|---|
| `_impl.validate_inputs` 输入校验契约 | 13 项负例全部按契约拒绝（ValueError）：rank≠4、K≠128、GVA（H_v≠H）、beta/A_log/dt_bias 形状、q fp32 dtype、A_log bf16 dtype、non-contiguous、cu_seqlens 配 B≠1、cu_seqlens int32、state 形状、state fp16 dtype；3 项正例通过（固定批、varlen+bf16 state、fp32 state） |
| `flash_kda.__version__` | 存在且为字符串 |

## 不支持清单

| 能力 | 不支持原因 |
|---|---|
| backward / 反向传播 | 上游契约固有仅前向（fwd + get_workspace_size），非移植缺口 |
| GVA（H_v ≠ H） | 契约拒绝（与厂商 backend verifier 一致，validate_inputs 显式 raise） |
| K ≠ V ≠ 128 | 契约固定 K=V=128 |
| varlen B≠1 / cu_seqlens 非 int64 | 契约约束（validate_inputs 显式拒绝） |
| torch.compile 路径 | mars torch inductor 工具链缺口（上游栈问题；本树未使用 torch.compile，无影响） |
| chunked（分块并行）算法入口 | hcTriton `hpcc.shfl.sync` 编译失败实证（见 ops-coverage.md）；对外 API 面不受影响（fwd 语义等价） |
