# PROMPT — flash-kda-mars 完整提示词

结构化操作文档（环境检测 → 获取源码 → 编译 → 安装 → 运行 Demo/测试）。
约束：所有编译与运行在离线真卡机执行；本地只做编辑/git/文档。

## 0. 前置检测

```bash
# 真机环境自检（SDK / GPU 空闲 / 基础环境）
ht-smi | tail -14                      # Process 段应无残留进程
ls /opt/hpcc                           # SDK 在位
~/fa-venv/bin/python -c "import torch, triton; print(torch.__version__, triton.__version__)"
```

## 1. 获取源码

```bash
git clone https://github.com/mzyuan-metax/flash-kda-mars.git
cd flash-kda-mars
```

## 2. 编译（纯 Python+Triton，无需 GPU/编译器）

```bash
python3 setup.py bdist_wheel -d dist
# 产物: dist/flash_kda-0.0.1+<mars版本标识>-py3-none-any.whl
```

## 3. 安装（离线真卡机，独立 venv 桥接）

```bash
bash mars/scripts/install_deps.sh          # 或手工：
# ~/fa-venv/bin/python -m venv --system-site-packages ~/venv-kda-ours
# echo "$HOME/fa-venv/lib/python3.12/site-packages" \
#     > ~/venv-kda-ours/lib/python3.12/site-packages/_base_env.pth
# ~/venv-kda-ours/bin/pip install --no-index --no-deps dist/flash_kda-*-py3-none-any.whl
```

## 4. 运行环境与测试

```bash
export HPCC_PATH=/opt/hpcc                # mars torch 门控：USE_HPCC 依赖此变量
export PATH=/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200   # Triton kernel 编译较重
ht-smi | tail -14                         # 确认目标卡空闲

# 共享机排队（GPU1 为例）：
flock -w 7200 /home/test/.gpu-test.lock \
  env CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_functional_tests.sh

# 长任务防超时：nohup ... > /home/test/kda-test.log 2>&1 & disown + 轮询日志
```

## 5. 最小使用示例（Demo）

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

## 6. 收尾（强制）

```bash
ht-smi | tail -14        # Process 段应显示 no process found（无本任务残留）
```
