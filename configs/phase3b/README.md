# Phase 3B 代码级备份（source-only / code-only）

本目录是 Phase 3B（I-R 辅助高程头干预实验）的**受控代码备份**。只包含经审查的最小源代码、测试、hook 与 InstinctMJ 两处源码改动的补丁；不包含权重、数据集、日志、原始 artifact 包、缓存或任何凭证。

## 基线

- ACP 基线提交（本备份所归档文档的提交）：`4e575a577d56079e58ea4552421075d6f5235653`
- InstinctMJ 基线提交：`bfe11a7e8c6200d67b936192b1fa52320a105326`（分支 `phase1/h0-done-guard`）
- 运行环境/项目根（原路径）：`/root/gpufree-data/ACP`

## 1. InstinctMJ 补丁

补丁为相对 `bfe11a7` 的纯文本 git diff，仅覆盖以下两个已审查源码文件：

- 原路径：`/root/gpufree-data/ACP/InstinctMJ/src/instinct_mj/rl/acp/config.py`
- 原路径：`/root/gpufree-data/ACP/InstinctMJ/src/instinct_mj/rl/acp/runner.py`
- 备份路径：`configs/phase3b/instinctmj_phase3b_ir.patch`
- 补丁 SHA-256：`2c04ac3869aea4da99622504c963429878c4cf8a166f97a1bea1a9fd9370328f`

应用补丁后两个文件的期望 SHA-256（与归档时工作区脏状态一致）：

| 文件 | SHA-256 |
|---|---|
| `src/instinct_mj/rl/acp/config.py` | `0f2243fe0d547b2c357facfde5e97ffde5698674e7288b40a8d47189f9e5268c` |
| `src/instinct_mj/rl/acp/runner.py` | `9e7d635d85774c1ade220a9fee7a36926115121dd3338c4c6ae0515ce7f1cd7a` |

### 补丁校验/恢复命令

在干净的 `bfe11a7` 工作树上执行（不会修改本项目归档的原工作区）：

```bash
cd /root/gpufree-data/ACP/InstinctMJ
git rev-parse HEAD   # 应为 bfe11a7e8c6200d67b936192b1fa52320a105326

# 仅检查（不改动文件）
git apply --check ../configs/phase3b/instinctmj_phase3b_ir.patch

# 应用
git apply ../configs/phase3b/instinctmj_phase3b_ir.patch

# 校验结果
sha256sum src/instinct_mj/rl/acp/config.py src/instinct_mj/rl/acp/runner.py
```

> 注意：若工作区已存在这两处改动，`git apply` 会失败；请先确认工作区状态，不要盲目重置既有证据。

## 2. Phase 3B 复现脚本/测试/hook（纯文本源码）

原路径均位于 `/root/gpufree-data/ACP/artifacts/phase3b/scripts/`，备份位于
`/root/gpufree-data/ACP/configs/phase3b/scripts/`（保持相同相对路径）。

| 原路径（相对 ACP 仓库） | 备份路径（相对 ACP 仓库） | SHA-256 |
|---|---|---|
| `artifacts/phase3b/scripts/analyze_phase3b.py` | `configs/phase3b/scripts/analyze_phase3b.py` | `6661513a1cc45e9fde9a9ba33531e6294124e0cd17a81a53898e14ef8265679c` |
| `artifacts/phase3b/scripts/budget_ledger_p3b.py` | `configs/phase3b/scripts/budget_ledger_p3b.py` | `5eefb7d42350dc12336eb02c00a143e0a47d929d44733358325a27bc22b5062f` |
| `artifacts/phase3b/scripts/hook/phase3b_depth_hook.py` | `configs/phase3b/scripts/hook/phase3b_depth_hook.py` | `256ce33342050990890c03882086b08bf1ad50cc61fe7d84d1a0d4bdbd6d01a3` |
| `artifacts/phase3b/scripts/hook/sitecustomize.py` | `configs/phase3b/scripts/hook/sitecustomize.py` | `a4f6dc377014b6b712c9714efc53ef78a18435a450fb2149de31f975425ee810` |
| `artifacts/phase3b/scripts/run_phase3b_eval.py` | `configs/phase3b/scripts/run_phase3b_eval.py` | `63f06e0c7892fe2747c8046b857b42a946db418f3ba20566ced35d8c9334c0b9` |
| `artifacts/phase3b/scripts/run_phase3b_smoke.py` | `configs/phase3b/scripts/run_phase3b_smoke.py` | `235e20a81fcd60bba7949cee1e4d513c1ec95a393b2b09fee848fdc42d6285d1` |
| `artifacts/phase3b/scripts/run_phase3b_train.py` | `configs/phase3b/scripts/run_phase3b_train.py` | `e1eaea370cc07d560fb6cb8be46ad257105dc22ea3b137d6c34b1acf359ec6cd` |
| `artifacts/phase3b/scripts/tests/test_analyze_phase3b.py` | `configs/phase3b/scripts/tests/test_analyze_phase3b.py` | `1a9a6bf54cddc3574095ca4e9c2135cb60203d4abb8af6043f3fc054fd5e0946` |
| `artifacts/phase3b/scripts/tests/test_phase3b_ir_cpu.py` | `configs/phase3b/scripts/tests/test_phase3b_ir_cpu.py` | `c0b50394541e42e81783bc79f129385adfde9ced7f8d1c7d2ed342af5f55e05f` |
| `artifacts/phase3b/scripts/tests/test_phase3b_ir_cpu_suite.py` | `configs/phase3b/scripts/tests/test_phase3b_ir_cpu_suite.py` | `075f5c4ac54035c81a6bd747765b98a3024216e887b4d31944ad46e321017728` |
| `artifacts/phase3b/scripts/tests/test_phase3b_wrappers_cpu.py` | `configs/phase3b/scripts/tests/test_phase3b_wrappers_cpu.py` | `d215ea40309cbffa84cfe9dcd94c6fd1021dad23c7a96f6d1898750e3907d30c` |

### 脚本校验/恢复命令

```bash
cd /root/gpufree-data/ACP

# 校验备份文件完整性（逐项对照上表）
sha256sum configs/phase3b/scripts/analyze_phase3b.py \
  configs/phase3b/scripts/budget_ledger_p3b.py \
  configs/phase3b/scripts/hook/phase3b_depth_hook.py \
  configs/phase3b/scripts/hook/sitecustomize.py \
  configs/phase3b/scripts/run_phase3b_eval.py \
  configs/phase3b/scripts/run_phase3b_smoke.py \
  configs/phase3b/scripts/run_phase3b_train.py \
  configs/phase3b/scripts/tests/test_analyze_phase3b.py \
  configs/phase3b/scripts/tests/test_phase3b_ir_cpu.py \
  configs/phase3b/scripts/tests/test_phase3b_ir_cpu_suite.py \
  configs/phase3b/scripts/tests/test_phase3b_wrappers_cpu.py

# 恢复到空目录或已备份后的目标位置（保持相对路径）
mkdir -p artifacts/phase3b/scripts
cp -a configs/phase3b/scripts/. artifacts/phase3b/scripts/
```

## 明确排除项

以下内容未纳入本备份，仍仅保存在本地原始位置（或被 `.gitignore` 忽略）：

- `artifacts/phase3b/scripts/**/__pycache__/`（`.pyc` 字节码）
- `artifacts/phase3b/` 下的原始实验产物：账本、CSV/JSON/PNG/PDF、评估/训练日志、checkpoint/权重、`experiments/`、`datasets/`、`logs/`、`checkpoints/` 等
- 本地环境、认证信息与任何凭证

原始未跟踪文件与 `InstinctMJ` 脏工作区在归档时未被修改。
