# Phase 3C 代码级备份（source-only / code-only）

本目录是 Phase 3C（冻结检查点机制诊断，零训练）的**受控纯文本源码与预注册协议备份**。不含权重、快照/潜变量张量、原始数据集、日志、缓存或任何凭证。

## 基线锁
- Phase 3C 起始历史归档锁提交：`c78af130b1446966e5a1039edf7f65116cef4d03`（叠加于 Phase 3B 报告提交 `4e575a577d56079e58ea4552421075d6f5235653` 之上；Phase 3C 本地归档提交推进 `HEAD` 后该锁作为历史参照保留）
- `InstinctMJ` 基线：`bfe11a7e8c6200d67b936192b1fa52320a105326` + 既有 Phase 3B 审定 2 文件 opt-in diff（见 `configs/phase3b/instinctmj_phase3b_ir.patch`，SHA-256 `2c04ac3869aea4da99622504c963429878c4cf8a166f97a1bea1a9fd9370328f`；**Phase 3C 零新增 `InstinctMJ` 修改**）
- `mjlab` 基线：`ffdc192d23aea45b60a5193e6dd0dad89f280f95`（干净只读）

## 备份文件清单与 SHA-256

| 原路径（相对 ACP 仓库） | 备份路径 | 字节数 | SHA-256 |
|---|---|---:|---|
| `artifacts/phase3c/scripts/budget_ledger_p3c.py` | `configs/phase3c/scripts/budget_ledger_p3c.py` | 38742 | `f2cfeaf44e371b620b1364a87baa8b47d0a079dda8d704510e559c23154223e5` |
| `artifacts/phase3c/scripts/p3c_common.py` | `configs/phase3c/scripts/p3c_common.py` | 106609 | `3b0c60e31a8b07dd2b9ddaa9c35cf340f2b470ea87162bdd418c15b18e720d2e` |
| `artifacts/phase3c/scripts/run_p3c_collect_snapshots.py` | `configs/phase3c/scripts/run_p3c_collect_snapshots.py` | 46719 | `ef48f013df0fce30b45a8d9df7aec20659a0fcf8a70f21f3970f3a2f055d3015` |
| `artifacts/phase3c/scripts/run_p3c_frozen_diag.py` | `configs/phase3c/scripts/run_p3c_frozen_diag.py` | 75150 | `37777cc660f79e797097181c9a5ec1c237b7ff9aa9bb547baeac99b9aaf85382` |
| `artifacts/phase3c/scripts/run_p3c_ridge_probe.py` | `configs/phase3c/scripts/run_p3c_ridge_probe.py` | 68429 | `05e913445c2625c85af8c0168eb06f5b084ed70c69dceb0115e5ea6e9e14e291` |
| `artifacts/phase3c/scripts/verify_frozen_lock_p3c.py` | `configs/phase3c/scripts/verify_frozen_lock_p3c.py` | 56301 | `65f6859cae51f17a8ac30d9722723040146dcb20a3dcad9298bb623ec9d3450c` |
| `artifacts/phase3c/scripts/analyze_p3c_forensics.py` | `configs/phase3c/scripts/analyze_p3c_forensics.py` | 54771 | `51b6705f54f46f35dfab6b8660d94247918f83d81fb1c39a1c62bc524b576df1` |
| `artifacts/phase3c/scripts/analyze_phase3c.py` | `configs/phase3c/scripts/analyze_phase3c.py` | 99072 | `79e33c08c2af7d93283ad1f77b31a912a74961231ee9af5f91a4f5702c29b923` |
| `artifacts/phase3c/scripts/tests/test_p3c_diag_cpu.py` | `configs/phase3c/scripts/tests/test_p3c_diag_cpu.py` | 83256 | `3d1b8f71255c2117f21fd658e00d20bedc8c65045d2496ea28e2c7543724dd11` |
| `artifacts/phase3c/scripts/tests/test_p3c_ridge_probe_cpu.py` | `configs/phase3c/scripts/tests/test_p3c_ridge_probe_cpu.py` | 18900 | `4e4637b4cc5e39b60a9bb9b8725aca69659fc65091215a3b1d12b5da8871d2ae` |
| `artifacts/phase3c/scripts/tests/test_analyze_phase3c_cpu.py` | `configs/phase3c/scripts/tests/test_analyze_phase3c_cpu.py` | 10664 | `f0ef29f38991a3071a9cdffe8fb9de400c3d667b4c0db497385ea0016a005c3c` |
| `artifacts/phase3c/T0_protocol/preregistered_protocol_p3c.md` | `configs/phase3c/protocol/preregistered_protocol_p3c.md` | 22486 | `e63f9c3c3907407da839bc86db452f4bf53ed5caaf446ebc755f9baa41c17148` |
| `artifacts/phase3c/T0_protocol/preregistered_protocol_p3c.json` | `configs/phase3c/protocol/preregistered_protocol_p3c.json` | 7814 | `fa37789af698689c146f8b45f7142bdc80735c23d11865d5368774a2d9530cee` |

## 校验与复现命令

> **安全警示（请勿在已归档目录内原地重跑写盘脚本）**：以下重生成脚本（`analyze_p3c_forensics.py`、`run_p3c_ridge_probe.py`、`analyze_phase3c.py`）与 GPU 采集/诊断脚本默认会写入 `artifacts/phase3c/` 或 `experiments/phase3c/`。如需复现，请务必在**隔离副本**或通过独立输出目录参数（先查看 `--help`）运行，切勿覆写已审计归档产物。

```bash
cd /root/gpufree-data/ACP
# 1) CPU 单元测试（61 项参数化测试定义）
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python -m pytest -v \
  artifacts/phase3c/scripts/tests/test_p3c_diag_cpu.py \
  artifacts/phase3c/scripts/tests/test_p3c_ridge_probe_cpu.py \
  artifacts/phase3c/scripts/tests/test_analyze_phase3c_cpu.py

# 2) 在隔离副本 / 指定独立输出路径下复跑 CPU 重生成脚本（先查 --help 确认输出路径参数）
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/verify_frozen_lock_p3c.py --help
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/analyze_p3c_forensics.py --help
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/run_p3c_ridge_probe.py --help
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/analyze_phase3c.py --help

# 3) GPU 冻结快照与 T1/T2 诊断（仅在隔离副本需要从头复现时执行，严禁原地覆写已归档实验）
source scripts/setup_project_env.sh
PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/run_p3c_collect_snapshots.py --help
PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/run_p3c_frozen_diag.py --help
```

## 明确排除项
- `__pycache__/`、`.pyc` 字节码
- 所有权重（`*.pt`）、冻结快照/潜变量（`experiments/phase3c/`）、原始数据集（`datasets/`）、账本与大图表输出（仅留本地数据盘 `artifacts/phase3c/`）
- 任何凭证、Token 或宿主机配置
