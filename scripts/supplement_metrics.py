"""Offline evidence check. Run from project root after setup_project_env.sh."""
import json
import os
import re
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

out = Path("artifacts/phase0_supplement")
s = out / "smoke_test"
x = Path("experiments/phase0_supplement/smoke_test")
a, b = [json.loads((s / (f + ".json")).read_text())
        for f in ("run1_result_reconstructed", "run2_resume_result")]
results = {}
loss, steady, samples, gpu, weights = [], [], [], [], []
times = log_bytes = 0
for name, first, last in [("run1", 13, 23), ("run2_resume", 28, 30)]:
    folder = x / name
    events = EventAccumulator(str(folder)).Reload().Scalars("wm/loss")
    loss.extend(v.value for v in events)
    assert [v.step for v in events] == list(range(1 + last - len(events), last + 1))
    dt = np.diff([v.wall_time for v in events])
    if first == 13:
        results["wm_seconds"] = float(dt[:7].mean())
    steady.extend(dt[-(last-first+1):])
    rows = [json.loads(line) for line in (s / f"{name}_monitor.jsonl").read_text().splitlines()]
    gpu.append(rows)
    segment = [r for r in rows if (m := re.match(r"iter_(\d+)_", r["phase"]))
               and first <= int(m[1]) <= last]
    samples.extend(segment)
    times += segment[-1]["elapsed_s"] - segment[0]["elapsed_s"]
    log_bytes += segment[-1]["log_bytes"] - segment[0]["log_bytes"]
    files = [folder / f"{k}_{last}.pt" for k in ("model", "acp_state")]
    model, state = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    assert model["iter"] == state["iteration"] == last
    results[name] = [f.stat().st_size for f in files]
    weights.append(dict(actor={k: v for k, v in model["model_state_dict"].items()
                               if k.startswith("actor.")}, wm=state["wm"], critic=state["critic"]))
for key, before in weights[0].items():
    after = weights[1][key]
    delta = sum((before[k].double()-after[k].double()).square().sum().item()
                for k in before if k.endswith((".weight", ".bias"))) ** .5
    assert np.isfinite(delta) and delta > 0
    results[key + "_23_to_30_l2"] = delta
matches = {k: v["max_abs_diff"] for group in b["resume_verification"].values()
           if isinstance(group, dict) for k, v in group.items() if k.endswith("_match_disk")}
assert len(matches) == 7 and not any(matches.values())
calls = a["policy_calls"] + b["policy_calls"]
assert [row["iter_num"] for row in calls] == list(range(9, 31))
assert all(row.get("finite", row.get("all_finite")) for row in calls)
reward = [row["env_reward_mean_per_env_step"] for run in (a,b) for row in run["collect_calls"][1:]]
assert len(loss) == len(reward) == 30 and np.isfinite([loss, reward]).all()
rows = gpu[0] + gpu[1]
results.update(matches=matches, seconds=float(np.mean(steady)), n=len(steady),
               env_steps_s=10240/np.mean(steady), gpu_samples=len(samples),
               util=np.mean([r["gpu_util_pct"] for r in samples]),
               stable_mib=np.mean([r["gpu_mem_used_mib"] for r in samples]),
               peak_mib=max(r["gpu_mem_used_mib"] for r in rows),
               peak_rss_kib=max(r["main_vmhwm_kb"] for r in rows),
               log_bytes_s=log_bytes/times, wm_loss=[loss[i] for i in (0,22,29)])
fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), layout="constrained")
for ax, values, title in zip(axes[0], (loss, reward), ("World model loss", "Simulation reward / env step")):
    ax.plot(range(1,31), values, ".-", color="#00766c")
    ax.set_title(title)
for key, color in zip(("actor","critic"), ("#00766c","#b45818")):
    y = [r[key+"_delta_l2"] for r in a["policy_calls"]] + [r[key]["delta_l2"] for r in b["policy_calls"]]
    assert min(y) > 0 and np.isfinite(y).all()
    results[key+"_min_l2"] = min(y)
    axes[1,0].plot(range(9,31), y, ".-", label=key, color=color)
axes[1,0].legend()
axes[1,0].set_title("Parameter change per update (L2)")
for ax in [*axes[0], axes[1,0]]:
    ax.axvline(23.5, ls="--", color="#8298ac")
    ax.axvspan(.5, 8.5, color="#edf4f6")
    ax.set(xlim=(.5,30.5), xlabel="Iteration")
ax = axes[1,1]
ax.plot([r["elapsed_s"] for r in gpu[0]], [r["gpu_mem_used_mib"]/1024 for r in gpu[0]],color="#00766c")
ax.set(title="GPU memory / GiB (first process)",xlabel="Elapsed seconds")
for ax in axes.flat:
    ax.grid(alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(out / "metrics.png", dpi=175)
print(json.dumps(results, indent=2))
(out / "metrics.json").write_text(json.dumps(results, indent=2)+"\n")
