"""Phase 1 training curves from TensorBoard events and the passive monitor.

CPU only. Reads events, monitor.jsonl and an optional reward JSON. Does not
write those inputs and does not start an evaluation. Missing samples stay
blank. Monitor rows that repeat a logged iteration collapse to that log_it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
TAGS = {
    "wm_loss": "wm/loss",
    "wm_err_8step": "wm/err_8step",
    "wm_contact_bce": "wm/contact_bce",
    "policy_loss": "policy/loss",
    "critic_value_loss": "critic/value_loss",
    "imagination_reward": "imagination/reward",
    "episode_length": "sim/episode_length",
    "terminated_fraction": "sim/terminated_fraction",
    "it_per_s": "perf/it_per_s",
    "max_mem_gb": "perf/max_mem_gb",
}
TB_COLUMNS = ("step", *TAGS)


def setup_font() -> str:
    font_manager.fontManager.addfont(FONT)
    name = font_manager.FontProperties(fname=FONT).get_name()
    matplotlib.rcParams["font.family"] = name
    matplotlib.rcParams["axes.unicode_minus"] = False
    return name


def find_event_dirs(experiment: Path) -> list[Path]:
    found = sorted({path.parent for path in experiment.rglob("events.out.tfevents*")})
    if not found:
        raise SystemExit(f"no TensorBoard events under {experiment}")
    return found


def load_scalars(event_dirs: list[Path], until: int) -> tuple[dict[str, dict[int, float]], dict]:
    merged: dict[str, dict[int, tuple[float, float]]] = {name: {} for name in TAGS}
    beyond = {name: 0 for name in TAGS}
    for folder in event_dirs:
        accumulator = EventAccumulator(str(folder), size_guidance={"scalars": 0})
        accumulator.Reload()
        present = set(accumulator.Tags().get("scalars", []))
        for name, tag in TAGS.items():
            if tag not in present:
                continue
            for event in accumulator.Scalars(tag):
                step = int(event.step)
                if step > until:
                    beyond[name] += 1
                    continue
                previous = merged[name].get(step)
                if previous is None or event.wall_time >= previous[1]:
                    merged[name][step] = (float(event.value), float(event.wall_time))
    series = {name: {step: value[0] for step, value in steps.items()} for name, steps in merged.items()}
    info = {"event_dirs": [str(path) for path in event_dirs], "points_after_until": beyond}
    return series, info


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    rows, bad = [], 0
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def dedupe_last(rows: list[dict], key_fn) -> tuple[list[dict], int]:
    """Keep the last row for each key. Rows with a null key are dropped."""
    chosen: dict = {}
    order: list = []
    dropped = 0
    for row in rows:
        key = key_fn(row)
        if key is None:
            dropped += 1
            continue
        if key in chosen:
            dropped += 1
        else:
            order.append(key)
        chosen[key] = row
    return [chosen[key] for key in order], dropped


def reward_record(stats: dict, source: str) -> dict | None:
    if not isinstance(stats, dict) or stats.get("log_it") is None:
        return None
    window = stats.get("window_since_last_flush") or {}
    return {
        "log_it": int(stats["log_it"]),
        "source": source,
        "reward_mean_per_env_step": stats.get("reward_mean_per_env_step"),
        "window_reward_mean_per_env_step": window.get("reward_mean_per_env_step"),
        "env_steps_count": stats.get("env_steps_count"),
        "done_fraction": stats.get("done_fraction"),
        "rewards_all_finite": stats.get("rewards_all_finite"),
    }


def load_real_reward(monitor_rows: list[dict], reward_path: Path | None, until: int) -> tuple[list[dict], dict]:
    raw = []
    for row in monitor_rows:
        block = row.get("real_sim_reward") or {}
        if not block.get("available"):
            continue
        record = reward_record(block.get("reward_stats"), "monitor")
        if record is not None and record["log_it"] <= until:
            raw.append(record)
    file_record = None
    if reward_path is not None and reward_path.is_file():
        file_record = reward_record(json.loads(reward_path.read_text()), "reward_file")
        if file_record is not None and file_record["log_it"] <= until:
            raw.append(file_record)
    grouped: dict[int, list[dict]] = {}
    for record in raw:
        grouped.setdefault(record["log_it"], []).append(record)
    merged = []
    conflicts = []
    for log_it in sorted(grouped):
        items = grouped[log_it]
        file_items = [item for item in items if item["source"] == "reward_file"]
        monitor_items = [item for item in items if item["source"] == "monitor"]
        chosen = file_items[-1] if file_items else monitor_items[-1]
        sources = []
        if monitor_items:
            sources.append("monitor")
        if file_items:
            sources.append("reward_file")
        means = {item["reward_mean_per_env_step"] for item in items}
        conflict = len(means) > 1
        if conflict:
            conflicts.append({"log_it": log_it, "values": [item["reward_mean_per_env_step"] for item in items]})
        chosen = dict(chosen)
        chosen["source"] = "+".join(sources)
        chosen["conflict"] = conflict
        merged.append(chosen)
    info = {
        "monitor_reward_rows": sum(1 for item in raw if item["source"] == "monitor"),
        "reward_file": None if file_record is None else file_record["log_it"],
        "deduped": len(merged),
        "collapsed": len(raw) - len(merged),
        "conflicts": conflicts,
    }
    return merged, info


def load_monitor_gpu(rows: list[dict], until: int) -> tuple[list[dict], dict]:
    kept = []
    for row in rows:
        last_it = (row.get("iterations") or {}).get("last_it")
        if last_it is None or int(last_it) > until:
            continue
        losses = row.get("losses_metrics_latest") or {}
        throughput = row.get("throughput") or {}
        kept.append(
            {
                "log_it": int(last_it),
                "ts_iso": row.get("ts_iso"),
                "gpu_mem_used_mib": row.get("gpu_mem_used_mib"),
                "gpu_mem_total_mib": row.get("gpu_mem_total_mib"),
                "gpu_util_pct": row.get("gpu_util_pct"),
                "losses_it": losses.get("it") if isinstance(losses, dict) else None,
                "logged_it_per_s": throughput.get("logged_it_per_s"),
                "max_mem_gb_logged": throughput.get("max_mem_gb_logged"),
            }
        )
    deduped, dropped = dedupe_last(kept, lambda item: item["log_it"])
    env_steps = []
    wm_only = None
    for row in rows:
        block = row.get("effective_updates_and_interactions") or {}
        if block.get("env_steps_per_iter") is not None:
            env_steps.append(block["env_steps_per_iter"])
        iterations = row.get("iterations") or {}
        if iterations.get("wm_only_iters") is not None:
            wm_only = int(iterations["wm_only_iters"])
    unique_steps = sorted(set(env_steps))
    return deduped, {
        "rows": len(rows),
        "kept": len(kept),
        "deduped": len(deduped),
        "collapsed_or_unlabeled": dropped,
        "env_steps_per_iter": unique_steps[0] if len(unique_steps) == 1 else None,
        "env_steps_per_iter_values": unique_steps,
        "wm_only_iters": wm_only,
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row[key] for key in fieldnames})


def tb_rows(series: dict[str, dict[int, float]]) -> list[dict]:
    steps = sorted({step for values in series.values() for step in values})
    rows = []
    for step in steps:
        row = {"step": step}
        for name in TAGS:
            row[name] = series[name].get(step)
        rows.append(row)
    return rows


def style(ax, title: str, xlabel: str, ylabel: str, until: int) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, until)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_line(ax, steps, values, label: str, color: str, marker: str = "o", connect: bool = True) -> None:
    pairs = [(step, value) for step, value in zip(steps, values) if value is not None]
    if not pairs:
        ax.text(0.5, 0.5, "无记录", transform=ax.transAxes, ha="center", va="center")
        return
    xs, ys = zip(*pairs)
    ax.plot(xs, ys, color=color, marker=marker, ms=3.5 if not connect else 2.6, lw=1.2 if connect else 0, label=label)


def save_figure(fig, path: Path) -> None:
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_all(out: Path, tb: list[dict], reward: list[dict], gpu: list[dict], until: int, wm_only: int | None) -> None:
    def column(name: str) -> tuple[list[int], list]:
        return [row["step"] for row in tb], [row[name] for row in tb]

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.4), sharex=True, layout="constrained")
    specs = (
        ("wm_loss", "世界模型损失", "损失"),
        ("wm_err_8step", "8 步预测误差", "误差"),
        ("wm_contact_bce", "接触 BCE", "BCE"),
    )
    for ax, (key, title, ylabel), color in zip(axes, specs, ("#0f6b4c", "#1d4e89", "#b45309")):
        steps, values = column(key)
        plot_line(ax, steps, values, title, color)
        style(ax, title, "轮次", ylabel, until)
    fig.suptitle(f"世界模型，截止第 {until} 轮")
    save_figure(fig, out / "wm.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    plot_line(
        axes[0],
        [row["log_it"] for row in reward],
        [row["reward_mean_per_env_step"] for row in reward],
        "累计每环境步均值",
        "#0f6b4c",
        marker="o",
        connect=False,
    )
    style(axes[0], "真实仿真奖励", "轮次（log_it）", "每环境步奖励", until)
    steps, values = column("imagination_reward")
    plot_line(axes[1], steps, values, "想象奖励", "#b45309")
    style(axes[1], "想象奖励", "轮次", "想象奖励", until)
    if wm_only is not None:
        axes[1].axvline(wm_only, color="#8298ac", ls="--", lw=1)
    fig.suptitle(f"奖励分开绘制，截止第 {until} 轮")
    save_figure(fig, out / "reward.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    for ax, key, title, color in (
        (axes[0], "policy_loss", "Actor 损失（policy/loss）", "#0f6b4c"),
        (axes[1], "critic_value_loss", "Critic 损失（critic/value_loss）", "#b45309"),
    ):
        steps, values = column(key)
        plot_line(ax, steps, values, title, color)
        style(ax, title, "轮次", "损失", until)
        if wm_only is not None:
            ax.axvline(wm_only, color="#8298ac", ls="--", lw=1)
    fig.suptitle(f"Actor 与 Critic，截止第 {until} 轮")
    save_figure(fig, out / "actor_critic.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    steps, values = column("episode_length")
    plot_line(axes[0], steps, values, "回合长度", "#0f6b4c")
    style(axes[0], "回合长度", "轮次", "步", until)
    steps, values = column("terminated_fraction")
    plot_line(axes[1], steps, values, "提前终止比例", "#b45309")
    style(axes[1], "提前终止率", "轮次", "比例", until)
    fig.suptitle(f"回合，截止第 {until} 轮")
    save_figure(fig, out / "episode.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    steps, values = column("max_mem_gb")
    plot_line(axes[0], steps, values, "日志峰值（Torch）", "#0f6b4c")
    monitor_x = [row["log_it"] for row in gpu if row["gpu_mem_used_mib"] is not None]
    monitor_y = [row["gpu_mem_used_mib"] / 1024 for row in gpu if row["gpu_mem_used_mib"] is not None]
    axes[0].scatter(monitor_x, monitor_y, s=22, color="#b45309", zorder=3, label="监控占用（整卡）")
    style(axes[0], "GPU 显存", "轮次", "GiB", until)
    axes[0].legend(frameon=False)
    steps, values = column("it_per_s")
    plot_line(axes[1], steps, values, "日志速度", "#1d4e89")
    style(axes[1], "训练速度", "轮次", "轮/秒", until)
    fig.suptitle(f"显存与速度，截止第 {until} 轮")
    save_figure(fig, out / "gpu_speed.png")


def image_ok(path: Path) -> dict:
    image = plt.imread(path)
    return {"file": path.name, "shape": list(image.shape), "std": float(image.std()), "ok": float(image.std()) > 0.02}


def build(experiment: Path, monitor: Path, reward: Path | None, until: int, out: Path) -> dict:
    setup_font()
    series, event_info = load_scalars(find_event_dirs(experiment), until)
    monitor_rows, bad_lines = read_jsonl(monitor)
    reward_rows, reward_info = load_real_reward(monitor_rows, reward, until)
    gpu_rows, gpu_info = load_monitor_gpu(monitor_rows, until)
    table = tb_rows(series)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "tb_scalars.csv", table, list(TB_COLUMNS))
    write_csv(
        out / "real_reward.csv",
        reward_rows,
        [
            "log_it",
            "source",
            "reward_mean_per_env_step",
            "window_reward_mean_per_env_step",
            "env_steps_count",
            "done_fraction",
            "rewards_all_finite",
            "conflict",
        ],
    )
    write_csv(
        out / "monitor_snapshots.csv",
        gpu_rows,
        ["log_it", "ts_iso", "gpu_mem_used_mib", "gpu_mem_total_mib", "gpu_util_pct", "losses_it", "logged_it_per_s", "max_mem_gb_logged"],
    )
    plot_all(out, table, reward_rows, gpu_rows, until, gpu_info["wm_only_iters"])
    images = [image_ok(out / name) for name in ("wm.png", "reward.png", "actor_critic.png", "episode.png", "gpu_speed.png")]
    present = {name: sorted(values) for name, values in series.items()}
    manifest = {
        "until": until,
        "experiment": str(experiment),
        "events": event_info,
        "monitor": str(monitor),
        "monitor_bad_lines": bad_lines,
        "reward_info": reward_info,
        "gpu_info": gpu_info,
        "tb_rows": len(table),
        "tb_steps": {
            "first": present["wm_loss"][0],
            "last": present["wm_loss"][-1],
            "count": len(present["wm_loss"]),
        },
        "counts": {name: len(values) for name, values in present.items()},
        "endpoints": {
            name: None
            if until not in series[name]
            else series[name][until]
            for name in TAGS
        },
        "policy_absent_before_first": None if not present["policy_loss"] else present["policy_loss"][0],
        "images": images,
        "sampling": "TensorBoard points keep their logged steps. No step was interpolated. Monitor rows are keyed by log_it or last_it and the last copy is kept.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def check_manifest(manifest: dict, until: int) -> None:
    counts = manifest["counts"]
    if counts["wm_loss"] < 1 or manifest["tb_steps"]["last"] > until:
        raise SystemExit("world-model series is empty or passes the cutoff")
    if counts["policy_loss"] and manifest["policy_absent_before_first"] <= (manifest["gpu_info"]["wm_only_iters"] or 0):
        raise SystemExit("policy loss appears inside the world-model-only prefix")
    if any(not image["ok"] for image in manifest["images"]):
        raise SystemExit(f"blank figure: {manifest['images']}")
    if manifest["reward_info"]["conflicts"]:
        raise SystemExit(f"reward sources disagree: {manifest['reward_info']['conflicts']}")


def self_check_dedupe() -> None:
    rows = [{"log_it": 10, "value": 1}, {"log_it": 10, "value": 2}, {"log_it": None, "value": 3}, {"log_it": 20, "value": 4}]
    kept, dropped = dedupe_last(rows, lambda row: row["log_it"])
    if dropped != 2 or [row["value"] for row in kept] != [2, 4]:
        raise SystemExit("dedupe failed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw Phase 1 curves up to a logged iteration.")
    parser.add_argument("--experiment", type=Path, default=Path("experiments/phase1/H0_S1_HeightMap_Seed42"))
    parser.add_argument("--monitor", type=Path, default=Path("artifacts/phase1/train/monitor.jsonl"))
    parser.add_argument("--reward", type=Path, default=None)
    parser.add_argument("--until", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.until < 1:
        raise SystemExit("--until must be positive")
    reward = args.reward
    if reward is None:
        candidate = Path(f"artifacts/phase1/train/reward_{args.until}.json")
        reward = candidate if candidate.is_file() else None
    out = args.out or Path(f"artifacts/phase1/curves/{args.until}")
    self_check_dedupe()
    manifest = build(args.experiment, args.monitor, reward, args.until, out)
    check_manifest(manifest, args.until)
    summary = {
        "out": str(out),
        "wm_points": manifest["counts"]["wm_loss"],
        "policy_points": manifest["counts"]["policy_loss"],
        "policy_first": manifest["policy_absent_before_first"],
        "reward_points": manifest["reward_info"]["deduped"],
        "wm_loss_at_until": manifest["endpoints"]["wm_loss"],
        "imagination_at_until": manifest["endpoints"]["imagination_reward"],
        "real_reward_last": None,
        "images_ok": all(image["ok"] for image in manifest["images"]),
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
