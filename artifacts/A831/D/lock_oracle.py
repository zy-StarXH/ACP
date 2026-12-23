"""D 独立审查：831 分区锁定的 CPU 基准（不导入仿真，不改上游）。

直接加载上游 reset_bins.py，以"只有 831 一个片段的 ReturnBins"为基准，对照 863 表上的几种锁定做法。
B 的实现可复用 make_buffer / drive / compare：同一输入序列下，831 四个区间的概率须与基准一致，其余必须恰为 0。
用法：CUDA_VISIBLE_DEVICES="" python artifacts/A831/D/lock_oracle.py
"""

import importlib.util
import json
import math
import types
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
CLIP, N, G_MAX = 831, 2048, 38.0  # G_MAX = 正奖励权重和 19 * dt 0.02 / (1 - 0.99)
KW = dict(gamma=0.99, horizon=20, memory=256, steepness=25.0, explore=0.5, keep=0.1)  # H0 params/agent.yaml

spec = importlib.util.spec_from_file_location("upstream_reset_bins", ROOT / "InstinctMJ/src/instinct_mj/tasks/acp/mdp/reset_bins.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def runtime_lengths():
    """与加载器相同的 50 Hz 重采样长度。"""
    out = []
    for m in yaml.safe_load(open(DATA / "metadata.yaml"))["motion_files"]:
        with np.load(DATA / m["motion_file"], allow_pickle=True) as z:
            t, fr = z["joint_pos"].shape[0], float(np.asarray(z["framerate"]).item())
        n = math.ceil((t - 1) / fr * 50.0)
        out.append(int((torch.arange(n, dtype=torch.float32) / 50.0 * fr <= t - 1).sum()))
    return torch.tensor(out)


class make_buffer:
    def __init__(self, lengths, clip):
        k = len(lengths)
        self._all_motion_sequences = types.SimpleNamespace(framerate=torch.full((k,), 50.0), buffer_length=lengths)
        self._motion_weights = torch.zeros(k)
        self._motion_weights[clip] = 1.0
        self.assigned_env_motion_selection = torch.full((N,), clip)
        self.motion_buffer_start_time_s = torch.zeros(N)

    def env_ids_to_assigned_ids(self, ids):
        return ids


class Locked(rb.ReturnBins):
    """参考锁定：所有跨区间的归一化和均值都只在 831 的区间内进行。"""

    active_clip = CLIP

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.active = self.bin_clip == self.active_clip
        self.recompute()

    def recompute(self):
        """由 value / effort 计算 bin_p，不累加 effort（初始化和续训共用）。"""
        a = self.active
        focus = torch.softmax(-self.steepness * self.value[a] / self.max_return, 0)
        e = self.effort[a]
        keep = (e / e.sum()).float() if bool(e.sum() > 0) else torch.full_like(focus, 1 / len(focus))
        p = torch.zeros_like(self.value)
        p[a] = self.explore / len(focus) + (1 - self.explore - self.keep) * focus + self.keep * keep
        self.bin_p = p

    def _distribution(self):
        a = self.active
        self.effort[a] += torch.softmax(-self.steepness * self.value[a] / self.max_return, 0).double().square()
        self.recompute()

    def _returns(self, gamma):
        full, self.value = self.value, _ActiveMean(self.value, self.active)
        try:
            return super()._returns(gamma)
        finally:
            self.value = full


class _ActiveMean:
    """只替换片段结束时使用的 value.mean()，索引行为不变。"""

    def __init__(self, v, a):
        self.v, self.a = v, a

    def mean(self):
        return self.v[self.a].mean()

    def __getitem__(self, i):
        return self.v[i]


def drive(bins, clip, updates, seed=0):
    """给定同一输入序列：起点、逐步奖励、三类结束。返回每次更新后的 bin_p。"""
    g = torch.Generator().manual_seed(seed)
    last = int(bins.clip_frames[clip]) - 1
    f = torch.randint(0, last, (N,), generator=g)
    ids, hist = torch.full((N,), clip), []
    for _ in range(updates * bins.horizon):
        f1 = f + 1
        reward = 0.38 * (0.35 + 0.6 * torch.rand(N, generator=g)) * torch.where((f > 35) & (f < 60), 0.5, 1.0)
        end = f1 >= last
        fell = (torch.rand(N, generator=g) < torch.where((f > 40) & (f < 60), 0.12, 0.015)) & ~end
        cap = (torch.rand(N, generator=g) < 0.002) & ~end & ~fell
        bins.record(ids, f, f1, reward, fell, end, cap)
        if bins._step == 0:
            hist.append(bins.bin_p.clone())
        f = torch.where(fell | end | cap, torch.randint(0, last, (N,), generator=g), f1)
    return torch.stack(hist)


def compare(cand_hist, active, oracle_hist):
    return {
        "max_abs_diff_active": float((cand_hist[:, active] - oracle_hist).abs().max()),
        "max_outside_mass": float(cand_hist[:, ~active].sum(1).max()),
        "last": [round(x, 5) for x in cand_hist[-1, active].tolist()],
    }


def main():
    lengths = runtime_lengths()
    out = {"torch": torch.__version__, "num_clips": len(lengths), "clip_frames_runtime": int(lengths[CLIP])}
    new = lambda cls, ls, c: cls(make_buffer(ls, c), N, "cpu", G_MAX, **KW)  # noqa: E731

    base = new(rb.ReturnBins, lengths, CLIP)
    act = base.bin_clip == CLIP
    idx = act.nonzero().squeeze(-1)
    out["num_bins"], out["bins_831"] = len(act), {"index": idx.tolist(), "first": base.bin_first[idx].tolist(), "size": base.bin_size[idx].tolist()}

    # 上游未改：仅把 _motion_weights 设成 831 one-hot，一次重置就被写回全表
    base.update_probabilities()
    out["upstream_after_one_reset"] = {"weight_831": float(base.motion_buffer._motion_weights[CLIP]), "nonzero_clips": int((base.motion_buffer._motion_weights > 0).sum())}

    single = lengths[CLIP : CLIP + 1]
    oracle = drive(new(rb.ReturnBins, single, 0), 0, 60)
    out["oracle_last"] = [round(x, 5) for x in oracle[-1].tolist()]
    locked = new(Locked, lengths, CLIP)
    out["initial_p_locked"] = locked.bin_p[act].tolist()
    out["locked"] = compare(drive(locked, CLIP, 60), act, oracle)
    locked.update_probabilities()
    w = locked.motion_buffer._motion_weights
    out["locked"]["writeback"] = {"weight_831": float(w[CLIP]), "others_sum": float(w.sum() - w[CLIP])}

    # 错法一：全局混合后再遮罩归一化
    naive = drive(new(rb.ReturnBins, lengths, CLIP), CLIP, 60)
    m = naive * act
    out["mask_after_mix"] = compare(m / m.sum(1, keepdim=True), act, oracle)

    # 错法二：三个分量分别归一化，但片段结束仍用全表 value.mean()
    class GlobalMean(Locked):
        _returns = rb.ReturnBins._returns

    gm = new(GlobalMean, lengths, CLIP)
    out["global_mean_bootstrap"] = compare(drive(gm, CLIP, 60), act, oracle)
    out["global_mean_bootstrap"].update(mean_all=float(gm.value.mean()), mean_831=float(gm.value[act].mean()))

    # 续训：_load_sidecar 1720-1725 行内联全表 softmax 直接覆盖 bin_p 并写回
    def upstream_resume(b):
        focus = torch.softmax(-b.steepness * b.value / b.max_return, 0)
        keep = (b.effort / b.effort.sum()).float()
        b.bin_p = b.explore / len(focus) + (1 - b.explore - b.keep) * focus + b.keep * keep
        b.update_probabilities()

    before = locked.bin_p.clone()
    upstream_resume(locked)
    out["resume_without_fix"] = {"weight_831": float(w[CLIP])}
    locked.recompute()
    locked.update_probabilities()
    out["resume_with_recompute"] = {"weight_831": float(w[CLIP]), "p_diff": float((locked.bin_p - before).abs().max())}

    # 起点抽样：各帧段占比（初始均匀区间），与规格的四段对应
    s = new(Locked, lengths, CLIP)
    torch.manual_seed(0)
    frames = []
    for _ in range(100):
        s.set_start_phase(torch.arange(N))
        frames.append(torch.floor(s.motion_buffer.motion_buffer_start_time_s * 50).long())
    fr = torch.cat(frames)
    seg = {"0-19": (fr < 20), "20-39": (fr >= 20) & (fr < 40), "40-49": (fr >= 40) & (fr < 50), "50+": fr >= 50, "frame0": fr == 0}
    out["initial_start_share"] = {k: round(float(v.float().mean()), 5) for k, v in seg.items()}
    out["start_frame_range"] = [int(fr.min()), int(fr.max())]

    ok = (
        out["locked"]["max_abs_diff_active"] < 1e-6
        and out["locked"]["max_outside_mass"] == 0.0
        and abs(out["locked"]["writeback"]["weight_831"] - 1) < 1e-6
        and out["locked"]["writeback"]["others_sum"] == 0.0
        and out["resume_with_recompute"]["p_diff"] < 1e-6
    )
    out["reference_lock_ok"] = ok
    Path(__file__).with_name("lock_oracle_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
