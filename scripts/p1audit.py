"""Coordinator's offline audit for H0 paired checkpoints and event records."""
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

torch.set_num_threads(1)
root = Path(__file__).resolve().parents[1]
out = root / "artifacts/phase1/train"
launch = json.loads((out / "launch_meta.json").read_text())
it = int(sys.argv[1])
folder, = Path(launch["formal_dir"]).glob(f"logs/*/*/*/model_{it}.pt")
folder = folder.parent
files = [folder / f"{key}_{it}.pt" for key in ("model", "acp_state")]
model, state = [torch.load(p, map_location="cpu", weights_only=False) for p in files]
assert model["iter"] == state["iteration"] == it
assert not model["has_planner"] and len(state["motion_names"]) == 863


def tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple, dict)):
        for v in (obj.values() if isinstance(obj, dict) else obj):
            yield from tensors(v)


checked = {}
for key in ("model_state_dict", "policy_normalizer_state_dict", "optimizer_state_dict",
            "wm", "critic", "opt_v", "opt_wm", "xi_mean", "xi_scale", "bin_G", "bin_w_avg"):
    values = list(tensors((model if key in model else state)[key]))
    assert values and all(torch.isfinite(x).all() for x in values), key
    checked[key] = len(values)
steps = {}
for key in ("optimizer_state_dict", "opt_v", "opt_wm"):
    opt = (model if key in model else state)[key]
    steps[key] = sorted({int(s["step"]) for s in opt["adam"]["state"].values()})
assert steps == dict(optimizer_state_dict=[it-500], opt_v=[20*(it-500)], opt_wm=[10*it]), steps
ea = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
metrics = {}
for key in ("wm/loss", "wm/err_8step", "wm/contact_bce", "policy/grad_norm", "policy/loss",
            "critic/value_loss", "imagination/reward", "sim/episode_length",
            "sim/terminated_fraction", "perf/skipped_iterations"):
    series = [x for x in ea.Scalars(key) if x.step <= it]
    assert series[-1].step == it and all(math.isfinite(x.value) for x in series), key
    metrics[key] = series[-1].value
times = {x.step:x.wall_time for x in ea.Scalars("wm/loss")}
start = max(it-1000, 600)
sec = (times[it]-times[start])/(it-start)
end = times[it]+(30000-it)*sec
data = dict(iteration=it, sim_steps=state["sim_steps"], adam_steps=steps, finite_tensors=checked,
            metrics=metrics, timing_start=start, seconds_per_iteration=sec, steps_s=10240/sec,
            elapsed_s=times[it]-launch["start_epoch"], remaining_h=(end-times[it])/3600,
            estimated_end=datetime.fromtimestamp(end).astimezone().isoformat(),
            files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                   for p in files})
print(json.dumps(data, indent=2))
dest = out / f"audit_{it}.json"
if not dest.exists():
    dest.write_text(json.dumps(data, indent=2)+"\n")
else:
    assert json.loads(dest.read_text()) == data
