"""D：采集/窗口/世界模型/想象/策略包装的随机序列对照。用法 wrap_parity.py OUT；是否加载 hook 由 PYTHONPATH 决定。
真实部分：ACPReplayBuffer、sample_complete_windows、sample_valid_starts、B 的全部 runner 包装。
替身：物理采集和两个优化更新（均消耗全局随机数），通过替换包装闭包里的 orig_* 接入。"""
import sys, json, random, hashlib, types
import numpy as np, torch
import instinct_mj.rl.acp.runner as R
from instinct_mj.rl.acp.buffer import ACPReplayBuffer
H = sys.modules.get("a831_lock")
N, T, C, L = 2048, 100, 831, 217
sha = lambda *ts: hashlib.sha256(b"".join(t.detach().contiguous().numpy().tobytes() for t in ts)).hexdigest()[:16]
trace = []
def mark(tag, *ts):
    trace.append([tag, sha(*ts), sha(torch.get_rng_state()), hashlib.sha256(repr((np.random.get_state()[1].tobytes(), np.random.get_state()[2], random.getstate())).encode()).hexdigest()[:16]])

def collect(self, n, stats):
    for _ in range(n):
        tr = {k: (torch.randn(v.shape[1:]) if v.dtype.is_floating_point else torch.zeros(v.shape[1:], dtype=v.dtype)) for k, v in self.buffer.data.items()}
        f = self.start + self.ep
        done = (f + 1 >= L - 1) | (torch.rand(N) < 0.03)
        tr["f"], tr["f1"] = f + C * L, f + 1 + C * L
        tr["ep_step"], tr["done"] = self.ep.int(), done
        self.buffer.add(tr)
        self.start = torch.where(done, torch.randint(0, L - 1, (N,)), self.start)
        self.ep = torch.where(done, 0, self.ep + 1)
    self.sim_steps += n * N
    random.random(); np.random.rand()
    return None
def step(mod, x):
    loss = (mod(x + 0.1 * torch.randn_like(x)) ** 2).mean()
    mod.zero_grad(); loss.backward()
    with torch.no_grad():
        for p in mod.parameters(): p -= 0.01 * p.grad
    return loss.detach()
def wm_update(self):
    w = self.buffer.sample_complete_windows(2048, 8)
    if w is None: return None
    mark("window", w["env"], w["age0"], w["s"])
    l = step(self.wm, w["s"]); return {"wm": l, "wm8": l, "bce": l}
def policy_update(self):
    s, h = self.sample_valid_starts(2048)
    mark("starts", s["f"], s["s"])
    l = step(self.ac, s["s"]); v = step(self.critic, s["s"])
    return l, v, l, l, l, {"t": l}

if H is None:
    class S(R.ACPRunner):
        def __init__(self): pass
    S.collect, S.wm_update, S.policy_update = collect, wm_update, policy_update
else:
    def swap(fn, name, new):
        fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents = new
    A = R.ACPRunner
    swap(A.collect, "orig_collect", collect); swap(A.wm_update, "orig_wm", wm_update); swap(A.policy_update, "orig_pi", policy_update)
    class S(A):
        def __init__(self): pass

torch.manual_seed(42); np.random.seed(42); random.seed(42)
s = S(); s.device = "cpu"; s.N = N; s.it = 0; s.sim_steps = 0
s.cfg = {"start_sampling": "uniform", "start_balance_frac": 0.0, "wm_only_iters": 500, "pi_batch": 2048, "wm_batch": 2048, "wm_window": 8}
s.buffer = ACPReplayBuffer(T, N, "cpu")
clip_id = torch.arange(863).repeat_interleave(L)
s.motion = types.SimpleNamespace(clip_id=clip_id, clip_start=torch.arange(863) * L, clip_end=torch.arange(863) * L + L - 1, clip_len=torch.full((863,), L))
s.buffer.clip_table = clip_id
dim = s.buffer.data["s"].shape[-1]
s.wm, s.ac, s.critic = (torch.nn.Linear(dim, 4) for _ in range(3))
s.start, s.ep = torch.randint(0, L - 1, (N,)), torch.zeros(N, dtype=torch.long)
if H is not None:
    H.STATE.update(setup_done=True, setup_end_epoch=H.time.time(), clip_start=s.motion.clip_start)
    H._init_stats("cpu"); H.STATE["pre_sampling_snapshot"] = H._snapshot_stats()  # 同 setup_training 末尾
mark("init", s.start)
s.collect(64, {}); mark("warmup", s.buffer.data["s"], s.buffer.data["f"])
for it in (0, 1, 9, 99, 500, 501, 999):   # 覆盖写统计文件的轮次和首次策略更新
    s.it = it
    s.collect(10, {}); mark(f"collect{it}", s.buffer.data["s"], s.buffer.data["f"])
    for _ in range(3): s.wm_update()
    if it >= 500: s.policy_update()
    mark(f"end{it}", *s.wm.parameters(), *s.ac.parameters(), *s.critic.parameters())
mark("final", torch.rand(8))
out = {"hook": H is not None, "counters": getattr(H, "COUNTERS_ENABLED", None), "trace": trace}
if H is not None:
    out["counts"] = H.STATE["counts"]; a = H._snapshot_stats()["arrays"]
    out["sums"] = {k: sum(a[k]) for k in ("transitions_by_frame", "windows_by_frame", "imag_starts_by_frame")}
json.dump(out, open(sys.argv[1], "w"), indent=1)
