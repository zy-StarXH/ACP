"""D 对 B hook 的最小 CPU 复测（子进程隔离，因为 fatal 会 os._exit）。用法: impl_check.py cfg|streak|init_p|frames"""
import sys, glob, yaml, types, torch
import a831_lock as H
import instinct_mj.rl.acp.runner as R
P = glob.glob(str(H.ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/*supermimic"))[0]
if sys.argv[1] == "cfg":
    st = torch.load(P + "/acp_state_1000.pt", map_location="cpu", weights_only=False)
    cfg = st["cfg"]
    ref = yaml.safe_load(open(P + "/params/agent.yaml"))
    print("saved policy keys:", sorted(cfg["policy"]))
    print("yaml policy class_name:", ref["policy"].get("class_name"))
    for d in H._diff_records(H._canonical_yaml_load(cfg), ref, ignore_missing_none_in_runtime=True):
        print("DIFF", d)
    # 真实核验函数：只把 max_iterations 改为授权值
    cfg["max_iterations"] = 3000
    # unwrapped.cfg 故意为空：越过 agent 段后应停在 env_config_* 或 unexpected_config_env_*，不再是 agent 段
    ActorCritic = type("ActorCritic", (), {})
    H._verify_runtime_config(types.SimpleNamespace(cfg=cfg, N=2048, ac=ActorCritic(), unwrapped=types.SimpleNamespace(cfg=None)))
elif sys.argv[1] == "streak":
    wm = torch.nn.Linear(2, 2)
    class S: pass
    s = S(); s.it = 7; s.device = "cpu"; s.wm = wm; s.cfg = {"wm_batch": 4, "wm_window": 8, "wm_balance_frac": 0.0}
    s.buffer = types.SimpleNamespace(sample_complete_windows=lambda *a, **k: None)
    s._report_no_complete_window = lambda *a, **k: None
    for i in range(200):
        assert R.ACPRunner.wm_update(s) is None
    print("200 consecutive skips, no stop; streak =", H.STATE["skipped_streak"], "limit", H.MAX_SKIPPED_STREAK)
elif sys.argv[1] == "init_p":
    # 初始四区间混合概率之和是否恰为 1.0（setup 后用 == 1.0 判断）
    v = torch.full((4,), 73.25)
    for mr in (1.0, 73.25, 99.3, 200.0):
        f = torch.softmax(-25.0 * torch.full((4,), mr) / mr, 0)
        p = 0.5 / 4 + (1.0 - 0.5 - 0.1) * f + 0.1 * torch.full((4,), 0.25)
        w = torch.zeros(863).index_add_(0, torch.full((4,), 831), p)
        print(mr, p.tolist(), "w831 == 1.0:", bool(w[831] == 1.0), "onehot:", H._weights_onehot(w))
elif sys.argv[1] == "frames":
    # 参考时间逐物理步 float32 累加；所有起点跑到片段结束，round(x)-步数 是否恒等于起点
    st = (torch.arange(216).float() + 0.01) / 50.0
    ts = torch.zeros(216); bad = 0; mx = 0.0
    for n in range(217):
        x = (st + ts) * 50.0; live = torch.arange(216) + n <= 216
        bad += int(((torch.round(x).long() - n) != torch.arange(216))[live].sum())
        mx = max(mx, float((x - torch.round(x)).abs()[live].max()))
        for _ in range(4): ts += 0.005
    print("mismatch", bad, "max |x-round(x)|", mx, "floor start ok", bool((torch.floor(st * 50.0) == torch.arange(216)).all()))
