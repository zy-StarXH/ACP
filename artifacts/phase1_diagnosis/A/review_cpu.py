"""Cross-check D's measurements and the upper bound of the missing get-up test."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
h0 = root.parent / "phase1"
evidence = json.loads((root / "D/evidence/com_recompute_check.json").read_text())
comparison = evidence["com_only_new_vs_old"]
assert all(v == 0 for d in comparison["dynamics_max_abs"].values() for v in d.values())
assert comparison["derived_max_abs"]["body_subtreemass"] < 2e-6
clips = json.loads((h0 / "eval/pairings_863.json").read_text())["clips"]
assert len({c["group"] for c in clips}) == 107
assert {c["eval_family"] for c in clips} == {"stepping"}
for group in ("07_fixed_30000", "08_full_30000"):
    path = next((h0 / "eval_queue/results" / group).glob("*.capture/episodes.json"))
    rows = json.loads(path.read_text())["episodes"]
    candidate = [r for r in rows if "ground_recovery" in clips[r["motion_index"]]["motion_file"]]
    assert all(r["clip"] == clips[r["motion_index"]]["motion_name"] for r in rows)
    n = sum(r["success"] for r in candidate)
    print(group, len(candidate), n, len(rows), "upper bound (pp)", 100 * n / len(rows))
