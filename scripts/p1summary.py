"""Reconcile robust scores with every captured episode. CPU only."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[1] / "artifacts/phase1"
queue = base / "eval_queue"
out = base / "summary"
out.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    with (out / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


summary = []
folders = sorted((queue / "results").glob("0*_*"))
assert len(folders) == 8
for i, folder in enumerate(folders):
    step = read(folder / "step.json")
    assert step["exitcode"] == 0
    if i:
        assert read(folder / "validation.json")["ok"]
    else:
        assert folder.name == "01_fixed_1000"
        assert read(queue / "supplemental/01_fixed_1000/supplemental_validation.json")["ok"]
    path = next(folder.glob("*seed42.json"))
    data = read(path)
    cap = read(Path(str(path)+".capture") / "episodes.json")
    assert cap["complete"] and not cap["errors"]
    rows = cap["episodes"]
    indexed = {(e["clip"], e["episode"]): e for e in rows}
    assert len(indexed) == len(rows) == (6904 if i == 7 else 440)
    clips = data["clips"]
    names = {c["clip"] for c in clips}
    assert len(names) == len(clips) == len(rows)//8
    if not i:
        fixed = names
    assert fixed == names if i < 7 else fixed <= names
    for c in clips:
        group = [indexed[c["clip"], j] for j in range(8)]
        assert c["unfinished"] == 0 and c["episodes"] == 8
        for key in ("survive", "success", "strict_success"):
            assert mean(e[key] for e in group) == c[key]
    family = data["families"]["stepping"]
    summary.append(dict(group=folder.name, episodes=len(rows),
                        successes=sum(e["success"] for e in rows),
                        **data["overall"], early=mean(e["outcome"]=="early_terminated" for e in rows),
                        mean_steps=mean(e["steps"] for e in rows),
                        final_xy_m=median(e["final_xy"] for e in rows),
                        max_xy_m=median(e["max_xy"] for e in rows),
                        onset_m=family["onset_err_median_p90"][0]))
    print(folder.name, summary[-1]["successes"], round(summary[-1]["mean_steps"],2))
save("scores.csv", summary)
cats = sorted(read(Path(str(path)+".by_category.json"))["categories"], key=lambda a:a["success"])
assert len(cats)==28 and sum(c["clips"] for c in cats)==863
save("categories.csv", cats)
reasons = Counter(r for e in rows for r in e["reasons"])
print(reasons, Counter(round(c["success"]*8) for c in clips))
print(summary[-1])
fig, axes = plt.subplots(1,2, figsize=(11,3.6), layout="constrained")
for ax,key,mul,title in zip(axes,["success","mean_steps"],[100,1],["Robust success (%)","Mean episode length (steps)"]):
    vals = [s[key]*mul for s in summary[:-1]]
    ticks = [1,5,10,15,20,25,30]
    ax.plot(ticks,vals,"o-",color="#00766C")
    ax.set(xticks=ticks, ylim=(0,max(vals)*1.22), xlabel="Training iterations (thousands)",title=title)
    for x,y in zip(ticks,vals):
        ax.annotate(f"{y:.1f}",(x,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9)
    ax.grid(axis="y",alpha=.2)
fig.savefig(out/"fixed.png",dpi=160)
fig,ax=plt.subplots(figsize=(9,9),layout="constrained")
bars=ax.barh([c["category_directory"][8:]+f"  (n={c['clips']})" for c in cats],
             [c["success"]*100 for c in cats],color="#00766C")
ax.bar_label(bars,fmt="%.1f",padding=4,fontsize=9)
ax.axvline(summary[-1]["success"]*100,ls="--",color="#BB541C")
ax.set(xlim=(0,max(c["success"]*100 for c in cats)*1.2),xlabel="Robust success (%)  |  n = clips, 8 trials each",title="30k   /   863 seen clips    •    dashed line = overall")
fig.savefig(out/"categories.png",dpi=150)
