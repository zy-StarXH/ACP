"""Pool time points, never average undefined episode precision or recall."""
import csv
import json
from pathlib import Path

out = Path(__file__).resolve().parent
data = json.loads((out.parent/"C/paired/contact_metrics.json").read_text())["per_episode"]
with (out/"contact_pool.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["arm","body","tp","fp","fn","tn","precision","recall","f1"])
    for arm in ("base","noise0"):
        for body in dict.fromkeys(r["body"] for r in data):
            rows=[r for r in data if r["arm"]==arm and r["body"]==body]
            assert len(rows)==48
            tp,fp,fn,tn=[sum(r[k] for r in rows) for k in ("tp","fp","fn","tn")]
            prf=["NA"]*3
            if tp+fn:
                prf=[round(tp/(tp+fp),4) if tp+fp else "NA",round(tp/(tp+fn),4),round(2*tp/(2*tp+fp+fn),4)]
            w.writerow([arm,body,tp,fp,fn,tn,*prf])
