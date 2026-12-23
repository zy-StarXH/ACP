"""Audit the endpoint, error and return estimates using the CSV exports."""
import csv
from pathlib import Path
from statistics import mean
from math import isfinite

out = Path(__file__).resolve().parent
wm = out.parent / "B/wm"
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
episodes = {r["env_id"]:r for r in read(wm.parent/"paired_episodes.csv")}
rows = read(wm/"paired_openloop_predictions.csv")
ret = {(r["env_id"],r["horizon"]): r for r in read(wm/"terminal_rollout_returns.csv")}
assert len(rows)==2344 and len(ret)==192 and len(episodes)==48
seen = set()
for r in rows:
    e=episodes[r['env_id']]
    key=tuple(r[k] for k in ('scope','env_id','rollout_start_state','horizon'))
    assert key not in seen
    seen.add(key)
    assert r["episode_success"]==e["base_success"] and r['motion_id']==e['motion_id']
    start,end,k=map(int,[r['rollout_start_state'],r['target_state_index'],r['horizon']])
    assert 0<=start<end<=int(e['base_steps']) and end-start==k
    if r['scope']=='terminal':
        assert end==int(e['base_steps'])
        u=ret[r['env_id'],str(k)]
        assert abs(float(u['imag_final_soft_risk'])-float(r['soft_risk_pred']))<1e-5
    else:
        assert start+32<=int(e['base_steps'])
with (out/'wm_audit.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['scope','k','motion','n','pelvis_m','worst_foot_m','contact_acc','risk_pred','risk_real','risk_below_half','return_pred_minus_recomputed'])
    for scope in ('common_start','terminal'):
        for k in (1,8,16,32):
            subset=[r for r in rows if r['scope']==scope and int(r['horizon'])==k]
            assert len(subset)==(48 if scope=='terminal' else 538)
            for mid in (['all','success','failure','67','208','418','636','829','831'] if scope=='terminal' else ['all']):
                rr=[r for r in subset if mid in ('all',r['motion_id'],'success' if r['episode_success']=='True' else 'failure')]
                vals=[mean(float(r[c]) for r in rr) for c in ('pelvis_3d_m','feet_max_3d_m','contact_acc9','soft_risk_pred','soft_risk_real')]
                assert all(map(isfinite,vals))
                low=sum(float(r['soft_risk_pred'])<.5 for r in rr)
                delta=''
                if scope=='terminal':
                    returns=[ret[r['env_id'],str(k)] for r in rr]
                    delta=round(mean(float(t['imag_discounted_return'])-float(t['real_env_discounted_return']) for t in returns),5)
                w.writerow([scope,k,mid,len(rr),*map(lambda x:round(x,6),vals),low,delta])
