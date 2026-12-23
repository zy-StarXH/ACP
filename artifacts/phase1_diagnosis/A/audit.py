"""Read H0 evidence on CPU, never instantiate an environment."""
import csv, json, hashlib, re, mmap
from pathlib import Path
import torch
out=Path(__file__).resolve().parent
base=Path('artifacts/phase1')
m=json.loads((base/'eval/pairings_863.json').read_text())['clips']
ids=[831,208,67,829,636,418]
r=base/'eval_queue/results'
exp=Path('experiments/phase1/H0_S1_HeightMap_Seed42')
ck=next(exp.rglob('acp_state_30000.pt'))
audit=json.loads((base/'train/audit_30000.json').read_text())
for name,item in audit['files'].items():
    assert hashlib.sha256((ck.parent/name).read_bytes()).hexdigest()==item['sha256']
d=torch.load(ck,map_location='cpu',weights_only=False)
assert d['motion_names']==[x['motion_name'] for x in m]
for idx in [7,8]:
    rows=json.loads(next(r.glob(f'0{idx}*/*.capture/episodes.json')).read_text())['episodes']
    print(idx,len(rows),sum(x['success'] for x in rows))
selected=[]
for i in ids:
    for x in sorted((x for x in rows if x['motion_index']==i),key=lambda a:a['episode']):
        assert x['clip']==m[i]['motion_name']
        selected.append(dict(terrain_id=m[i]['terrain_id'],motion_file=m[i]['motion_file'],**x))
assert len(selected)==48
with (out/'original.csv').open('w') as f:
    w=csv.DictWriter(f,selected[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(selected)
with (out/'bins.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['iteration','motion','local_bin','limited_count','effort','G','weight'])
    for it in (1000,5000,15000,30000):
        t=torch.load(ck.with_name(f'acp_state_{it}.pt'),map_location='cpu',weights_only=False)
        print(it,'min/median/zero/count<256',*[float(z) for z in (t['return_count'].min(),t['return_count'].median(),(t['return_count']==0).sum(),(t['return_count']<256).sum())])
        for i in ids:
            j=t['bin_clip']==i
            if it==30000:print(i,t['return_count'][j].tolist())
            for row in zip(*(t[k][j].tolist() for k in ('bin_local','return_count','return_effort','bin_G','bin_w_avg'))):
                w.writerow([it,i,*row])
for p in [exp/'train.log',*sorted(r.glob('*/eval.log'))]:
    with p.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as s:
        print(p.parent.name,[(k,len(re.findall(k,s))) for k in (b'nefc overflow',b'solver iterations limit',b'linesearch iterations limit')])
        for j,hit in enumerate(re.finditer(b'nefc overflow',s)):
            if j>=10:break
            chunk=s[max(0,hit.start()-2000000):hit.start()]
            print(hit.start(),re.findall(rb'^(?:it |batch ).{0,42}',chunk,re.M)[-1:])
