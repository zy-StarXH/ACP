"""Read-only H0 evidence check before the single A831 run."""
from pathlib import Path
import json, subprocess, hashlib, sys, shutil
import torch

root=Path.cwd()
assert Path(sys.prefix)==root/'.conda/acp'
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def git(repo,*args):
    return subprocess.check_output(['git','-C',repo,*args],text=True).strip()
out=dict(prefix=sys.prefix,free_gib=shutil.disk_usage(root).free/2**30,prior_seconds=76412+720+1197.938764)
out['cap_seconds']=min(9360,129600-out['prior_seconds'])
for name,h in [('InstinctMJ','bfe11a7'),('mjlab','ffdc192')]:
    out[name]=git(name,'rev-parse','HEAD')
    assert out[name].startswith(h) and not git(name,'status','--porcelain')
h0=Path('experiments/phase1/H0_S1_HeightMap_Seed42')
p,=h0.rglob('model_3000.pt')
p=p.parent
m=json.load(open('artifacts/phase1/eval/pairings_863.json'))['clips']
assert len(m)==863 and len({c['terrain_id'] for c in m})==815
c=m[831]
assert (c['motion_id'],c['motion_name'],c['terrain_id'])==(831,'box_jump_on_180_001__A361',1045)
out['mapping']=c
data=Path('datasets/raw/unitree_g1_parkour_94201b8e')
files=[data/c[k] for k in ['motion_file','contacts_file','terrain_geoms','terrain_file']]+[p/'params/env.yaml',p/'params/agent.yaml']
for n in (3000,30000):
    for prefix in ('model','acp_state'):
        f=p/f'{prefix}_{n}.pt'
        ck=torch.load(f,map_location='cpu',weights_only=False)
        assert ck.get('iter',ck.get('iteration'))==n,(prefix,list(ck)[:22])
        if prefix=='acp_state':assert ck['motion_names']==[v['motion_name'] for v in m]
        files.append(f)
out['sha256']={str(f):digest(f) for f in files}
out['launch']=json.load(open('artifacts/phase1/train/launch_meta.json'))['command']
print(json.dumps(out,indent=2,ensure_ascii=False))
