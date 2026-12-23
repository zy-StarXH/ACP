"""Compare issued PD targets with post-step knee angle for each paired run."""
from pathlib import Path
import csv
import gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
columns=['ref','target','ctrl','meas']
with gzip.open(out.parent/'C/paired/joints_hip_knee_ankle.csv.gz','rt') as f:
    rows=[r for r in csv.DictReader(f) if r['motion_id'] in ('829','831') and int(r['frame'])>0]
fig,axes=plt.subplots(2,2,figsize=(11,6.4),sharey=True)
result=[]
for i,(mid,focus) in enumerate([(831,36),(829,52)]):
    limits=[max(int(r['frame']) for r in rows if r['motion_id']==str(mid) and r['arm']==arm and int(r['episode'])==ep)
            for arm in ('base','noise0') for ep in range(8)]
    n=min(limits)
    for j,arm in enumerate(('base','noise0')):
        ax=axes[i,j]
        data=np.full((n,8,4),np.nan)
        for r in rows:
            t=int(r['frame'])
            if r['motion_id']==str(mid) and r['arm']==arm and t<=n:
                assert t==int(r['control_step'])+1==int(r['ref_frame_local'])
                data[t-1,int(r['episode'])]=[float(r['right_knee_'+k]) for k in columns]
        assert np.isfinite(data).all()
        for k,(color,label) in enumerate(zip(['#162c43','#c74b21','#7950ad','#008376'],['Reference','Issued target','Delayed control','Measured'])):
            x=np.arange(1,n+1)
            y=data[:,:,k]
            ax.plot(x,np.median(y,axis=1),label=label,lw=1.8,ls='--' if k==2 else '-',color=color)
            if k==1:
                ax.fill_between(x,*np.quantile(y,[.25,.75],axis=1),color=color,alpha=.12)
        ax.axvline(focus,ls=':',color='#52657c')
        ax.set_title(f"{mid}   /   {arm}     ·     frame {focus}",loc='left',fontsize=11)
        ax.set(xlim=(1,n),xlabel='Frame (50 Hz)',ylabel='Right knee (rad)')
        ax.grid(alpha=.17)
        ax.spines[['right','top']].set_visible(False)
        for frame in ([32,36,40,45] if mid==831 else [44,48,52,56]):
            d=data[frame-1]
            print(mid,arm,frame,np.round(np.median(d,axis=0),3),sum(d[:,0]-d[:,1]>.5),np.median(abs(d[:,3]-d[:,1])).round(3))
            result.append([mid,arm,frame,*np.median(d,axis=0),sum(d[:,0]-d[:,1]>.5),np.median(abs(d[:,3]-d[:,1]))])
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
fig.text(.5,.018,'Median of 8 episodes per arm. Shading shows the issued target interquartile range. All traces stop at the shortest episode.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.94))
fig.savefig(out/'knee.png',dpi=150)
with (out/'knee.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['motion','arm','frame',*columns,'n_ref_minus_target_above_half_rad','median_abs_meas_minus_target_rad'])
    w.writerows(result)
