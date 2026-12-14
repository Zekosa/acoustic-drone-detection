"""One-run bounded DSP optimization and transfer study (exploratory, no ML).
Run beside analyze_cross_dataset_failures.py and analyze_signal_root_causes.py.
Reads verified existing audio; no downloads, no changes to frozen models or archives.
"""
import argparse, hashlib, json, time, tempfile, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import get_window, butter, sosfiltfilt, correlate, find_peaks
from scipy.ndimage import median_filter, maximum_filter1d
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/dsp_local_transfer_study'
WORK=ROOT/'results/dsp_local_transfer_study_work'
FS=22050; EPS=1e-30; ALPHA=.05; SEED=20261214
BINARY=('ITU','Svanstrom','SEU'); DOMAINS=(*BINARY,'DDL')
FAMILIES=('harmonic','acf','spectral_temporal','fusion')
REFS={'harmonic':'Harmonic','acf':'ACF','spectral_temporal':'Temporal','fusion':'V1'}
GRID=np.arange(80.,601.,4.)
RANGES={'broad':(80,600),'original':(170,350),'low':(80,200),'mid':(140,300),'high':(280,500),'upper':(350,600)}
BANDS=[(80,300),(300,800),(800,1500),(1500,2500),(2500,4500),(4500,6500),(6500,9000),(80,1500),(500,4000),(1500,6500)]
AC_BANDS=[(80,1500),(120,4000),(250,2500),(500,4500),(1000,6500)]
# One-factor sweeps around the declared baseline; limited extra interactions.
# FFT/window lengths are identical; no zero-padding claim.
BASE=(2048,'hann',.75,15,8,1,'uniform','median')
SPECS=[('baseline',BASE)]
for i,stage,values in [(0,'fft',[512,1024,4096,8192]),(1,'window',['hamming','blackman']),(2,'overlap',[.5,.875]),(3,'floor',[7,31,0]),(4,'harmonics',[3,5,12,16]),(5,'tolerance',[0,2]),(6,'weight',['inverse']),(7,'aggregation',['mean','q25','q75','ridge_q25','ridge_support'])]:
    for val in values:
        z=list(BASE);z[i]=val;SPECS.append((stage,tuple(z)))
# A few prespecified interactions; no Cartesian explosion.
SPECS += [('interaction',(4096,'hann',.75,31,8,1,'uniform','ridge_q25')),('interaction',(1024,'hann',.75,15,5,1,'uniform','ridge_q25')),('interaction',(4096,'hann',.75,31,5,1,'inverse','median'))]

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def db(x):return 10*np.log10(np.maximum(x,EPS))
def quant(x,q,axis=None):return np.quantile(x,q,axis=axis)

def spectrum(x,n,window,overlap):
    hop=max(1,int(round(n*(1-overlap))))
    a=np.lib.stride_tricks.sliding_window_view(x,n)[::hop]
    w=get_window(window,n,fftbins=True)
    z=np.fft.rfft(a*w,axis=1).T/w.sum()
    return np.abs(z)**2

def ridge(c):
    # Time-continuity penalty, +/-24 Hz per frame, 0.12 dB/Hz.
    n,t=c.shape; shifts=np.arange(-6,7); dp=c[:,0].copy(); back=np.zeros((t,n),np.int16)
    for j in range(1,t):
        q=np.full((len(shifts),n),-np.inf)
        for k,s in enumerate(shifts):
            dst=np.arange(max(0,-s),min(n,n-s));q[k,dst]=dp[dst+s]-.48*abs(s)
        k=q.argmax(axis=0);back[j]=np.arange(n)+shifts[k];dp=c[:,j]+q[k,np.arange(n)]
    path=np.empty(t,int);path[-1]=dp.argmax()
    for j in range(t-1,0,-1):path[j-1]=back[j,path[j]]
    return c[path,np.arange(t)]

FILTERS={b:butter(4,b,btype='bandpass',fs=FS,output='sos') for b in AC_BANDS}

def acf_scores(x,b):
    y=sosfiltfilt(FILTERS[b],x);r=correlate(y,y,mode='full',method='fft')[len(y)-1:]
    r=r[:int(4*FS/80)+3]/max(r[0],EPS)
    peaks,props=find_peaks(r,prominence=0,wlen=2*int(FS/80)+1)
    positive=peaks[r[peaks]>0];prom=props['prominences'];out={}
    for name,(lo,hi) in RANGES.items():
        l=int(np.ceil(FS/hi));h=int(np.floor(FS/lo));valid=(peaks>=l)&(peaks<=h)&(r[peaks]>0)
        p=peaks[valid];a=prom[valid];out[name,'max']=max(0.,float(r[l:h+1].max()))
        out[name,'prom']=float(a.max()) if len(a) else 0.
        for reps in (2,3):
            vals=[]
            for k,pr in zip(p,a):
                matches=[]
                for m in range(2,reps+1):
                    tol=max(2,int(np.ceil(.06*m*k)));idx=positive[np.abs(positive-m*k)<=tol]
                    matches.append(float(r[idx].max()) if len(idx) else 0.)
                vals.append(min(1.,pr)*r[k]*min(matches))
            out[name,'repeat'+str(reps)]=max(vals,default=0.)
    return out

# Stable named feature catalog, human-readable exact configurations.
CAT={}
def register(name,family,stage,params):
    req(name not in CAT,'Duplicate candidate '+name);CAT[name]=dict(family=family,stage=stage,parameters=params)
for i,(stage,spec) in enumerate(SPECS):
    ranges=list(RANGES) if stage=='baseline' else ['broad','original']
    for r in ranges:register(f'H{i:02d}_{r}','harmonic','range' if stage=='baseline' and r not in ('broad','original') else stage,dict(zip(('nfft','window','overlap','floor_bins','harmonics','tolerance_bins','weight','aggregation'),spec),spacing_hz=RANGES[r],grid_step_hz=4))
for b in AC_BANDS:
    for r in RANGES:
        for m in ('max','prom','repeat2','repeat3'):register(f'A{b[0]}_{b[1]}_{r}_{m}','acf','band_lag_metric',dict(band_hz=b,spacing_hz=RANGES[r],metric=m))
for b in BANDS:
    for m in ('absolute_db','relative_db','q25_relative_db','q75_relative_db','stability'):
        register(f'S{b[0]}_{b[1]}_{m}','spectral_temporal','band_energy',dict(band_hz=b,metric=m,nfft=2048,overlap=.75))
for m in ('flatness','entropy','flux','rms_dbfs','crest','spectral_centroid','spectral_bandwidth'):
    register('S_'+m,'spectral_temporal','global_spectral_temporal',dict(metric=m))
# Extra targeted ablations: remove selected spectral regions from the comb, and
# vary the ACF observation length. No continuous recording concatenation.
ABLATIONS=[(80,300),(300,1500),(1500,4000),(4000,9601)]
for lo,hi in ABLATIONS:
    register(f'H_drop_{lo}_{hi}','harmonic','band_ablation',dict(excluded_band_hz=(lo,hi),nfft=2048,harmonics=8,spacing_hz=(80,600),min_remaining_harmonics=3))
for b in [(80,1500),(120,4000)]:
    for seconds in (.25,.5):
        for r in ('broad','original'):
            for m in ('max','prom','repeat3'):
                register(f'A_frame_{b[0]}_{b[1]}_{seconds}_{r}_{m}','acf','observation_length',dict(band_hz=b,frame_seconds=seconds,spacing_hz=RANGES[r],metric=m,aggregation='median across nonoverlapping frames'))
NEW=list(CAT)

def extract(pcm):
    x=np.asarray(pcm,float)/32768.;req(x.shape==(FS,) and np.isfinite(x).all(),'Invalid PCM')
    centered=x-x.mean();out={};ps={};contrast_cache={};map_cache={}
    for i,(stage,spec) in enumerate(SPECS):
        n,w,o,floor,h,tol,weight,agg=spec;pk=(n,w,o)
        if pk not in ps:ps[pk]=spectrum(centered,*pk)
        p=ps[pk];ck=(pk,floor,tol)
        if ck not in contrast_cache:
            # Crop before median filtering: include all tested harmonics up to 9600 Hz.
            p=p[:min(len(p),int(np.ceil(9600*n/FS))+40)]
            ref=np.median(p[max(1,int(80*n/FS)):],axis=0,keepdims=True) if floor==0 else median_filter(p,size=(floor,1),mode='nearest')
            c=db(p)-db(ref);contrast_cache[ck]=maximum_filter1d(c,size=2*tol+1,axis=0) if tol else c
        c=contrast_cache[ck];mk=(ck,h,weight)
        if mk not in map_cache:
            idx=np.rint(GRID[:,None]*np.arange(1,h+1)[None,:]*n/FS).astype(int);req(idx.max()<len(c),'Comb Nyquist')
            weights=np.ones(h) if weight=='uniform' else 1/np.arange(1,h+1)
            map_cache[mk]=np.average(c[idx],axis=1,weights=weights)
        cm=map_cache[mk];ranges=list(RANGES) if stage=='baseline' else ['broad','original']
        for r in ranges:
            lo,hi=RANGES[r];a=cm[(GRID>=lo)&(GRID<=hi)]
            if agg.startswith('ridge'):
                rv=ridge(a);v=quant(rv,.25) if agg=='ridge_q25' else np.mean(rv>=6)
            else:
                profile={'mean':lambda:np.mean(a,axis=1),'median':lambda:np.median(a,axis=1),'q25':lambda:quant(a,.25,axis=1),'q75':lambda:quant(a,.75,axis=1)}[agg]();v=profile.max()
            out[f'H{i:02d}_{r}']=float(v)
    # Harmonic band ablations are exclusion experiments, not frequency-response models.
    ck=((2048,'hann',.75),15,1);c=contrast_cache[ck];freqs=GRID[:,None]*np.arange(1,9)[None,:];idx=np.rint(freqs*2048/FS).astype(int);hits=c[idx]
    for lo,hi in ABLATIONS:
        keep=(freqs<lo)|(freqs>=hi);valid=keep.sum(axis=1)>=3
        cm=(hits*keep[:,:,None]).sum(axis=1)/np.maximum(keep.sum(axis=1)[:,None],1)
        out[f'H_drop_{lo}_{hi}']=float(np.median(cm[valid],axis=1).max())
    for b in AC_BANDS:
        for (r,m),v in acf_scores(centered,b).items():out[f'A{b[0]}_{b[1]}_{r}_{m}']=v
    for b in [(80,1500),(120,4000)]:
        for seconds in (.25,.5):
            size=int(seconds*FS);frames=[centered[j*size:(j+1)*size] for j in range(int(round(1/seconds)))];scores=[acf_scores(x,b) for x in frames]
            for r in ('broad','original'):
                for m in ('max','prom','repeat3'):out[f'A_frame_{b[0]}_{b[1]}_{seconds}_{r}_{m}']=float(np.median([a[r,m] for a in scores]))
    p=ps[(2048,'hann',.75)];f=np.arange(len(p))*FS/2048
    # One-sided energy weighting; no absolute SPL claim.
    p=p.copy();p[1:-1]*=2;total=p.sum(axis=0);avg=p.mean(axis=1);den=max(avg.sum(),EPS)
    for lo,hi in BANDS:
        e=p[(f>=lo)&(f<hi)].sum(axis=0);rel=db(e/np.maximum(total,EPS));key=f'S{lo}_{hi}_'
        out[key+'absolute_db']=float(db(e.mean()));out[key+'relative_db']=float(db(e.sum()/max(total.sum(),EPS)))
        out[key+'q25_relative_db']=float(quant(rel,.25));out[key+'q75_relative_db']=float(quant(rel,.75));out[key+'stability']=-float(np.std(rel))
    prob=avg/den;cent=float(np.dot(prob,f));norm=p/np.maximum(total,EPS)
    out.update(S_flatness=float(np.exp(np.mean(np.log(np.maximum(avg[1:],EPS))))/max(avg[1:].mean(),EPS)),S_entropy=float(-np.sum(prob*np.log(np.maximum(prob,EPS)))/np.log(len(prob))),S_flux=float(np.mean(np.linalg.norm(np.diff(norm,axis=1),axis=0))),S_rms_dbfs=float(db(np.mean(x*x))),S_crest=float(np.max(np.abs(centered))/max(np.sqrt(np.mean(centered*centered)),1e-15)),S_spectral_centroid=cent,S_spectral_bandwidth=float(np.sqrt(np.dot(prob,(f-cent)**2))))
    req(set(out)==set(NEW) and np.isfinite(list(out.values())).all(),'Feature catalog mismatch/nonfinite')
    return np.array([out[k] for k in NEW])

# Statistics and metadata-only folds.
def auc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float);n=y.sum();m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan

def threshold(s):
    s=np.asarray(s,float);req(len(s)>0 and np.isfinite(s).all(),'No negatives');return float(np.sort(s)[::-1][min(int(np.floor(ALPHA*len(s))),len(s)-1)])

def calibrate(q,s):
    s=np.asarray(s);negative=q.label.ne('drone').to_numpy();vals=[]
    for st in sorted(q.loc[negative,'stratum'].unique()):
        mask=negative&q.stratum.eq(st).to_numpy();vals.append((str(st),threshold(s[mask]),int(mask.sum()),int(q.loc[mask,'group'].nunique())))
    req(bool(vals),'No negative strata');t=max(v[1] for v in vals)
    req(all(np.mean(s[negative&q.stratum.eq(st).to_numpy()]>t)<=ALPHA+1e-12 for st,_,_,_ in vals),'Threshold calibration failure')
    return t,vals

def folds(q):
    # Metadata only. Prefer balanced stratum group counts AND window counts.
    # A group can have mixed strata: assign the entire group together.
    groups=sorted(q.group.astype(str).unique());st=sorted(q.stratum.unique());gidx={g:i for i,g in enumerate(groups)}
    counts=np.zeros((len(groups),len(st)),int)
    for (g,s),z in q.groupby(['group','stratum']):counts[gidx[str(g)],st.index(s)]=len(z)
    req(np.all((counts>0).sum(axis=0)>=3),'Need three groups per stratum for group-disjoint fit/cal/eval: '+str(st))
    rng=np.random.default_rng(SEED);best=None;cost=np.inf
    for _ in range(12000):
        a=np.empty(len(groups),int);perm=rng.permutation(len(groups));a[perm]=np.arange(len(groups))%3
        c=np.stack([counts[a==i].sum(axis=0) for i in range(3)]);g=np.stack([(counts[a==i]>0).sum(axis=0) for i in range(3)])
        if (c==0).any():continue
        val=float(np.mean(((c-c.mean(axis=0))/np.maximum(c.mean(axis=0),1))**2)+np.mean(((g-g.mean(axis=0))/np.maximum(g.mean(axis=0),1))**2))
        if val<cost:best=a.copy();cost=val
        if cost<.001:break
    req(best is not None,'No valid group partition');return q.group.astype(str).map(dict(zip(groups,best))).to_numpy(int)

def group_pd(q,p):
    z=q.loc[q.label.eq('drone'),['group','stratum']].copy();z['p']=np.asarray(p)[q.label.eq('drone').to_numpy()]
    return float(z.groupby(['stratum','group']).p.mean().groupby(level=0).mean().mean())

def select_key(q,s):
    t,_=calibrate(q,s);return (group_pd(q,s>t),auc(q.label.eq('drone'),s))

def single(col,direction=1):return dict(kind='single',column=col,direction=int(direction))
def score(q,b):
    if b['kind']=='single':return b['direction']*q[b['column']].to_numpy(float)
    a=np.stack([(score(q,c['model'])-c['center'])/c['scale'] for c in b['components']]);return (np.min(a,axis=0) if b['rule']=='AND' else np.max(a,axis=0) if b['rule']=='OR' else np.median(a,axis=0))

def fit_candidates(q,cols):
    # Direction is fixed high-is-evidence for harmonic/ACF; spectral direction can be chosen on fit only.
    out=[]
    for k in cols:
        dirs=(1,-1) if CAT[k]['family']=='spectral_temporal' else (1,)
        for sign in dirs:
            b=single(k,sign);a=score(q,b);key=select_key(q,a);out.append((key,b))
    return sorted(out,key=lambda r:r[0],reverse=True)

def fuse_candidates(q,chosen):
    out=[]
    for n in (2,3):
        for members in itertools.combinations(chosen,n):
            components=[]
            for b in members:
                s=score(q,b);t,_=calibrate(q,s);scale=float(quant(s,.75)-quant(s,.25));scale=max(scale,1e-9)
                components.append(dict(model=b,center=t,scale=scale))
            for rule in (('AND','OR') if n==2 else ('AND','OR','MAJORITY')):
                b=dict(kind='fusion',rule=rule,components=components);out.append((select_key(q,score(q,b)),b))
    return sorted(out,key=lambda r:r[0],reverse=True)

def evaluate(q):
    bundles=[];selection=[];pred=[];stages=[]
    # Rotations: evaluation fold k, calibration k+1, fit k+2. No target fitting for transfer.
    for source in BINARY:
        local=q[q.domain==source]
        for k in range(3):
            fit=local[local.fold==(k+2)%3];cal=local[local.fold==(k+1)%3];ev=local[local.fold==k]
            req(not (set(fit.group)&set(cal.group) or set(fit.group)&set(ev.group) or set(cal.group)&set(ev.group)),'Group leakage')
            chosen=[];models=[]
            for fam in FAMILIES[:3]:
                ranking=fit_candidates(fit,[c for c in NEW if CAT[c]['family']==fam]);chosen.append(ranking[0][1]);models.append((fam,'optimized',ranking[0][1]))
                for (pd_,a),b in ranking:selection.append(dict(source=source,fold=k,family=fam,stage=CAT[b['column']]['stage'],candidate=b['column'],direction=b['direction'],fit_group_PD=pd_,fit_AUC=a))
                # Stage-wise winners evaluated on excluded groups, no selection from these outcomes.
                for stage in dict.fromkeys(CAT[c]['stage'] for c in NEW if CAT[c]['family']==fam):
                    b=next(b for _,b in ranking if CAT[b['column']]['stage']==stage);t,_=calibrate(cal,score(cal,b));s=score(ev,b);y=ev.label.eq('drone').to_numpy();p=s>t
                    stages.append(dict(source=source,fold=k,family=fam,stage=stage,candidate=b['column'],direction=b['direction'],PD=float(p[y].mean()),PFA=float(p[~y].mean()),AUC=auc(y,s),threshold=t))
            ranking=fuse_candidates(fit,chosen);models.append(('fusion','optimized',ranking[0][1]))
            for (pd_,a),b in ranking:selection.append(dict(source=source,fold=k,family='fusion',stage='deterministic_logic',candidate=json.dumps(b,sort_keys=True),direction=1,fit_group_PD=pd_,fit_AUC=a))
            for fam,ref in REFS.items():models.append((fam,'threshold_only',single('ref::'+ref)))
            for fam,arm,b in models:
                t,details=calibrate(cal,score(cal,b));bundle=dict(source=source,fold=k,family=fam,arm=arm,model=b,threshold=t,calibration=[dict(stratum=s,threshold=tt,windows=n,groups=g) for s,tt,n,g in details]);bundles.append(bundle)
                for target in DOMAINS:
                    z=q[(q.domain==target)&(q.fold==k)];s=score(z,b);p=s>t
                    for j,(_,r) in enumerate(z.iterrows()):pred.append(dict(source=source,target=target,fold=k,family=fam,arm=arm,filename=r.filename,group=str(r.group),stratum=r.stratum,label=r.label,score=float(s[j]),decision=bool(p[j])))
            print(f'{source}: rotation {k+1}/3 complete; local selection and all transfers',flush=True)
    # Frozen reference predictions for same target groups; no source-specific calibration.
    for target in DOMAINS:
        z=q[q.domain==target]
        for fam,ref in REFS.items():
            for _,r in z.iterrows():pred.append(dict(source='Frozen',target=target,fold=int(r.fold),family=fam,arm='frozen',filename=r.filename,group=str(r.group),stratum=r.stratum,label=r.label,score=float(r['ref::'+ref]),decision=bool(r['decision::'+ref])))
    return pd.DataFrame(pred),bundles,pd.DataFrame(selection),pd.DataFrame(stages)

def metrics(p):
    y=p.label.eq('drone').to_numpy();d=p.decision.to_numpy(bool);n=y.sum();m=(~y).sum();pd_=float(d[y].mean()) if n else np.nan;pf=float(d[~y].mean()) if m else np.nan
    # Different fold parameters/scales: AUC within fold, pair-count-weighted mean.
    av=[];wt=[]
    for _,z in p.groupby('fold'):
        yy=z.label.eq('drone').to_numpy();w=int(yy.sum()*(~yy).sum())
        if w:av.append(auc(yy,z.score));wt.append(w)
    # Frozen comparator uses same fold AUC definition for apples-to-apples.
    return dict(windows=len(p),positive=int(n),negative=int(m),groups=p.group.nunique(),TP=int(d[y].sum()),FP=int(d[~y].sum()) if m else np.nan,PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,AUC_fold_weighted=float(np.average(av,weights=wt)) if wt else np.nan)

def summarize(p):
    keys=['source','target','family','arm'];rows=[];cond=[];sens=[]
    for key,z in p.groupby(keys,sort=False):
        base=dict(zip(keys,key));rows.append(dict(**base,**metrics(z)))
        for s,g in z.groupby('stratum'):cond.append(dict(**base,stratum=s,label=g.label.iloc[0],windows=len(g),groups=g.group.nunique(),positive_rate=float(g.decision.mean())))
        if key[1]=='SEU':
            for scope,pos,neg in [('real_background','drone','real_background'),('replay','drone','controlled_replay'),('quiet_vs_background','quiet_outdoor','real_background'),('urban_vs_background','urban_outdoor','real_background')]:
                v=z[(z.label.eq(pos) if pos=='drone' else z.stratum.eq(pos))|z.stratum.eq(neg)];sens.append(dict(**base,scope=scope,**metrics(v)))
        if key[1]=='Svanstrom':
            for neg in ('background','helicopter'):
                v=z[z.label.eq('drone')|z.stratum.eq(neg)];sens.append(dict(**base,scope=neg,**metrics(v)))
    return pd.DataFrame(rows),pd.DataFrame(cond),pd.DataFrame(sens)

def gaps(m):
    rows=[]
    for target in BINARY:
        for fam in FAMILIES:
            q=m[(m.target==target)&(m.family==fam)];loc=q[(q.source==target)&(q.arm=='optimized')].iloc[0];base=q[q.arm=='frozen'].iloc[0];th=q[(q.source==target)&(q.arm=='threshold_only')].iloc[0]
            for source in BINARY:
                z=q[(q.source==source)&(q.arm=='optimized')].iloc[0];rows.append(dict(target=target,family=fam,source=source,local_AUC=loc.AUC_fold_weighted,transfer_AUC=z.AUC_fold_weighted,local_minus_transfer_AUC=loc.AUC_fold_weighted-z.AUC_fold_weighted,residual_gap=1-loc.AUC_fold_weighted,local_minus_frozen_AUC=loc.AUC_fold_weighted-base.AUC_fold_weighted,threshold_only_delta_PD=th.PD-base.PD,threshold_only_delta_PFA=th.PFA-base.PFA))
    return pd.DataFrame(rows)

def figures(m,c,s,st,out):
    # Matrix per DSP family, include actual PD/PFA and fold-weighted AUC.
    for fam in FAMILIES:
        fig,ax=plt.subplots(1,3,figsize=(14,4.4),layout='constrained');z=m[(m.family==fam)&(m.arm=='optimized')]
        for a,k in zip(ax,['PD','PFA','AUC_fold_weighted']):
            v=z.pivot(index='source',columns='target',values=k).reindex(index=BINARY,columns=DOMAINS);im=a.imshow(np.ma.masked_invalid(v),vmin=0,vmax=1,cmap='viridis_r' if k=='PFA' else 'viridis',aspect='auto');a.set_xticks(range(4),DOMAINS);a.set_yticks(range(3),BINARY);a.set(xlabel='Evaluation domain',ylabel='Optimization domain',title=k)
            for i,j in itertools.product(range(3),range(4)):
                x=v.iloc[i,j];a.text(j,i,'N/A' if not np.isfinite(x) else f'{x:.3f}',ha='center',va='center',color='white' if np.isfinite(x) and (x>.55 if k=='PFA' else x<.45) else 'black',fontsize=10)
            fig.colorbar(im,ax=a,shrink=.7)
        fig.suptitle(f'{fam}: group-held-out local and transfer results');fig.savefig(out/f'01_transfer_{fam}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(3,3,figsize=(15,10),layout='constrained')
    for i,target in enumerate(BINARY):
        for j,k in enumerate(['PD','PFA','AUC_fold_weighted']):
            a=ax[i,j];z=m[(m.target==target)&((m.source==target)|(m.arm=='frozen'))];v=z.pivot(index='family',columns='arm',values=k).reindex(index=FAMILIES,columns=['frozen','threshold_only','optimized']);v.plot.bar(ax=a,legend=i==0 and j==0,rot=20);a.set(ylim=(0,1),title=f'{target}: {k}',xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'02_local_adaptation.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(15,8),layout='constrained')
    for a,(target,k) in zip(ax.flat,itertools.product(('Svanstrom','SEU'),('positive_rate','AUC_fold_weighted'))):
        if k=='positive_rate':z=c[(c.target==target)&((c.source==target)|(c.arm=='frozen'))&(c.family=='fusion')];idx='stratum'
        else:z=s[(s.target==target)&((s.source==target)|(s.arm=='frozen'))&(s.family=='fusion')];idx='scope'
        v=z.pivot(index=idx,columns='arm',values=k).reindex(columns=['frozen','threshold_only','optimized']);v.plot.bar(ax=a,rot=20);a.set(ylim=(0,1),title=f'{target}: {k} (fusion)',xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'03_interference_conditions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for a,target in zip(ax,BINARY):
        z=st[st.source==target].groupby(['family','stage']).AUC.mean();z.plot.bar(ax=a,rot=70);a.set(title=target,ylabel='Mean held-fold AUC',ylim=(0,1),xlabel='');a.tick_params(axis='x',labelsize=7)
    fig.savefig(out/'04_stage_ablation.png',dpi=150);plt.close(fig)

def scope_rows(q,scope):
    if scope=='quiet_vs_background':return q[q.stratum.isin(['quiet_outdoor','real_background'])]
    if scope=='urban_vs_background':return q[q.stratum.isin(['urban_outdoor','real_background'])]
    if scope=='drone_vs_replay':return q[q.label.eq('drone')|q.stratum.eq('controlled_replay')]
    if scope=='drone_vs_background':return q[q.label.eq('drone')|q.stratum.isin(['background','real_background'])]
    if scope=='drone_vs_helicopter':return q[q.label.eq('drone')|q.stratum.eq('helicopter')]
    raise ValueError(scope)

def specialized(q):
    # Separate local diagnostic objectives. Preserve labels. These models are NOT
    # candidates for the full frozen task and are not used in the transfer matrix.
    rows=[];bundles=[];pred=[]
    for d,scopes in [('Svanstrom',('drone_vs_background','drone_vs_helicopter')),('SEU',('quiet_vs_background','urban_vs_background','drone_vs_replay','drone_vs_background'))]:
        for scope in scopes:
            local=scope_rows(q[q.domain==d],scope)
            for k in range(3):
                fit=local[local.fold==(k+2)%3];cal=local[local.fold==(k+1)%3];ev=local[local.fold==k]
                chosen=[];models=[]
                for fam in FAMILIES[:3]:
                    b=fit_candidates(fit,[c for c in NEW if CAT[c]['family']==fam])[0][1];chosen.append(b);models.append((fam,b))
                models.append(('fusion',fuse_candidates(fit,chosen)[0][1]))
                for fam,b in models:
                    t,details=calibrate(cal,score(cal,b));bundles.append(dict(source=d,scope=scope,fold=k,family=fam,model=b,threshold=t,calibration=[dict(stratum=s,threshold=tt,windows=n,groups=g) for s,tt,n,g in details]));s=score(ev,b);p=s>t
                    for j,(_,r) in enumerate(ev.iterrows()):pred.append(dict(domain=d,scope=scope,fold=k,family=fam,filename=r.filename,label=r.label,stratum=r.stratum,group=str(r.group),score=float(s[j]),decision=bool(p[j])))
            print(f'{d}/{scope}: specialized diagnostic complete',flush=True)
    p=pd.DataFrame(pred)
    for key,z in p.groupby(['domain','scope','family']):rows.append(dict(zip(['domain','scope','family'],key),**metrics(z)))
    return pd.DataFrame(rows),bundles,p

def specialty_figure(m,out):
    fig,ax=plt.subplots(1,3,figsize=(17,6),layout='constrained');z=m.assign(task=m.domain+'\n'+m.scope)
    for a,k in zip(ax,['PD','PFA','AUC_fold_weighted']):
        v=z.pivot(index='task',columns='family',values=k).reindex(columns=FAMILIES);v.plot.bar(ax=a,rot=55,legend=a is ax[0]);a.set(ylim=(0,1),title=k,xlabel='');a.tick_params(axis='x',labelsize=8);a.grid(axis='y',alpha=.2)
    fig.suptitle('Specialized objectives | separate diagnostic models, not the full binary benchmark');fig.savefig(out/'05_specialized_objectives.png',dpi=150);plt.close(fig)

def ddl_observability(q):
    # Positive-only: describe distributions, never select a binary threshold on DDL.
    rows=[]
    for st,z in q[q.domain=='DDL'].groupby('stratum'):
        for k in NEW:
            a=z[k].to_numpy(float);g=z.groupby('group')[k].median()
            rows.append(dict(stratum=st,feature=k,family=CAT[k]['family'],windows=len(a),groups=len(g),p10=float(quant(a,.1)),median=float(quant(a,.5)),p90=float(quant(a,.9)),median_of_group_medians=float(g.median())))
    return pd.DataFrame(rows)

def local_intervals(p,reps=200):
    rng=np.random.default_rng(SEED);rows=[]
    # Paired group resampling within evaluation fold, with complete groups.
    # Conditional on already selected configurations; does not include fit variability.
    for d in BINARY:
        for fam in FAMILIES:
            a=p[(p.target==d)&(p.source==d)&(p.family==fam)&(p.arm=='optimized')].copy()
            b=p[(p.target==d)&(p.family==fam)&(p.arm=='frozen')].copy()
            z=a.merge(b[['filename','score','decision']],on='filename',validate='one_to_one',suffixes=('','_ref'));req(len(z)==len(a)==len(b),'Bootstrap IDs')
            clusters=[[g.index.to_numpy() for _,g in f.groupby('group',sort=True)] for _,f in z.groupby('fold',sort=True)];vals=[]
            y=z.label.eq('drone').to_numpy();s=z.score.to_numpy();r=z.score_ref.to_numpy();pp=z.decision.to_numpy(bool);rr=z.decision_ref.to_numpy(bool);ff=z.fold.to_numpy()
            for _ in range(reps):
                ix=np.concatenate([np.concatenate([gs[i] for i in rng.integers(len(gs),size=len(gs))]) for gs in clusters]);yy=y[ix]
                if yy.all() or not yy.any():continue
                ds=[];weights=[]
                for k in range(3):
                    j=ix[ff[ix]==k];w=int(y[j].sum()*(~y[j]).sum())
                    if w:ds.append(auc(y[j],s[j])-auc(y[j],r[j]));weights.append(w)
                if not weights:continue
                vals.append([pp[ix][yy].mean(),pp[ix][~yy].mean(),pp[ix][yy].mean()-rr[ix][yy].mean(),pp[ix][~yy].mean()-rr[ix][~yy].mean(),np.average(ds,weights=weights)])
            req(bool(vals),'No valid bootstrap resamples');ci=np.quantile(vals,[.025,.975],axis=0);row=dict(domain=d,family=fam,reps_valid=len(vals))
            for i,k in enumerate(['PD','PFA','delta_PD','delta_PFA','delta_AUC']):row[k+'_lo']=float(ci[0,i]);row[k+'_hi']=float(ci[1,i])
            rows.append(row)
    return pd.DataFrame(rows)

def load_verified():
    import analyze_cross_dataset_failures as old
    import analyze_signal_root_causes as prior
    data=old.load_all();prov=read(old.checked(prior.OUT/'provenance.json'))
    req(prov['script_sha256']==sha(Path(prior.__file__)),'Prior script differs from completed run')
    previous=pd.read_csv(old.checked(prior.OUT/'all_window_signal_metrics.csv',prov['outputs']['all_window_signal_metrics.csv']))
    req(len(previous)==2138 and not previous.duplicated(['domain','filename']).any(),'Prior window identity')
    for f in [Path(__file__),Path(old.__file__),Path(prior.__file__)]:old.checked(f)
    rows=[];WORK.mkdir(parents=True,exist_ok=True)
    for d,(v,D,S,F) in data.items():
        prev=previous[previous.domain==d].set_index('filename').loc[v.filename].reset_index()
        for k in ['label','group','stratum']:req(prev[k].astype(str).equals(v[k].astype(str)),f'{d} {k} mismatch')
        y=v.label.eq('drone').to_numpy();wrong=np.sum(D.drop(columns=old.COMP).to_numpy(bool)!=y[:,None],axis=1);req(np.array_equal(wrong,prev.policies_wrong),'Frozen decision mismatch '+d)
        z=v[['filename','label','group','stratum']].copy();z.insert(0,'domain',d);z['fold']=folds(z)
        for ref in REFS.values():
            req(ref in S and ref in D,'Missing reference '+ref);z['ref::'+ref]=S[ref].to_numpy(float);z['decision::'+ref]=D[ref].to_numpy(bool)
        get=prior.audio_loader(d,v,old);features=[];start=time.perf_counter();cache=WORK/(d+'.npz');marker=WORK/(d+'.json');cached=None
        # Cache is only reused when its source code and exact audio fingerprint match.
        # Every audio window is reverified, even on resume. A missing/stale marker
        # means recompute; no original archive is ever modified.
        if marker.is_file() and cache.is_file():
            meta=read(marker)
            if meta.get('script_sha256')==sha(Path(__file__)) and meta.get('sha256')==sha(cache):
                with np.load(cache,allow_pickle=False) as a:
                    if np.array_equal(a['filename'],z.filename.to_numpy(str)) and np.array_equal(a['columns'],np.array(NEW)) and a['features'].shape==(len(z),len(NEW)) and a['audio_hash'].shape==(len(z),) and np.isfinite(a['features']).all():cached=(a['features'].copy(),a['audio_hash'].copy())
        hashes=[]
        for i in range(len(z)):
            pcm=get(i);h=hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest();hashes.append(h)
            features.append(cached[0][i] if cached is not None and h==cached[1][i] else extract(pcm))
            if (i+1)%50==0 or i+1==len(z):print(f'{d}: {i+1}/{len(z)} verified windows; {time.perf_counter()-start:.1f}s elapsed',flush=True)
        matrix=np.stack(features);tmp=cache.with_suffix('.tmp.npz');np.savez_compressed(tmp,filename=z.filename.to_numpy(str),columns=np.array(NEW),features=matrix,audio_hash=np.array(hashes));tmp.replace(cache);write(marker,dict(script_sha256=sha(Path(__file__)),sha256=sha(cache)))
        rows.append(pd.concat([z.reset_index(drop=True),pd.DataFrame(matrix,columns=NEW)],axis=1))
    q=pd.concat(rows,ignore_index=True);req(len(q)==2138 and not q.duplicated(['domain','filename']).any(),'Window inventory');req(q[q.domain=='DDL'].label.eq('drone').all(),'DDL must remain positive-only')
    return q,old

def selftest():
    t=np.arange(FS)/FS;rng=np.random.default_rng(42);x=sum(.08/k*np.cos(2*np.pi*k*250*t) for k in range(1,9))*32768;noise=.05*rng.normal(size=FS)*32768
    p=extract(x);n=extract(noise);silent=extract(np.zeros(FS));low=extract(.2*32768*np.cos(2*np.pi*30*t));gain=extract(x*.2)
    ix=NEW.index('H00_broad');ac=NEW.index('A120_4000_broad_repeat3');req(p[ix]>n[ix] and p[ac]>.5 and p[ac]>low[ac] and silent[ac]==0,'Harmonic/ACF controls');req(abs(p[ix]-gain[ix])<1e-7,'Comb gain invariance');req(auc([1,0],[1,1])==.5 and np.isnan(auc([1],[1])),'AUC ties/missing negatives');req(threshold(np.ones(5))==1,'Threshold ties');cm=np.zeros((20,10));cm[np.arange(5,15),np.arange(10)]=10;req(np.all(ridge(cm)==10),'Ridge test')
    # Small complete synthetic archive: one group per stratum per fold, two clips.
    strata={'ITU':[('drone','drone'),('background','background')],'Svanstrom':[('drone','drone'),('background','background'),('helicopter','helicopter')],'SEU':[('quiet_outdoor','drone'),('urban_outdoor','drone'),('real_background','background'),('controlled_replay','background')],'DDL':[('MINI','drone'),('PRO4','drone')]}
    rows=[]
    for d in DOMAINS:
        for st,label in strata[d]:
            for i in range(3):
                for j in range(2):
                    a=p if label=='drone' else n;z=dict(domain=d,stratum=st,label=label,group=f'{st}_{i}',filename=f'{st}_{i}_{j}',**dict(zip(NEW,a)))
                    for ref in REFS.values():z['ref::'+ref]=1. if label=='drone' else -1.;z['decision::'+ref]=label=='drone'
                    rows.append(z)
    q=pd.DataFrame(rows);q['fold']=-1
    for d,z in q.groupby('domain'):q.loc[z.index,'fold']=folds(z)
    pred,b,sel,st=evaluate(q);m,c,s=summarize(pred);req(len(b)==72 and len(m)==112,'Inventory mismatch');req(m[m.target=='DDL'].PFA.isna().all() and m[m.target=='DDL'].AUC_fold_weighted.isna().all(),'Positive only metrics');req(np.all(m[m.target!='DDL'].PD==1),'Synthetic transfer');req(len(gaps(m))==36,'Gap inventory')
    sm,sb,sp=specialized(q);req(len(sm)==24 and len(sb)==72,'Specialized inventory');ci=local_intervals(pred,20);req(len(ci)==12,'Bootstrap inventory')
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);figures(m,c,s,st,out);specialty_figure(sm,out);req(len(list(out.glob('*.png')))==8,'Missing plots')
    print(f'Synthetic extraction ({len(NEW)} scores), grouping, thresholds, fusion, transfer, DDL, special objectives, bootstrap and 8 plots: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();start=time.perf_counter();selftest()
    if args.self_test:return
    req(not OUT.exists(),'Output already exists; preserve or rename it before re-running')
    q,old=load_verified();print(f'{len(q)} verified windows, {len(NEW)} DSP feature scores; starting optimization',flush=True)
    p,b,sel,st=evaluate(q);m,c,s=summarize(p);g=gaps(m);sm,sb,sp=specialized(q);ci=local_intervals(p)
    for f,h in old.H.items():req(sha(f)==h,'Original input changed '+str(f))
    # Write only a fresh directory, never overwrite a previous experiment.
    OUT.mkdir(parents=True,exist_ok=False)
    tables={'window_features':q,'window_decisions':p,'metrics':m,'condition_rates':c,'negative_sensitivity':s,'fit_candidate_scores':sel,'stage_results':st,'transfer_gaps':g,'specialized_metrics':sm,'specialized_decisions':sp,'local_group_bootstrap':ci,'group_folds':q[['domain','group','fold']].drop_duplicates(),'ddl_positive_observability':ddl_observability(q)}
    for k,v in tables.items():v.to_csv(OUT/(k+'.csv'),index=False)
    write(OUT/'candidate_catalog.json',CAT);write(OUT/'optimized_fold_bundles.json',b);write(OUT/'specialized_fold_bundles.json',sb)
    figures(m,c,s,st,OUT);specialty_figure(sm,OUT)
    write(OUT/'provenance.json',dict(scope='exploratory DSP-only, previously examined domains; 3 rotations with disjoint fit/calibration/evaluation groups; no independent validation; no ML fitting; original archives unchanged',seed=SEED,pfa_target=ALPHA,selection='maximize equal-stratum/equal-group PD on fit groups at threshold constrained by each negative fit stratum; tie-break AUC; separate calibration groups',auc='pair-count weighted within evaluation fold; not pooled across distinct score scales',bootstrap='200 paired group resamples within fixed evaluation folds; conditional on fitted configurations; exploratory unadjusted intervals',inputs={str(f.relative_to(ROOT)):h for f,h in old.H.items()},outputs={f.name:sha(f) for f in OUT.iterdir() if f.is_file()}))
    cols=['source','target','family','arm','PD','PFA','BA','AUC_fold_weighted'];print('\nLOCAL OPTIMIZATION VS FROZEN AND THRESHOLD ONLY\n'+m[((m.source==m.target)|(m.arm=='frozen'))&m.target.isin(BINARY)][cols].round(4).to_string(index=False))
    for fam in FAMILIES:
        print('\nTRANSFER '+fam.upper());z=m[(m.family==fam)&(m.arm=='optimized')]
        for k in ('PD','PFA','AUC_fold_weighted'):print(k+'\n'+z.pivot(index='source',columns='target',values=k).reindex(index=BINARY,columns=DOMAINS).round(4).to_string())
    print('\nSELECTED PARAMETERS (per rotation)');
    for z in b:
        if z['arm']=='optimized':
            mod=z['model'];print(z['source'],z['fold'],z['family'],json.dumps(mod,sort_keys=True),'threshold',round(z['threshold'],5));
            if mod['kind']=='single':print('  parameters:',json.dumps(CAT[mod['column']]['parameters'],sort_keys=True))
    print('\nSPECIALIZED OBJECTIVES (separate local task; no relabeling)\n'+sm[['domain','scope','family','PD','PFA','AUC_fold_weighted']].round(4).to_string(index=False));print('\nLOCAL GROUP BOOTSTRAP\n'+ci.round(4).to_string(index=False));print(f'\nSaved 8 PNG figures and {len(tables)} CSV tables to {OUT}; elapsed {time.perf_counter()-start:.1f}s. No changes to original archives.',flush=True)

if __name__=='__main__':main()
