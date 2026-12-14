"""Fixed CNN ensemble controls on saved ITU training-fold logits only.
No waveform reads, fitting, validation/test evaluation or held-label tuning.
Run from project root: python compare_cnn_ensembles.py [--no-show]
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'results/ml_cnn_dual_representations'
ARCH = ROOT / 'results/ml_cnn_architecture'
OUT = ROOT / 'results/ml_cnn_ensembles'
NAMES = ('Depth4', 'MelFilteredACF', 'K3x3_seed2', 'K7x3')
SHORT = ('D', 'F', 'S', 'K')
POLICIES = {'cal4': (.04,None), 'cal2': (.02,None), 'group4': (.04,.04),
            'group2': (.02,.04), 'cal1': (.01,None)}
# Fixed before reading held outcomes. No optimization on the held logits.
COMBOS = {'DF':(0,1), 'DS':(0,2), 'DK':(0,3), 'FS':(1,2),
          'DFS':(0,1,2), 'DFK':(0,1,3), 'DFSK':(0,1,2,3)}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def cut(bg,limit):
    bg=np.asarray(bg,dtype=float)
    req(len(bg)>0 and np.isfinite(bg).all() and 0<=limit<1,'Invalid threshold input')
    return float(np.sort(bg)[::-1][int(np.floor(limit*len(bg)+1e-10))])

def calibrate(s,y,g,limit,cap):
    t=cut(s[~y],limit)
    if cap is not None:
        t=max(t,*(cut(s[(~y)&(g==k)],cap) for k in np.unique(g[~y])))
    req(np.mean(s[~y]>t)<=limit+1e-12,'Calibration pooled budget')
    if cap is not None:
        req(all(np.mean(s[(~y)&(g==k)]>t)<=cap+1e-12 for k in np.unique(g[~y])),'Calibration group budget')
    return t

def transform(c,h,y):
    # Column-wise affine normalization: 0 = background median;
    # 1 = strict 2% background cutoff. All statistics calibration only.
    bg=c[~y]; center=np.median(bg,axis=0)
    scale=np.array([cut(bg[:,j],.02) for j in range(bg.shape[1])])-center
    fallback=np.maximum(bg.std(axis=0),1e-6)
    scale=np.where(scale>1e-6,scale,fallback)
    return (c-center)/scale,(h-center)/scale,center,scale

def soft(x,inds,method):
    z=x[:,inds]
    if method=='mean':return z.mean(1)
    if method=='median':return np.median(z,axis=1)
    if method=='min':return z.min(1)
    if method=='max':return z.max(1)
    if method=='depth50':
        req(inds[0]==0 and len(inds)>=3,'Bad weighted config')
        return .5*z[:,0]+.5*z[:,1:].mean(1)
    raise ValueError(method)

def settings():
    for key,inds in COMBOS.items():
        for method in ('mean','min','max')+ (('median','depth50') if len(inds)>=3 and inds[0]==0 else ()):
            yield key,inds,method

def metrics(y,p,g):
    tp=int((y&p).sum());fn=int((y&~p).sum());fp=int((~y&p).sum());tn=int((~y&~p).sum())
    dr=[p[g==k].mean() for k in np.unique(g[y])];bg=[p[g==k].mean() for k in np.unique(g[~y])]
    pd_=tp/(tp+fn);pfa=fp/(fp+tn)
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,PD=pd_,PFA=pfa,BA=(pd_+1-pfa)/2,
                macro_PD=float(np.mean(dr)),worst_PD=float(min(dr)),worst_PFA=float(max(bg)),
                pd_ok=pd_>=.99,pooled_ok=pfa<=.05,worst_ok=max(bg)<=.10,
                all_ok=pd_>=.99 and pfa<=.05 and max(bg)<=.10)

def evaluate_fold(c,h,yc,gc):
    """Returns scores/decisions with no held labels or groups as inputs."""
    cn,hn,center,scale=transform(c,h,yc)
    out={}; norm=[]
    for j,n in enumerate(NAMES):norm.append(dict(component=n,center=float(center[j]),scale=float(scale[j])))
    for pol,(limit,cap) in POLICIES.items():
        thresholds=np.array([calibrate(c[:,j],yc,gc,limit,cap) for j in range(len(NAMES))])
        for j,n in enumerate(NAMES):
            out[(n,pol)]=(c[:,j]>thresholds[j],h[:,j]>thresholds[j],h[:,j],float(thresholds[j]))
        # Hard voting retains individual component thresholds unchanged.
        cv=c>thresholds;hv=h>thresholds
        for key,inds in COMBOS.items():
            counts_c=cv[:,inds].sum(1);counts_h=hv[:,inds].sum(1)
            rules={'OR':1,'AND':len(inds)}
            if len(inds)>=3:rules['majority']=len(inds)//2+1
            for rule,n in rules.items():out[(key+'_'+rule,pol)]=(counts_c>=n,counts_h>=n,counts_h.astype(float),float(n-1))
        # Recalibrate the fused continuous score; no held-derived statistics.
        for key,inds,method in settings():
            cs=soft(cn,inds,method);hs=soft(hn,inds,method);t=calibrate(cs,yc,gc,limit,cap)
            out[(key+'_'+method,pol)]=(cs>t,hs>t,hs,t)
    return out,norm

def self_test():
    req(cut([2.,2.,1.],.2)==2.,'Tie rule')
    rng=np.random.default_rng(42);yc=np.tile([False,True],50);gc=np.repeat(['a','b','c','d'],25)
    c=rng.normal(size=(100,4))+yc[:,None]*3;h=rng.normal(size=(30,4))
    a,n=evaluate_fold(c,h,yc,gc);b,n2=evaluate_fold(c,h*100+1000,yc,gc)
    req(n==n2 and all(v[3]==b[k][3] and np.array_equal(v[0],b[k][0]) for k,v in a.items()),'Held score leakage')
    for p in POLICIES:
        q=lambda name:a[name,p][1]
        req(np.array_equal(q('DFS_OR'),q(NAMES[0])|q(NAMES[1])|q(NAMES[2])),'OR parity')
        req(np.array_equal(q('DFS_AND'),q(NAMES[0])&q(NAMES[1])&q(NAMES[2])),'AND parity')
        req(np.array_equal(q('DFS_majority'),np.stack([q(n) for n in NAMES[:3]]).sum(0)>=2),'Majority parity')
    cn,hn,_,_=transform(c,h,yc);cn2,hn2,_,_=transform(c*3+5,h*3+5,yc)
    req(np.allclose(cn,cn2) and np.allclose(hn,hn2),'Affine normalization parity')
    print('Ensemble checks (ties, voting, affine normalization, held isolation): PASS')

def load():
    import torch
    proto=json.loads((SRC/'protocol.json').read_text())
    req(all(digest(ROOT/p)==v for p,v in proto['hashes'].items()),'Source provenance changed')
    files=[Path(__file__).resolve(),SRC/'protocol.json',SRC/'outer_decisions.csv',SRC/'logits.csv',SRC/'metrics.csv',SRC/'fold_metrics.csv',ROOT/'data/manifest.csv',*(ROOT/p for p in proto['hashes'])]
    d=pd.read_csv(SRC/'outer_decisions.csv').sort_values('filename').reset_index(drop=True)
    meta=pd.read_csv(ROOT/'data/manifest.csv');tr=meta[meta.partition.eq('train')][['filename','label','group']].sort_values('filename').reset_index(drop=True)
    req(d.filename.is_unique and len(d)==3844 and d[['filename','label','group']].equals(tr),'Training IDs mismatch')
    req(d.label.value_counts().to_dict()=={'drone':3144,'background':700},'Class counts')
    req(set(d.outer_fold)==set(range(1,6)) and d.groupby('group').outer_fold.nunique().max()==1 and d.groupby('group').label.nunique().max()==1,'Group isolation')
    req(not set(d.group)&set(meta.loc[~meta.partition.eq('train'),'group']),'Partition group leakage')
    z=pd.read_csv(SRC/'logits.csv');y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int)
    fm=pd.read_csv(SRC/'fold_metrics.csv');blocks={}
    for k in range(1,6):
        ca=f==k%5+1;he=f==k;fi=~(ca|he)
        req(all(len(np.unique(y[m]))==2 for m in (ca,he,fi)),'Missing class')
        req(not(set(g[ca])&set(g[he]) or set(g[fi])&set(g[ca]) or set(g[fi])&set(g[he])),'Group overlap')
        c=[];h=[]
        for n in NAMES:
            path=(SRC if n=='MelFilteredACF' else ARCH)/f'{n}_fold_{k}.pt';files.append(path)
            ck=torch.load(path,map_location='cpu',weights_only=True)
            req(ck['name']==n and ck['held_fold']==k and ck['cal_fold']==k%5+1,'Checkpoint identity')
            arr=[]
            for role,mask,field in [('calibration',ca,'cal_logits'),('held',he,'held_logits')]:
                q=z[(z.model==n)&(z.outer_fold==k)&(z.role==role)].set_index('filename')
                req(q.index.is_unique and set(q.index)==set(d.filename[mask]),'Logit IDs')
                q=q.loc[d.filename[mask]];v=ck[field].numpy().astype(float)
                req(np.array_equal(q.label.to_numpy(),d.label[mask].to_numpy()) and np.array_equal(q.group.to_numpy(),g[mask]),'Logit metadata')
                req(v.shape==(mask.sum(),) and np.isfinite(v).all() and np.array_equal(q.logit.to_numpy().astype(np.float32),v.astype(np.float32)),'Checkpoint/CSV logit parity')
                arr.append(v)
            c.append(arr[0]);h.append(arr[1])
            for pol in ('cal4','cal2','group4'):
                t=calibrate(arr[0],y[ca],g[ca],*POLICIES[pol]);r=fm[(fm.model==n)&(fm.outer_fold==k)&(fm.policy==pol)]
                req(len(r)==1 and np.isclose(t,r.threshold.iloc[0],atol=1e-6,rtol=0),'Historical threshold parity')
                req(np.array_equal(arr[1]>t,d.loc[he,n+':'+pol].to_numpy(dtype=bool)),'Historical decision parity')
        blocks[k]=(np.stack(c,1),np.stack(h,1))
    print('Training IDs, group isolation, checkpoint logits and prior operating-point parity: PASS')
    return d,y,g,f,blocks,{str(p.relative_to(ROOT)):digest(p) for p in set(files)}

def run(d,y,g,f,blocks):
    decisions={};foldrows=[];normrows=[]
    for k,(c,h) in blocks.items():
        ca=f==k%5+1;he=f==k
        outputs,norm=evaluate_fold(c,h,y[ca],g[ca]);normrows.extend(dict(outer_fold=k,**r) for r in norm)
        for (name,pol),(cp,hp,hs,t) in outputs.items():
            decisions.setdefault((name,pol),np.zeros(len(y),bool))[he]=hp
            foldrows.append(dict(model=name,policy=pol,outer_fold=k,cal_fold=k%5+1,threshold=t,
                cal_PD=float(cp[y[ca]].mean()),cal_PFA=float(cp[~y[ca]].mean()),cal_worst_PFA=max(cp[g[ca]==i].mean() for i in np.unique(g[ca][~y[ca]])),
                pAUC=roc_auc_score(y[he],hs,max_fpr=.05),**metrics(y[he],hp,g[he])))
    ff=pd.DataFrame(foldrows);rows=[];groups=[];pairs=[]
    for (name,pol),p in decisions.items():
        m=metrics(y,p,g);q=ff[(ff.model==name)&(ff.policy==pol)]
        rows.append(dict(model=name,policy=pol,**m,mean_pAUC=q.pAUC.mean(),cal_PFA_max=q.cal_PFA.max()))
        for k in np.unique(g):
            mask=g==k;groups.append(dict(model=name,policy=pol,group=k,label=d.label[mask].iloc[0],clips=int(mask.sum()),rate=float(p[mask].mean())))
        for ref in ('Depth4','MelFilteredACF','K3x3_seed2'):
            v=decisions[ref,pol];pairs.append(dict(model=name,policy=pol,reference=ref,recovered_FN=int((y&~v&p).sum()),lost_TP=int((y&v&~p).sum()),new_FP=int((~y&~v&p).sum()),removed_FP=int((~y&v&~p).sum())))
    return pd.DataFrame(rows),pd.DataFrame(groups),pd.DataFrame(pairs),ff,pd.DataFrame(normrows),decisions

def plots(m,g,p,decisions,y,show):
    # Fixed representative subset, no best-point selection for the figures.
    names=[*NAMES,'DF_mean','DF_min','DF_max','DFS_majority','DFS_mean','DFS_depth50','DFSK_mean']
    q=m[(m.policy=='cal2')&m.model.isin(names)].set_index('model').loc[names].reset_index()
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for j,r in enumerate(q.itertuples(),1):
        for a,x in zip(ax,(r.PFA,r.worst_PFA)):
            a.scatter(x*100,r.PD*100,label=f'{j}: {r.model}');a.annotate(str(j),(x*100,r.PD*100),xytext=(4,4),textcoords='offset points')
    for a,l,lab in zip(ax,(5,10),('Pooled PFA [%]','Worst group PFA [%]')):
        a.axvline(l,c='k',ls='--');a.axhline(99,c='k',ls=':');a.set(xlabel=lab,ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('Fixed cal2 ensemble controls — exploratory');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    names=['Depth4','MelFilteredACF','K3x3_seed2','DF_mean','DFS_majority','DFS_mean','DFS_depth50']
    fig,ax=plt.subplots(2,1,figsize=(14,7),layout='constrained')
    for a,label in zip(ax,('drone','background')):
        v=g[(g.policy=='cal2')&(g.label==label)&g.model.isin(names)].pivot(index='group',columns='model',values='rate').reindex(columns=names);v.index=[i.split('_')[-1] for i in v.index];v.mul(100).plot.bar(ax=a);a.set(title=label,ylabel='Rate [%]',xlabel='Group');a.tick_params(axis='x',rotation=0);a.legend(ncol=3,fontsize=8)
        if label=='background':a.axhline(10,c='k',ls=':');a.axhline(5,c='k',ls='--')
    fig.savefig(OUT/'02_group_rates.png',dpi=150)
    v=p[(p.policy=='cal2')&(p.reference=='Depth4')&p.model.isin(names[1:])].set_index('model').loc[names[1:]]
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');v[['recovered_FN','lost_TP']].plot.barh(ax=ax[0]);v[['removed_FP','new_FP']].plot.barh(ax=ax[1]);fig.suptitle('Paired changes versus Depth4 — cal2');fig.savefig(OUT/'03_paired.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    z=np.stack([decisions[n,'cal2'] for n in NAMES],1)
    for a,mask,title in zip(ax,(y,~y),('Drone clips','Background clips')):
        counts=z[mask].sum(1);a.bar(range(5),np.bincount(counts,minlength=5));a.set(title=title,xlabel='Number of CNNs voting drone',ylabel='Clips',xticks=range(5))
    fig.savefig(OUT/'04_vote_overlap.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();start=time.perf_counter();self_test()
    if args.self_test:return
    req(not OUT.exists(),f'Output already exists: {OUT}. Preserve or rename it before rerunning.')
    d,y,g,f,blocks,hashes=load();m,gg,p,ff,norm,decisions=run(d,y,g,f,blocks)
    req(all(digest(ROOT/p)==v for p,v in hashes.items()),'Input changed')
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'protocol.json').write_text(json.dumps(dict(hashes=hashes,components=NAMES,combinations=COMBOS,policies=POLICIES,scope='post-test extension, fixed exploratory controls, no refit or selection, calibration fold only'),indent=2))
    for name,tab in [('metrics',m),('group_rates',gg),('paired_changes',p),('fold_metrics',ff),('normalization',norm)]:tab.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d[['filename','label','group','outer_fold']],pd.DataFrame({f'{n}:{p}':v for (n,p),v in decisions.items()})],axis=1).to_csv(OUT/'outer_decisions.csv',index=False)
    cols=['model','policy','PD','PFA','FN','FP','worst_PD','worst_PFA','mean_pAUC','all_ok']
    show=['Depth4','MelFilteredACF','K3x3_seed2','K7x3','DF_OR','DF_AND','DF_mean','DF_min','DF_max','DFS_majority','DFS_mean','DFS_depth50','DFSK_mean']
    print('\nFIXED CAL2 COMPARISON\n'+m[(m.policy=='cal2')&m.model.isin(show)][cols].round(4).to_string(index=False))
    print('\nALL THREE TARGETS MET (descriptive; not a selection)\n'+m[m.all_ok][cols].round(4).to_string(index=False))
    feasible=m[m.pooled_ok&m.worst_ok].sort_values(['PD','worst_PD','PFA'],ascending=[False,False,True]);print('\nTOP 12 FALSE-ALARM-FEASIBLE POINTS (descriptive only)\n'+feasible.head(12)[cols].round(4).to_string(index=False))
    print('\nPAIRED VS DEPTH4 CAL2\n'+p[(p.policy=='cal2')&(p.reference=='Depth4')&p.model.isin(show)].drop(columns=['reference','policy']).to_string(index=False))
    print('\nB01 / B02 / D14 (CAL2)\n'+gg[(gg.policy=='cal2')&gg.model.isin(show)&gg.group.isin(['background_block_01','background_block_02','drone_interval_14'])].pivot(index='model',columns='group',values='rate').round(4).to_string())
    print(f'\nSaved {OUT}; {len(m)} fixed operating points; elapsed {time.perf_counter()-start:.1f}s. No audio, refit, validation/test features or final model selection.')
    plots(m,gg,p,decisions,y,not args.no_show)

if __name__=='__main__':main()
