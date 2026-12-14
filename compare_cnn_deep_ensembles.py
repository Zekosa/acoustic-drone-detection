"""CNN Step 8: fixed deep ensembles from saved training-fold checkpoints.
No training, audio extraction, validation/test access or held-label tuning.
Run from project root: python compare_cnn_deep_ensembles.py [--no-show]
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import compare_cnn_ensembles as en
import check_cnn_seed_stability as seed

ROOT=en.ROOT
SRC=seed.OUT
OUT=ROOT/'results/ml_cnn_deep_ensembles'
REPS=tuple(seed.OFFSETS)
NAMES=tuple(seed.NAMES)
SHORT=('D','F','S')
PARAMS=(23665,28641,14257)
POLICIES=en.POLICIES.copy()
req=en.req

# Every candidate fixed before reading scores. Indices: replica, architecture.
# Full 3-seed family; fresh-only and leave-one-seed-out matched controls.
SPECS={}
def add(name,reps,arch,within,across):
    SPECS[name]=(tuple(reps),tuple(arch),within,across)
for j,key in enumerate(SHORT):
    for method in ('mean','median','vote'):
        add(key+'3_'+method,range(3),(j,),method,'mean')
for key,arch in [('DS',(0,2)),('DFS',(0,1,2))]:
    for method in ('mean','max','median'):
        add(key+'3_mean_'+method,range(3),arch,'mean',method)
    add(key+'3_median_max',range(3),arch,'median','max')
    add(key+'3_vote',range(3),arch,'vote','vote')
# Same topology, two replicas only; no selection among pairs.
for key,reps in [('fresh',(1,2)),('omit_repeat1',(0,2)),('omit_repeat2',(0,1))]:
    add('D2_'+key,reps,(0,),'mean','mean')
    add('DS2_'+key,reps,(0,2),'mean','max')
    add('DFS2_'+key,reps,(0,1,2),'mean','max')
    add('DFS2_mean_'+key,reps,(0,1,2),'mean','mean')

def aggregate(x,method,axis):
    if method=='mean':return x.mean(axis=axis)
    if method=='median':return np.median(x,axis=axis)
    if method=='max':return x.max(axis=axis)
    raise ValueError(method)

def evaluate(c,h,yc,gc):
    """c,h shape (clips,3 seeds,3 architectures); no held labels/groups."""
    req(c.shape[1:]==h.shape[1:]==(3,3),'Score shape')
    cn,hn,center,scale=en.transform(c.reshape(-1,9),h.reshape(-1,9),yc)
    cn=cn.reshape(c.shape);hn=hn.reshape(h.shape)
    out={};components=[]
    for policy,(limit,cap) in POLICIES.items():
        ts=np.array([en.calibrate(c[:,i,j],yc,gc,limit,cap) for i in range(3) for j in range(3)]).reshape(3,3)
        for i in range(3):
            for j in range(3):
                components.append(dict(policy=policy,replicate=REPS[i],architecture=NAMES[j],center=center.reshape(3,3)[i,j],scale=scale.reshape(3,3)[i,j],component_threshold=ts[i,j]))
        cv=c>ts;hv=h>ts
        for name,(reps,arch,within,across) in SPECS.items():
            def sub(x):return x[:,reps,:][:,:,arch]
            if within=='vote':
                # Majority over seeds per architecture; then strict majority of architectures.
                # Two-architecture majority is unanimity. Fixed votes, not retuned.
                cs=(sub(cv).sum(1)>=len(reps)//2+1).sum(1).astype(float)
                hs=(sub(hv).sum(1)>=len(reps)//2+1).sum(1).astype(float)
                t=float(len(arch)//2)
            else:
                cs=aggregate(aggregate(sub(cn),within,1),across,1)
                hs=aggregate(aggregate(sub(hn),within,1),across,1)
                t=en.calibrate(cs,yc,gc,limit,cap)
            out[name,policy]=(cs>t,hs>t,hs,t)
    return out,components

def load():
    import torch
    d,y,g,f,original,hashes=en.load()
    proto=json.loads((SRC/'protocol.json').read_text())
    req(all(en.digest(ROOT/p)==v for p,v in proto['hashes'].items()),'Seed source provenance changed')
    req(proto['offsets']==seed.OFFSETS and proto['seed_base']==seed.SEED_BASE and proto['base_seed']==seed.b.SEED,'Seed protocol mismatch')
    hashes.update(proto['hashes'])
    for p in (Path(__file__).resolve(),SRC/'protocol.json',SRC/'outer_decisions.csv',SRC/'metrics.csv',SRC/'fold_metrics.csv'):
        hashes[str(p.relative_to(ROOT))]=en.digest(p)
    old=pd.read_csv(SRC/'outer_decisions.csv').sort_values('filename').reset_index(drop=True)
    req(old[['filename','label','group','outer_fold']].equals(d[['filename','label','group','outer_fold']]),'Seed decisions ID mismatch')
    hist=pd.read_csv(SRC/'fold_metrics.csv')
    blocks={}
    for k in range(1,6):
        ca=f==k%5+1;he=f==k;fi=~(ca|he)
        req(not(set(g[ca])&set(g[he]) or set(g[fi])&set(g[ca]) or set(g[fi])&set(g[he])),'Group overlap')
        c0,h0=original[k];cc=[c0[:,:3]];hh=[h0[:,:3]]
        for rep in REPS[1:]:
            c=[];h=[]
            for name in NAMES:
                path=SRC/f'{rep}_{name}_fold_{k}.pt'
                hashes[str(path.relative_to(ROOT))]=en.digest(path)
                ck=torch.load(path,map_location='cpu',weights_only=True)
                req(ck['name']==name and ck['replicate']==rep and ck['held_fold']==k and ck['cal_fold']==k%5+1 and ck['seed']==seed.seed_for(rep,name,k),'Checkpoint identity')
                cs=ck['cal_logits'].numpy().astype(float);hs=ck['held_logits'].numpy().astype(float)
                req(cs.shape==(ca.sum(),) and hs.shape==(he.sum(),) and np.isfinite(cs).all() and np.isfinite(hs).all(),'Invalid logits')
                c.append(cs);h.append(hs)
            cc.append(np.stack(c,1));hh.append(np.stack(h,1))
        c=np.stack(cc,1);h=np.stack(hh,1)
        # Verify stored decisions AND threshold values for all seven prior points per replica.
        for i,rep in enumerate(REPS):
            out,_,_=seed.predict(c[:,i,:],h[:,i,:],y[ca],g[ca])
            for (name,policy),(cp,hp,_,t) in out.items():
                req(np.array_equal(hp,old.loc[he,f'{rep}:{name}:{policy}'].to_numpy(bool)),'Historical seed decision mismatch')
                q=hist[(hist.replicate==rep)&(hist.model==name)&(hist.policy==policy)&(hist.outer_fold==k)]
                req(len(q)==1 and np.isclose(t,q.threshold.iloc[0],rtol=0,atol=1e-8),'Historical seed threshold mismatch')
                req(np.isclose(cp[~y[ca]].mean(),q.cal_PFA.iloc[0]),'Historical calibration mismatch')
        blocks[k]=(c,h)
    print('All 45 component checkpoints, historical seed thresholds and decisions: PASS',flush=True)
    refs={col:old[col].to_numpy(bool) for col in old.columns if ':' in col}
    return d,y,g,f,blocks,refs,hashes

def run(d,y,g,f,blocks,refs):
    decisions={};foldrows=[];normrows=[]
    for k,(c,h) in blocks.items():
        ca=f==k%5+1;he=f==k
        outputs,comps=evaluate(c,h,y[ca],g[ca]);normrows.extend(dict(outer_fold=k,**r) for r in comps)
        for (name,pol),(cp,hp,hs,t) in outputs.items():
            decisions.setdefault((name,pol),np.zeros(len(y),bool))[he]=hp
            foldrows.append(dict(model=name,policy=pol,outer_fold=k,cal_fold=k%5+1,threshold=t,cal_PD=cp[y[ca]].mean(),cal_PFA=cp[~y[ca]].mean(),cal_worst_PFA=max(cp[g[ca]==q].mean() for q in np.unique(g[ca][~y[ca]])),pAUC=roc_auc_score(y[he],hs,max_fpr=.05),**en.metrics(y[he],hp,g[he])))
    ff=pd.DataFrame(foldrows);rows=[];groups=[];pairs=[]
    for (name,pol),p in decisions.items():
        reps,arch,within,across=SPECS[name];q=ff[(ff.model==name)&(ff.policy==pol)]
        rows.append(dict(model=name,policy=pol,networks=len(reps)*len(arch),parameters=len(reps)*sum(PARAMS[j] for j in arch),mean_pAUC=q.pAUC.mean(),**en.metrics(y,p,g)))
        for group in np.unique(g):
            mask=g==group;groups.append(dict(model=name,policy=pol,group=group,label=d.label[mask].iloc[0],clips=int(mask.sum()),rate=p[mask].mean()))
        for ref,v in refs.items():
            if ref not in ('original:Depth4:cal2','original:DFS_max:group2','original:DFS_max:cal1'):continue
            pairs.append(dict(model=name,policy=pol,reference=ref,recovered_FN=int((y&~v&p).sum()),lost_TP=int((y&v&~p).sum()),new_FP=int((~y&~v&p).sum()),removed_FP=int((~y&v&~p).sum())))
    return pd.DataFrame(rows),pd.DataFrame(groups),pd.DataFrame(pairs),ff,pd.DataFrame(normrows),decisions

def self_test():
    rng=np.random.default_rng(42);yc=np.tile([False,True],60);gc=np.repeat(['a','b','c','d'],30)
    c=rng.normal(size=(120,3,3))+yc[:,None,None]*3;h=rng.normal(size=(40,3,3))
    a,n=evaluate(c,h,yc,gc);b,n2=evaluate(c,h*100+1000,yc,gc)
    req(n==n2 and all(v[3]==b[k][3] and np.array_equal(v[0],b[k][0]) for k,v in a.items()),'Held leakage')
    scale=rng.uniform(.2,3,(3,3));offset=rng.normal(size=(3,3));v,_=evaluate(c*scale+offset,h*scale+offset,yc,gc)
    req(all(np.array_equal(a[k][1],v[k][1]) for k in a),'Affine invariance')
    # Seed means for fresh pair must not depend on original scores.
    c2=c.copy();h2=h.copy();c2[:,0]+=1000;h2[:,0]-=1000
    v,_=evaluate(c2,h2,yc,gc)
    req(all(np.array_equal(a[k][1],v[k][1]) and a[k][3]==v[k][3] for k in a if k[0].endswith('fresh')),'Fresh-only contamination')
    for p,(lim,cap) in POLICIES.items():
        ts=np.array([en.calibrate(c[:,i,0],yc,gc,lim,cap) for i in range(3)])
        req(np.array_equal(a['D3_vote',p][1],(h[:,:,0]>ts).sum(1)>=2),'Majority rule')
    req(en.cut([2.,2.,1.],.2)==2.,'Strict ties')
    print('Deep ensemble checks (ties, voting, affine normalization, held isolation, fresh-only isolation): PASS',flush=True)

PLOT_NAMES=['D3_mean','D3_median','D3_vote','F3_mean','S3_mean','DS3_mean_max','DFS3_mean_mean','DFS3_mean_max','DFS3_median_max','DFS3_vote','D2_fresh','DFS2_fresh']
def plots(m,gg,refs,y,g,show):
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    q=m[m.model.isin(PLOT_NAMES)&m.policy.isin(['cal2','group2','cal1'])]
    for i,name in enumerate(PLOT_NAMES):
        for policy,marker in [('cal2','o'),('group2','s'),('cal1','^')]:
            r=q[(q.model==name)&(q.policy==policy)].iloc[0]
            for z,col in zip(ax,('PFA','worst_PFA')):z.scatter(r[col]*100,r.PD*100,marker=marker,color=f'C{i%10}',label=f'{name}' if policy=='cal2' else None);z.annotate(str(i+1),(r[col]*100,r.PD*100),fontsize=8,xytext=(3,3),textcoords='offset points')
    for z,col,target in zip(ax,('Pooled PFA','Worst group PFA'),(5,10)):
        z.axvline(target,c='k',ls='--');z.axhline(99,c='k',ls=':');z.set(xlabel=col+' [%]',ylabel='PD [%]');z.grid(alpha=.2)
    ax[1].legend(fontsize=7);fig.suptitle('Fixed deep ensemble controls: cal2 circle, group2 square, cal1 triangle');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    names=['D3_mean','F3_mean','S3_mean','DS3_mean_max','DFS3_mean_max','DFS3_vote','DFS2_fresh']
    fig,ax=plt.subplots(2,1,figsize=(15,8),layout='constrained')
    for z,label in zip(ax,('drone','background')):
        v=gg[(gg.policy=='group2')&(gg.label==label)&gg.model.isin(names)].pivot(index='group',columns='model',values='rate').reindex(columns=names);v.index=[i.split('_')[-1] for i in v.index];v.mul(100).plot.bar(ax=z);z.set(title=label,ylabel='Rate [%]');z.tick_params(axis='x',rotation=0);z.legend(fontsize=8,ncol=4)
        if label=='background':z.axhline(10,c='k',ls='--')
    fig.savefig(OUT/'02_group_rates.png',dpi=150)
    names=['DFS3_mean_max','DFS2_fresh','DFS2_omit_repeat1','DFS2_omit_repeat2']
    fig,ax=plt.subplots(1,3,figsize=(14,5),layout='constrained')
    for z,group in zip(ax,('background_block_01','background_block_02','drone_interval_14')):
        q=gg[(gg.group==group)&gg.model.isin(names)&gg.policy.isin(['cal1','cal2','group2'])].pivot(index='model',columns='policy',values='rate').reindex(names);q.mul(100).plot.bar(ax=z);z.set(title=group,ylabel='Rate [%]');z.tick_params(axis='x',rotation=30)
        if group.startswith('background'):z.axhline(10,c='k',ls='--')
    fig.savefig(OUT/'03_seed_subset_controls.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();start=time.perf_counter();self_test()
    if args.self_test:return
    req(not OUT.exists(),f'Output already exists: {OUT}; preserve or rename it before rerunning')
    d,y,g,f,blocks,refs,hashes=load();m,gg,p,ff,norm,dec=run(d,y,g,f,blocks,refs)
    req(all(en.digest(ROOT/path)==v for path,v in hashes.items()),'Input changed')
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'protocol.json').write_text(json.dumps(dict(hashes=hashes,replicates=REPS,architectures=NAMES,specs=SPECS,policies=POLICIES,scope='post-test extension; fixed exploratory training-only deep ensembles, no selection'),indent=2))
    for name,tab in [('metrics',m),('group_rates',gg),('paired_changes',p),('fold_metrics',ff),('normalization',norm)]:tab.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d[['filename','label','group','outer_fold']],pd.DataFrame({':'.join(k):v for k,v in dec.items()})],axis=1).to_csv(OUT/'outer_decisions.csv',index=False)
    cols=['model','policy','networks','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','mean_pAUC','all_ok']
    print('\nMATCHED CAL2\n'+m[m.policy=='cal2'][cols].round(4).to_string(index=False))
    print('\nALL THREE TARGETS MET (exploratory, no selection)\n'+m[m.all_ok][cols].round(4).to_string(index=False))
    print('\nMATCHED SEED SUBSET CONTROLS (group2)\n'+m[(m.policy=='group2')&m.model.str.startswith(('D2_','DFS2_','DS2_','DFS3_','DS3_','D3_'))][cols].round(4).to_string(index=False))
    print('\nB01 / B02 / D14 (group2)\n'+gg[(gg.policy=='group2')&gg.group.isin(['background_block_01','background_block_02','drone_interval_14'])].pivot(index='model',columns='group',values='rate').round(4).to_string())
    print('\nPAIRED VS ORIGINAL DFS_MAX GROUP2 (matched group2 policy)\n'+p[(p.reference=='original:DFS_max:group2')&(p.policy=='group2')].drop(columns=['reference','policy']).to_string(index=False))
    print(f'\nSaved {OUT}; {len(m)} fixed operating points; elapsed {time.perf_counter()-start:.1f}s. No audio, retraining, validation/test access or selection.')
    plots(m,gg,refs,y,g,not args.no_show)

if __name__=='__main__':main()
