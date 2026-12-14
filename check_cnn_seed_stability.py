"""CNN seed sensitivity: fixed architectures/policies, ITU training partition only.
Original run + two fresh seed schedules. No holdout selection or final refit.
Run from project root: python check_cnn_seed_stability.py [--resume] [--no-show]
"""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
import torch
import train_cnn_baseline as b
import optimize_cnn_architecture as a
import compare_cnn_representations as r
import compare_cnn_dual_representations as dual
import compare_cnn_ensembles as en

ROOT=b.ROOT
OUT=ROOT/'results/ml_cnn_seed_stability'
NAMES=en.NAMES[:3]
OFFSETS={'original':0,'repeat1':2000,'repeat2':3000}
# Keep S's original offset (1000); D/F's original offset is zero.
SEED_BASE={'Depth4':0,'MelFilteredACF':0,'K3x3_seed2':1000}
# Fixed shortlist before retraining. No model or seed chosen here.
POINTS=[('Depth4','cal2'),('MelFilteredACF','cal2'),('K3x3_seed2','cal2'),
        ('DFS_max','group2'),('DFS_max','cal1'),('DS_max','group4'),
        ('DFS_majority','group2')]
req=en.req


def seed_for(rep,name,k):
    return b.SEED+k+SEED_BASE[name]+OFFSETS[rep]


def predict(c,h,yc,gc):
    """Held scores only; no held labels or groups are accepted."""
    cn,hn,center,scale=en.transform(c,h,yc)
    out={}
    for name,policy in POINTS:
        limit,cap=en.POLICIES[policy]
        if name in NAMES:
            j=NAMES.index(name);cs,hs=c[:,j],h[:,j]
            t=en.calibrate(cs,yc,gc,limit,cap)
        elif name=='DFS_majority':
            ts=np.array([en.calibrate(c[:,j],yc,gc,limit,cap) for j in range(3)])
            cs=(c>ts).sum(1);hs=(h>ts).sum(1);t=1.0
        else:
            inds=(0,2) if name=='DS_max' else (0,1,2)
            cs=en.soft(cn,inds,'max');hs=en.soft(hn,inds,'max')
            t=en.calibrate(cs,yc,gc,limit,cap)
        out[name,policy]=(cs>t,hs>t,hs,t)
    return out,center,scale


def fit_one(X,y,g,fi,ca,he,name,seed,epochs=b.EPOCHS,verbose=True):
    dev=torch.device('cpu')
    if name=='MelFilteredACF':
        m,stats,cs,hs,h=dual.fit(X,y,g,fi,ca,he,dual.SETTINGS[name],dev,seed,epochs,verbose)
    else:
        m,c,sd,cs,hs,h=a.fit(X['mel'],y,g,fi,ca,he,a.SETTINGS[name],dev,seed,epochs,verbose)
        stats={'mel':[c,sd]}
    return m,stats,cs,hs,h


def infer(X,mask,name,stats,state):
    if name=='MelFilteredACF':
        reps=dual.SETTINGS[name];m=dual.network(reps);x=dual.tensor(X,reps,mask,stats)
    else:
        m=a.network(a.SETTINGS[name]);x=r.tensor(X['mel'],mask,*stats['mel'])
    m.load_state_dict(state)
    return b.score(m,x,torch.device('cpu'))


def self_test():
    rng=np.random.default_rng(42);yc=np.tile([False,True],50);gc=np.repeat(['a','b','c','d'],25)
    c=rng.normal(size=(100,4))+yc[:,None]*3;h=rng.normal(size=(30,4))
    expected,_=en.evaluate_fold(c,h,yc,gc)
    actual,center,scale=predict(c[:,:3],h[:,:3],yc,gc)
    changed,cc,ss=predict(c[:,:3],h[:,:3]*30+99,yc,gc)
    req(np.array_equal(center,cc) and np.array_equal(scale,ss),'Held normalization leakage')
    for k,v in actual.items():
        q=expected[k];req(all(np.array_equal(x,z) for x,z in zip(v,q)),'Original fusion parity')
        req(np.array_equal(v[0],changed[k][0]) and v[3]==changed[k][3],'Held calibration leakage')
    f=np.repeat([1,2,3],4);y=np.tile([False,True],6);g=np.array([f'{k}_{int(v)}' for k,v in zip(f,y)])
    X={k:rng.normal(size=(12,b.M,b.FRAMES)).astype(np.float32) for k in ('mel','filtered')}
    for name in ('Depth4','MelFilteredACF','K3x3_seed2'):
        seed=seed_for('repeat1',name,1)
        m,s,cs,hs,_=fit_one(X,y,g,f==1,f==2,f==3,name,seed,1,False)
        req(np.allclose(hs,infer(X,f==3,name,s,m.state_dict()),atol=1e-6),'Inference parity')
        # Same seed, altered held data/labels: fit weights and calibration logits unchanged.
        X2={k:v.copy() for k,v in X.items()}
        for v in X2.values():v[f==3]+=100
        y2=y.copy();y2[f==3]=~y2[f==3]
        m2,s2,cs2,_,_=fit_one(X2,y2,g,f==1,f==2,f==3,name,seed,1,False)
        req(s==s2 and np.array_equal(cs,cs2) and all(torch.equal(v,m2.state_dict()[k]) for k,v in m.state_dict().items()),'Held leakage or same-seed instability')
    req(en.cut([2.,2.,1.],.2)==2.,'Strict ties')
    print('Seed checks (fusion parity, strict ties, fit/inference, same-seed and held isolation): PASS',flush=True)


def summarize(d,y,g,f,allblocks):
    rows=[];fr=[];gr=[];norms=[];decisions={}
    for rep,blocks in allblocks.items():
        for k,(c,h) in blocks.items():
            ca=f==k%5+1;he=f==k
            out,center,scale=predict(c,h,y[ca],g[ca])
            for j,name in enumerate(NAMES):norms.append(dict(replicate=rep,outer_fold=k,component=name,center=center[j],scale=scale[j],seed=seed_for(rep,name,k)))
            for (name,pol),(cp,hp,hs,t) in out.items():
                decisions.setdefault((rep,name,pol),np.zeros(len(y),bool))[he]=hp
                fr.append(dict(replicate=rep,model=name,policy=pol,outer_fold=k,threshold=t,cal_PFA=cp[~y[ca]].mean(),cal_worst_PFA=max(cp[g[ca]==q].mean() for q in np.unique(g[ca][~y[ca]])),**en.metrics(y[he],hp,g[he])))
        for name,pol in POINTS:
            p=decisions[rep,name,pol];rows.append(dict(replicate=rep,model=name,policy=pol,**en.metrics(y,p,g)))
            for q in np.unique(g):
                mask=g==q;gr.append(dict(replicate=rep,model=name,policy=pol,group=q,label=d.label[mask].iloc[0],clips=int(mask.sum()),rate=p[mask].mean()))
    mm=pd.DataFrame(rows);st=[];pairs=[]
    for name,pol in POINTS:
        q=mm[(mm.model==name)&(mm.policy==pol)];p0=decisions['original',name,pol]
        for label,sub in [('all',q),('fresh',q[q.replicate!='original'])]:
            z=dict(model=name,policy=pol,scope=label,n=len(sub),passes=int(sub.all_ok.sum()))
            for col in ('PD','PFA','BA','worst_PD','worst_PFA'):
                z.update({col+'_mean':sub[col].mean(),col+'_min':sub[col].min(),col+'_max':sub[col].max()})
            st.append(z)
        for rep in allblocks:
            p=decisions[rep,name,pol]
            pairs.append(dict(replicate=rep,model=name,policy=pol,recovered_FN=int((y&~p0&p).sum()),lost_TP=int((y&p0&~p).sum()),new_FP=int((~y&~p0&p).sum()),removed_FP=int((~y&p0&~p).sum())))
    return mm,pd.DataFrame(fr),pd.DataFrame(gr),pd.DataFrame(norms),pd.DataFrame(st),pd.DataFrame(pairs),decisions


def plots(mm,gg,show):
    labels=[n+' / '+p for n,p in POINTS];x=np.arange(len(labels))
    fig,ax=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for z,col,target in zip(ax.ravel(),('PD','PFA','worst_PD','worst_PFA'),(99,5,None,10)):
        for i,rep in enumerate(OFFSETS):
            q=mm[mm.replicate==rep].set_index(['model','policy']).loc[POINTS];z.bar(x+(i-1)*.25,100*q[col],.25,label=rep)
        if target is not None:z.axhline(target,c='k',ls='--')
        z.set(title=col,ylabel='Rate [%]',xticks=x,xticklabels=labels);z.tick_params(axis='x',rotation=30);z.legend(fontsize=8)
    fig.savefig(OUT/'01_seed_rates.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for i,(name,pol) in enumerate(POINTS):
        q=mm[(mm.model==name)&(mm.policy==pol)].set_index('replicate').loc[list(OFFSETS)]
        for z,col,target in zip(ax,('PFA','worst_PFA'),(5,10)):
            z.plot(q[col]*100,q.PD*100,'-',alpha=.45,color=f'C{i}')
            for j,(rep,row) in enumerate(q.iterrows()):z.scatter(row[col]*100,row.PD*100,marker=('o','s','^')[j],color=f'C{i}',label=name+' / '+pol if j==0 else None)
    for z,col,target in zip(ax,('Pooled PFA','Worst group PFA'),(5,10)):
        z.axvline(target,c='k',ls='--');z.axhline(99,c='k',ls=':');z.set(xlabel=col+' [%]',ylabel='PD [%]');z.legend(fontsize=7)
    fig.suptitle('Original (circle), repeat1 (square), repeat2 (triangle)');fig.savefig(OUT/'02_seed_operating_points.png',dpi=150)
    q=gg[gg.group.isin(['background_block_01','background_block_02','drone_interval_14'])].copy();q['point']=q.model+' / '+q.policy
    fig,ax=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for z,(group,v) in zip(ax,q.groupby('group',sort=True)):
        v.pivot(index='point',columns='replicate',values='rate').reindex(labels).reindex(columns=list(OFFSETS)).mul(100).plot.bar(ax=z);z.set(title=group,ylabel='Rate [%]');z.tick_params(axis='x',rotation=55)
        if group.startswith('background'):z.axhline(10,c='k',ls='--')
    fig.savefig(OUT/'03_difficult_groups.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(False);self_test()
    if args.self_test:return
    start=time.perf_counter();cpu=time.process_time()
    d,y,g,f,original,hashes=en.load()
    prev=json.loads((en.OUT/'protocol.json').read_text());req(all(en.digest(ROOT/p)==v for p,v in prev['hashes'].items()),'Previous ensemble sources changed')
    for p in (Path(__file__).resolve(),en.OUT/'protocol.json',en.OUT/'metrics.csv',en.OUT/'outer_decisions.csv'):
        hashes[str(p.relative_to(ROOT))]=en.digest(p)
    hashes.update(prev['hashes'])
    proto=json.loads(json.dumps(dict(hashes=hashes,points=POINTS,offsets=OFFSETS,seed_base=SEED_BASE,base_seed=b.SEED,epochs=b.EPOCHS,batch=b.BATCH,threads=4,torch=str(torch.__version__),device='cpu',deterministic_algorithms=False,scope='post-test extension; training only; fixed seed sensitivity; no selection')))
    if OUT.exists():req(args.resume and json.loads((OUT/'protocol.json').read_text())==proto,'Use --resume with identical protocol')
    else:OUT.mkdir(parents=True);(OUT/'protocol.json').write_text(json.dumps(proto,indent=2))
    old=pd.read_csv(en.OUT/'outer_decisions.csv').sort_values('filename').reset_index(drop=True)
    req(old[['filename','label','group','outer_fold']].equals(d[['filename','label','group','outer_fold']]),'Prior ensemble IDs')
    for k,(c,h) in original.items():
        ca=f==k%5+1;he=f==k;out,_,_=predict(c[:,:3],h[:,:3],y[ca],g[ca])
        for (n,p),(_,hp,_,_) in out.items():req(np.array_equal(hp,old.loc[he,n+':'+p].to_numpy(bool)),'Prior ensemble decision mismatch')
    print('Historical ensemble parity: PASS',flush=True)
    audio,mel=b.load();prior_audio=pd.read_csv(dual.OUT/'outer_decisions.csv').sort_values('filename').reset_index(drop=True)
    req(audio.equals(prior_audio[audio.columns]) and audio[['filename','label','group','outer_fold']].equals(d[['filename','label','group','outer_fold']]),'Training waveform identity changed')
    X={'mel':mel,'filtered':np.empty_like(mel)}
    for i,row in enumerate(audio.itertuples()):
        raw=(b.AUDIO/row.filename).read_bytes();req(hashlib.sha256(raw).hexdigest()==row.audio_sha256,'Audio changed');fs,x=wavfile.read(io.BytesIO(raw));req(fs==b.FS and x.dtype==np.int16 and x.shape==(b.FS,),'Bad WAV')
        X['filtered'][i]=dual.acf(x.astype(np.float64)/32768,True)
        if (i+1)%400==0 or i+1==len(audio):print(f'Filtered ACF {i+1}/{len(audio)}',flush=True)
    allblocks={'original':{k:(c[:,:3],h[:,:3]) for k,(c,h) in original.items()}};timing=[]
    for rep in ('repeat1','repeat2'):
        allblocks[rep]={}
        for k in range(1,6):
            ca=f==k%5+1;he=f==k;fi=~(ca|he);c=[];h=[]
            for name in NAMES:
                seed=seed_for(rep,name,k);path=OUT/f'{rep}_{name}_fold_{k}.pt';t0=time.perf_counter();p0=time.process_time();print(f'{rep} | {name} | held {k}/5 | seed {seed}',flush=True)
                if path.exists():
                    ck=torch.load(path,map_location='cpu',weights_only=True);req(ck['name']==name and ck['replicate']==rep and ck['seed']==seed and ck['held_fold']==k and ck['cal_fold']==k%5+1,'Resume checkpoint identity')
                    stats=ck['stats'];cs,hs=ck['cal_logits'].numpy(),ck['held_logits'].numpy()
                    for mask,v in ((ca,cs),(he,hs)):req(np.allclose(v,infer(X,mask,name,stats,ck['state_dict']),atol=.002,rtol=.0001),'Resume inference mismatch')
                    print('  resumed verified fold',flush=True)
                else:
                    m,stats,cs,hs,hist=fit_one(X,y,g,fi,ca,he,name,seed)
                    ck=dict(name=name,replicate=rep,seed=seed,held_fold=k,cal_fold=k%5+1,stats=stats,state_dict=m.state_dict(),history=hist,cal_logits=torch.from_numpy(cs.copy()),held_logits=torch.from_numpy(hs.copy()),wall_seconds=time.perf_counter()-t0,process_CPU_seconds=time.process_time()-p0)
                    tmp=path.with_suffix('.tmp');torch.save(ck,tmp);tmp.replace(path)
                for rname,(center,scale) in stats.items():req(np.isclose(center,X[rname][fi].mean(dtype=np.float64),atol=1e-5) and np.isclose(scale,max(float(X[rname][fi].std(dtype=np.float64)),1e-6),atol=1e-5),'Fit normalization mismatch')
                req(cs.shape==(ca.sum(),) and hs.shape==(he.sum(),) and np.isfinite(cs).all() and np.isfinite(hs).all(),'Invalid logits')
                c.append(cs);h.append(hs);timing.append(dict(replicate=rep,model=name,outer_fold=k,seed=seed,wall_seconds=ck['wall_seconds'],process_CPU_seconds=ck['process_CPU_seconds']))
            allblocks[rep][k]=(np.stack(c,1).astype(float),np.stack(h,1).astype(float))
    mm,ff,gg,nn,ss,pp,dec=summarize(d,y,g,f,allblocks)
    req(all(en.digest(ROOT/p)==v for p,v in hashes.items()),'Source changed')
    for name,tab in [('metrics',mm),('fold_metrics',ff),('group_rates',gg),('normalization',nn),('stability_summary',ss),('paired_changes',pp),('timing',pd.DataFrame(timing))]:tab.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d[['filename','label','group','outer_fold']],pd.DataFrame({':'.join(k):v for k,v in dec.items()})],axis=1).to_csv(OUT/'outer_decisions.csv',index=False)
    print('\nFIXED OPERATING POINTS BY SEED\n'+mm[['replicate','model','policy','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','all_ok']].round(4).to_string(index=False))
    print('\nSTABILITY SUMMARY (fresh replicates only; no seed selection)\n'+ss[ss.scope=='fresh'][['model','policy','passes','n','PD_mean','PD_min','PFA_mean','PFA_max','worst_PD_min','worst_PFA_max']].round(4).to_string(index=False))
    print('\nDIFFICULT GROUPS\n'+gg[gg.group.isin(['background_block_01','background_block_02','drone_interval_14'])].pivot(index=['model','policy','replicate'],columns='group',values='rate').round(4).to_string())
    print(f'\nSaved {OUT}; invocation wall {time.perf_counter()-start:.1f}s; process CPU {time.process_time()-cpu:.1f}s. No validation/test audio, final fit or model selection.',flush=True)
    plots(mm,gg,not args.no_show)

if __name__=='__main__':main()
