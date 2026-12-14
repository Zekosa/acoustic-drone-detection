"""Freeze six CNN policies and validate. Post-test extension, no retraining/test access.
Deployment: strict majority across five previously trained fit/calibration rotations.
Each rotation preserves its historical component weights, normalization and thresholds.
Run from repo root: python finalize_cnn_validation.py [--no-show]
"""
import argparse, io, json, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
import torch
import train_cnn_baseline as b
import compare_cnn_dual_representations as dual
import compare_cnn_ensembles as en
import check_cnn_seed_stability as seed
import compare_cnn_deep_ensembles as deep

ROOT=b.ROOT; OUT=ROOT/'results/ml_cnn_validation'; CFG=OUT/'frozen_cnn_candidates.json'
GB=ROOT/'results/ml_gradient_boosting_validation'
META=['filename','label','group','partition']; req=en.req
# (replica index, architecture index), within-rotation fusion, calibration policy
SPECS={
 'Depth4_cal2': ([(0,0)],'raw','cal2'),
 'DFS_max_group2': ([(0,0),(0,1),(0,2)],'max','group2'),
 'D2_omit_repeat2_group2': ([(0,0),(1,0)],'mean','group2'),
 'D3_mean_group2': ([(0,0),(1,0),(2,0)],'mean','group2'),
 'D3_mean_cal1': ([(0,0),(1,0),(2,0)],'mean','cal1'),
 'D2_fresh_group2': ([(1,0),(2,0)],'mean','group2'),
}
EXPECTED=dict(zip(SPECS,[(3133,19),(3142,12),(3136,6),(3134,9),(3127,3),(3127,13)]))
REFS={'Recovery4':(659,2),'Original6':(664,4),'linear_6':(666,3),'rbf_5':(666,5),'rbf_pool4':(666,1),'GB_final_pool':(673,3),'GB_final_robust':(671,1),'GB_final_six':(671,4),'GB_final_expanded':(671,1)}
RULE='Among CNN candidates with pooled PFA <= 5% and worst background group PFA <= 10%, maximize pooled PD, then worst drone group PD, then minimize FP, deployed parameters, then name. No eligible model means no selection. Report 99% PD target separately.'
KEYS=sorted(set(tuple(x) for cols,_,_ in SPECS.values() for x in cols))

def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return en.digest(p)
def verify(h):
    for p,v in h.items():req(digest(ROOT/p)==v,f'Changed/missing input: {p}')
def counts(y,p):return int((y&p).sum()),int((~y&p).sum())
def key(i,j):return f'{deep.REPS[i]}:{deep.NAMES[j]}'

def calibrate(c,y,g,cols,method,policy):
    z=np.stack([c[:,i,j] for i,j in cols],1)
    if method=='raw':center=np.zeros(1);scale=np.ones(1);cs=z[:,0]
    else:
        zn,_,center,scale=en.transform(z,z[:1],y)
        cs=zn.mean(1) if method=='mean' else zn.max(1)
    t=en.calibrate(cs,y,g,*en.POLICIES[policy])
    return dict(keys=[key(i,j) for i,j in cols],method=method,policy=policy,center=center.tolist(),scale=scale.tolist(),threshold=t)

def margin(logits,conf):
    z=np.stack([logits[k] for k in conf['keys']],1)
    z=(z-np.asarray(conf['center']))/np.asarray(conf['scale'])
    s=z.max(1) if conf['method']=='max' else z.mean(1)
    return s-conf['threshold']

def decision(m):
    req(m.ndim==2 and m.shape[0]==5 and np.isfinite(m).all(),'Invalid fold margins')
    return (m>0).sum(0)>=3

def as_logits(x):return {key(i,j):x[:,i,j] for i,j in KEYS}

def source(i,j,k):
    n=deep.NAMES[j]
    if i==0:return (en.SRC if j==1 else en.ARCH)/f'{n}_fold_{k}.pt'
    return seed.OUT/f'{deep.REPS[i]}_{n}_fold_{k}.pt'

def stats(ck):return ck['stats'] if 'stats' in ck else {'mel':[ck['center'],ck['scale']]}

def checksums():
    result={}
    for line in (b.AUDIO/'SHA256SUMS').read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            h,n=line.strip().split(maxsplit=1);result[n.lstrip('*').removeprefix('./')]=h.lower()
    return result

def maps(names,checks):
    X={k:np.empty((len(names),b.M,b.FRAMES),np.float32) for k in ('mel','filtered')};hs={}
    for i,n in enumerate(names):
        p=(b.AUDIO/n).resolve();req(p.is_relative_to(b.AUDIO.resolve()),'Unsafe audio path')
        raw=p.read_bytes();h=__import__('hashlib').sha256(raw).hexdigest();req(h==checks[n],f'Audio hash: {n}');hs[n]=h
        fs,x=wavfile.read(io.BytesIO(raw));req(fs==b.FS and x.dtype==np.int16 and x.shape==(b.FS,),f'Bad WAV {n}')
        x=x.astype(np.float64)/32768;X['mel'][i]=b.logmel(x);X['filtered'][i]=dual.acf(x,True)
        if (i+1)%100==0 or i+1==len(names):print(f'Audio maps {i+1}/{len(names)}',flush=True)
    return X,hs

def infer(X,ck):
    z=seed.infer(X,np.ones(len(X['mel']),bool),ck['name'],stats(ck),ck['state_dict'])
    req(np.isfinite(z).all(),'Invalid inference');return z.astype(float)

def selftest():
    rng=np.random.default_rng(42);y=np.tile([False,True],60);g=np.repeat(['a','b','c','d'],30)
    c=rng.normal(size=(120,3,3))+y[:,None,None]*3;h=rng.normal(size=(24,3,3))
    d,_=deep.evaluate(c,h,y,g);e,_,_=seed.predict(c[:,0],h[:,0],y,g)
    names=[('Depth4','cal2'),('DFS_max','group2'),('D2_omit_repeat2','group2'),('D3_mean','group2'),('D3_mean','cal1'),('D2_fresh','group2')]
    for j,(n,(cols,method,pol)) in enumerate(SPECS.items()):
        cfg=calibrate(c,y,g,cols,method,pol);z=margin(as_logits(h),cfg);ref=(e if j<2 else d)[names[j]]
        req(np.array_equal(z>0,ref[1]) and np.allclose(z,ref[2]-ref[3]),'Historical fusion parity')
        req(np.mean(margin(as_logits(c),cfg)[~y]>0)<=en.POLICIES[pol][0]+1e-12,'Calibration budget')
    m=np.array([[0,1,1],[-1,1,1],[1,1,0],[1,-1,0],[0,0,1]])
    req(np.array_equal(decision(m),[False,True,True]),'Strict majority/ties')
    x=np.sin(2*np.pi*220*np.arange(b.FS)/b.FS)*.01
    X={'mel':b.logmel(x)[None],'filtered':dual.acf(x,True)[None]}
    for n in deep.NAMES:
        model=dual.network(dual.SETTINGS[n]) if n=='MelFilteredACF' else seed.a.network(seed.a.SETTINGS[n]);s={'mel':[-80.,20.],'filtered':[0.,1.]}
        ck=dict(name=n,stats=s,state_dict=model.state_dict());req(infer(X,ck).shape==(1,),'Inference smoke')
    print('CNN freeze checks (fusion parity, calibration budget, strict voting, raw inference): PASS',flush=True)

def freeze():
    req(not OUT.exists(),f'Output already exists: {OUT}; use --validate-only for a completed freeze')
    d,y,g,f,blocks,refs,hashes=deep.load()
    proto=read(deep.OUT/'protocol.json');verify(proto['hashes']);hashes.update(proto['hashes'])
    for p in (deep.OUT/'protocol.json',deep.OUT/'outer_decisions.csv',deep.OUT/'metrics.csv',b.AUDIO/'SHA256SUMS',Path(__file__).resolve()):hashes[str(p.relative_to(ROOT))]=digest(p)
    old=pd.read_csv(deep.OUT/'outer_decisions.csv').sort_values('filename').reset_index(drop=True)
    req(old[META[:3]+['outer_fold']].equals(d[META[:3]+['outer_fold']]),'Deep development IDs')
    # One verified training clip per group, scored only by components for which it was calibration/held.
    idx=np.sort(d.groupby('group').head(1).index.to_numpy());X,_=maps(d.filename.iloc[idx].tolist(),checksums())
    train=np.zeros((len(d),len(SPECS)),bool);rot=[];copies=[]
    for k,(c,h) in sorted(blocks.items()):
        ca=f==k%5+1;he=f==k;conf={};paths={}
        for i,j in KEYS:
            p=source(i,j,k);ck=torch.load(p,map_location='cpu',weights_only=True)
            req(ck['name']==deep.NAMES[j] and ck['held_fold']==k and ck['cal_fold']==k%5+1,'Checkpoint identity')
            req(np.array_equal(ck['cal_logits'].numpy(),c[:,i,j]) and np.array_equal(ck['held_logits'].numpy(),h[:,i,j]),'Checkpoint logit parity')
            z=infer(X,ck)
            for mask,original in ((ca,c[:,i,j]),(he,h[:,i,j])):
                use=mask[idx];pos=np.searchsorted(np.flatnonzero(mask),idx[use]);np.testing.assert_allclose(z[use],original[pos],atol=.002,rtol=.0001)
            dest=f'checkpoints/fold{k}_{deep.REPS[i]}_{deep.NAMES[j]}.pt';paths[key(i,j)]=dest;copies.append((p,dest));hashes[str(p.relative_to(ROOT))]=digest(p)
        for j,(n,(cols,method,pol)) in enumerate(SPECS.items()):
            cf=calibrate(c,y[ca],g[ca],cols,method,pol);conf[n]=cf;p=margin(as_logits(h),cf)>0;train[he,j]=p
            ref=refs['original:Depth4:cal2'] if j==0 else refs['original:DFS_max:group2'] if j==1 else old[n.rsplit('_',1)[0]+':'+pol].to_numpy(bool)
            req(np.array_equal(p,ref[he]),f'Historical decision parity: {n}')
        rot.append(dict(fold=k,calibration_fold=k%5+1,fit_folds=[i for i in range(1,6) if i not in (k,k%5+1)],checkpoints=paths,candidates=conf))
    for j,n in enumerate(SPECS):req(counts(y,train[:,j])==EXPECTED[n],f'Development counts: {n}')
    verify(hashes);print('Historical decisions, checkpoint inference and 30-group audio regression: PASS',flush=True)
    OUT.mkdir(parents=True);(OUT/'checkpoints').mkdir();art={}
    for p,dest in copies:shutil.copyfile(p,OUT/dest);art[dest]=digest(OUT/dest);req(art[dest]==digest(p),'Copy parity')
    sizes={n:5*sum(deep.PARAMS[j] for i,j in cols) for n,(cols,_,_) in SPECS.items()}
    write(CFG,dict(scope='post-test extension; no final refit; 5 historical rotations, 3-of-5 strict vote',rotations=rot,model_parameters=sizes,networks={n:5*len(s[0]) for n,s in SPECS.items()},source_sha256=hashes,checkpoint_sha256=art,rule=RULE,validation_used_for_fitting=False,test_access=False,torch=str(torch.__version__)))
    (OUT/'freeze.sha256').write_text(digest(CFG)+'\n');print('FROZEN CNN SHA256:',digest(CFG),flush=True)

def validate():
    req(not (OUT/'selection.json').exists(),'Validation already completed; preserve results')
    h= digest(CFG);req(h==(OUT/'freeze.sha256').read_text().strip(),'Freeze hash changed');cfg=read(CFG);verify(cfg['source_sha256']);req(cfg['torch']==str(torch.__version__),'Torch version changed')
    def verify_art():
        req(digest(CFG)==h,'Config changed')
        for p,v in cfg['checkpoint_sha256'].items():req(digest(OUT/p)==v,'Checkpoint changed: '+p)
    verify_art()
    meta=pd.read_csv(b.MANIFEST);v=meta.loc[meta.partition.eq('val'),META].sort_values('filename').reset_index(drop=True)
    req(len(v)==823 and v.filename.is_unique and v.group.nunique()==12 and v.label.value_counts().to_dict()=={'drone':673,'background':150} and not set(v.group)&set(meta.loc[~meta.partition.eq('val'),'group']),'Validation identity')
    X,audiohash=maps(v.filename.tolist(),checksums());margins={n:[] for n in SPECS};logs=[];rotrows=[];y=v.label.eq('drone').to_numpy();g=v.group.to_numpy()
    for rot in cfg['rotations']:
        z={k:infer(X,torch.load(OUT/p,map_location='cpu',weights_only=True)) for k,p in rot['checkpoints'].items()}
        for n,cf in rot['candidates'].items():
            m=margin(z,cf);margins[n].append(m);rotrows.append(dict(model=n,fold=rot['fold'],**en.metrics(y,m>0,g)))
        logs.append(pd.DataFrame(dict(filename=v.filename,outer_fold=rot['fold'],**z)));print(f'Validation inference rotation {rot["fold"]}/5 complete',flush=True)
    # All CNN decisions fixed before reading historical validation results.
    dec={n:decision(np.stack(m)) for n,m in margins.items()}
    gbpaths=[GB/'validation_decisions.csv',GB/'selection.json',GB/'frozen_gb_candidates.json'];vh={str(p.relative_to(ROOT)):digest(p) for p in gbpaths}
    req(read(gbpaths[1])['config_sha256']==digest(gbpaths[2]),'GB reference freeze mismatch')
    ref=pd.read_csv(gbpaths[0]).sort_values('filename').reset_index(drop=True);req(ref[META].equals(v),'Reference alignment')
    for n,expected in REFS.items():
        q=ref[n];req(q.isin([True,False,0,1]).all(),'Invalid reference decision');p=q.to_numpy(bool);req(counts(y,p)==expected,'Reference counts: '+n);dec[n]=p
    met=pd.DataFrame([dict(model=n,networks=cfg['networks'].get(n),parameters=cfg['model_parameters'].get(n),**en.metrics(y,p,g)) for n,p in dec.items()]);eligible=met[met.model.isin(SPECS)&met.pooled_ok&met.worst_ok].sort_values(['PD','worst_PD','FP','parameters','model'],ascending=[False,False,True,True,True]);win=None if eligible.empty else eligible.model.iloc[0]
    groups=pd.DataFrame([dict(group=k,label=v.loc[g==k,'label'].iloc[0],clips=int((g==k).sum()),**{n:float(p[g==k].mean()) for n,p in dec.items()}) for k in sorted(set(g))]);pairs=pd.DataFrame([dict(reference=r,model=n,recovered_FN=int((y&~dec[r]&p).sum()),lost_TP=int((y&dec[r]&~p).sum()),new_FP=int((~y&~dec[r]&p).sum()),removed_FP=int((~y&dec[r]&~p).sum())) for r in ('GB_final_pool','GB_final_robust','rbf_pool4','Recovery4') for n,p in dec.items() if n in SPECS]);verify_art();verify(cfg['source_sha256']);verify(vh)
    for n,t in [('validation_metrics',met),('validation_groups',groups),('rotation_metrics',pd.DataFrame(rotrows)),('paired_changes',pairs),('validation_component_logits',pd.concat(logs,ignore_index=True))]:t.to_csv(OUT/f'{n}.csv',index=False)
    v.assign(**dec,**{n+'_votes':(np.stack(m)>0).sum(0) for n,m in margins.items()}).to_csv(OUT/'validation_decisions.csv',index=False)
    np.savez_compressed(OUT/'validation_rotation_margins.npz',filename=v.filename.to_numpy(str),**{n:np.stack(m) for n,m in margins.items()})
    write(OUT/'selection.json',dict(selected_cnn=win,config_sha256=h,rule=RULE,post_test_exploratory=True,test_access=False,validation_reference_sha256=vh,validation_audio_sha256=audiohash))
    print('\nVALIDATION (five-rotation majority; selection only)\n'+met[['model','networks','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','all_ok']].round(4).to_string(index=False));print('\nPER ROTATION\n'+pd.DataFrame(rotrows)[['model','fold','PD','PFA','worst_PD','worst_PFA']].round(4).to_string(index=False));print('\nPAIRED VS GB\n'+pairs[pairs.reference.isin(['GB_final_pool','GB_final_robust'])].to_string(index=False));print('\nGROUP RATES\n'+groups.round(4).to_string(index=False));print('\nSELECTED CNN:',win or 'None feasible',flush=True)
    return met,groups,pairs

def plots(m,g,p,show):
    names=list(SPECS)+['Recovery4','Original6','rbf_pool4','GB_final_pool','GB_final_robust'];q=m.set_index('model').loc[names]
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for i,(n,r) in enumerate(q.iterrows(),1):
        for a,col in zip(ax,('PFA','worst_PFA')):a.scatter(r[col]*100,r.PD*100,label=f'{i}: {n}');a.annotate(str(i),(r[col]*100,r.PD*100),xytext=(4,4),textcoords='offset points')
    for a,col,t in zip(ax,('Pooled PFA','Worst group PFA'),(5,10)):a.axvline(t,c='k',ls='--');a.axhline(99,c='k',ls=':');a.set(xlabel=col+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('Frozen CNN validation — post-test extension');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(14,8),layout='constrained')
    for a,label in zip(ax,('drone','background')):
        z=g[g.label==label].set_index('group')[names];z.index=[i.split('_')[-1] for i in z.index];z.mul(100).plot.bar(ax=a);a.set(title=label,ylabel='Rate [%]');a.tick_params(axis='x',rotation=0);a.legend(ncol=3,fontsize=7)
        if label=='background':a.axhline(5,c='k',ls='--');a.axhline(10,c='k',ls=':')
    fig.savefig(OUT/'02_group_rates.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');z=p[p.reference=='GB_final_pool'].set_index('model');z[['recovered_FN','lost_TP']].plot.barh(ax=ax[0]);z[['removed_FP','new_FP']].plot.barh(ax=ax[1]);fig.suptitle('Paired changes versus GB_final_pool');fig.savefig(OUT/'03_paired.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--freeze-only',action='store_true');ap.add_argument('--validate-only',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();torch.set_num_threads(4);selftest()
    if args.self_test:return
    req(not(args.freeze_only and args.validate_only),'Conflicting flags');start=time.perf_counter()
    if not args.validate_only:freeze()
    if not args.freeze_only:plots(*validate(),not args.no_show)
    print(f'Saved: {OUT}; elapsed {time.perf_counter()-start:.1f}s. No retraining or test audio/features/results read.')
if __name__=='__main__':main()
