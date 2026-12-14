"""Freeze existing ITU benchmark checkpoints and validate without refitting.
Post-test extension, selection only. Run from repository root.
Only load locally generated trusted PyTorch checkpoints (contain numpy arrays).
"""
import argparse, hashlib, io, json, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.io import wavfile
import benchmark_itu_cnn as b

ROOT=b.ROOT; SRC=b.OUT; CNN=b.CNN; OUT=ROOT/'results/ml_itu_cnn_validation'
CFG=OUT/'frozen_itu_candidates.json'; META=['filename','label','group','partition']
POLICIES=b.POLICIES; req=b.req; sha=b.sha
EXPECTED={'argmax':(3062,19),'cal2':(3109,14),'cal4':(3118,29)}
REFS={'Depth4_cal2':(673,0),'DFS_max_group2':(673,1),'D2_omit_repeat2_group2':(673,0),'D3_mean_group2':(673,0),'D3_mean_cal1':(673,0),'D2_fresh_group2':(673,0),'Recovery4':(659,2),'Original6':(664,4),'linear_6':(666,3),'rbf_5':(666,5),'rbf_pool4':(666,1),'GB_final_pool':(673,3),'GB_final_robust':(671,1),'GB_final_six':(671,4),'GB_final_expanded':(671,1)}
RULE='Among ITU policies satisfying pooled PFA <= 5% and worst group PFA <= 10%, maximize pooled PD, then worst PD, then minimize FP, then prefer argmax, cal2, cal4 in that order. Report 99% PD separately. No retraining or threshold changes.'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest_map(paths):return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def verify(h):
    for p,v in h.items():req(sha(ROOT/p)==v,'Changed source: '+p)
def counts(y,p):return int((y&p).sum()),int((~y&p).sum())
def vote(s,t):
    s=np.asarray(s);t=np.asarray(t);req(s.ndim==2 and s.shape[0]==5 and t.shape==(5,) and np.isfinite(s).all() and np.isfinite(t).all(),'Invalid rotation inputs')
    return (s>t[:,None]).sum(0)>=3

def as_bool(q):
    req(q.isin([True,False,0,1]).all(),'Invalid historical decision');return q.to_numpy(bool)

def checksums():
    h={}
    for line in (b.AUDIO/'SHA256SUMS').read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            v,n=line.strip().split(maxsplit=1);h[n.lstrip('*').removeprefix('./')]=v.lower()
    return h

def maps(names):
    h=checksums();X=np.empty((len(names),128,32),np.float32);hs={}
    for i,n in enumerate(names):
        p=(b.AUDIO/n).resolve();req(p.is_relative_to(b.AUDIO.resolve()),'Unsafe audio path');raw=p.read_bytes();v=hashlib.sha256(raw).hexdigest();req(h.get(n)==v,'Audio checksum mismatch '+n);hs[n]=v
        fs,x=wavfile.read(io.BytesIO(raw));req(fs==22050 and x.dtype==np.int16 and x.shape==(22050,),'Bad audio '+n)
        X[i]=b.representation(b.librosa.resample(x.astype(np.float32)/32768,orig_sr=fs,target_sr=b.FS,res_type='soxr_hq'))
        if (i+1)%100==0 or i+1==len(names):print(f'ITU audio maps {i+1}/{len(names)}',flush=True)
    return X,hs

@torch.inference_mode()
def infer(X,state):
    m=b.ITUCNN();m.load_state_dict(state,strict=True);m.eval();out=[]
    for a in torch.from_numpy(X[:,None]).split(b.BATCH):
        z=m(a);out.append((z[:,1]-z[:,0]).numpy())
    s=np.concatenate(out);req(np.isfinite(s).all(),'Invalid inference');return s

def selftest():
    s=np.array([[1.,0.,1.],[1,1,1],[1,1,0],[0,0,0],[0,0,0]])
    req(np.array_equal(vote(s,np.zeros(5)),[True,False,False]),'Strict majority/ties')
    y=np.array([False,False,True]);req(b.thresh(np.array([1.,1.,0.]),y,.02)==1.,'Threshold ties')
    req(np.all(b.representation(np.zeros(b.FS))==0),'Silence')
    t=np.arange(b.FS)/b.FS;z=b.representation(np.sin(2*np.pi*440*t)*.1);req(z.shape==(128,32),'Representation shape')
    m=b.ITUCNN();X=np.stack([z,z]);a=infer(X,m.state_dict());req(a.shape==(2,) and np.allclose(a[0],a[1]),'Inference parity')
    print('ITU freeze checks (strict voting, ties, representation, inference): PASS',flush=True)

def freeze():
    req(not OUT.exists(),'Output exists; preserve it or use --validate-only')
    pp=SRC/'protocol.json';proto=read(pp);verify(proto['hashes']);req(proto['policies']==POLICIES,'Policy mismatch')
    req(proto['torch']==str(torch.__version__) and proto['librosa']==b.librosa.__version__ and proto['numpy']==np.__version__,'Benchmark environment version differs')
    paths=[pp,SRC/'training_ids.csv',SRC/'outer_decisions.csv',SRC/'fold_metrics.csv',SRC/'metrics.csv',b.AUDIO/'SHA256SUMS',Path(__file__).resolve(),*[SRC/f'fold_{k}.pt' for k in range(1,6)]]
    h=digest_map(paths);h.update(proto['hashes']);d=b.load_meta();old=pd.read_csv(SRC/'outer_decisions.csv');ids=pd.read_csv(SRC/'training_ids.csv');cols=['filename','label','group','outer_fold'];req(old[cols].equals(d[cols]) and ids[cols].equals(d[cols]),'Historical ID/order mismatch')
    req(old.audio_sha256.equals(ids.audio_sha256),'Audio provenance mismatch');req(hashlib.sha256(''.join(ids.audio_sha256).encode()).hexdigest()==proto['audio_hash'],'Training audio hash mismatch')
    y=d.label.eq('drone').to_numpy();f=d.outer_fold.to_numpy();g=d.group.to_numpy();fm=pd.read_csv(SRC/'fold_metrics.csv');req(len(fm)==15 and not fm.duplicated(['fold','policy']).any(),'Invalid fold metrics')
    idx=np.sort(d.groupby('group').head(1).index.to_numpy());X,hs=maps(d.filename.iloc[idx].tolist());req(all(hs[d.filename.iloc[i]]==ids.audio_sha256.iloc[i] for i in idx),'Training audio parity')
    historical={p:np.zeros(len(d),bool) for p in POLICIES};rots=[];states=[]
    for k in range(1,6):
        # Original benchmark stores NumPy arrays; load only own local trusted files.
        r=torch.load(SRC/f'fold_{k}.pt',map_location='cpu',weights_only=False)
        c=f==k%5+1;he=f==k;fit=~(c|he);req(r['protocol_sha256']==sha(pp) and r['cal_fold']==k%5+1,'Checkpoint protocol mismatch')
        req(not set(g[c])&set(g[he]) and not set(g[fit])&set(g[c|he]),'Group leakage')
        cs=np.asarray(r['cal_scores']);ss=np.asarray(r['held_scores']);req(cs.shape==(int(c.sum()),) and ss.shape==(int(he.sum()),) and np.isfinite(cs).all() and np.isfinite(ss).all(),'Invalid saved scores')
        np.testing.assert_allclose(ss,old.loc[he,'logit_margin'].to_numpy(),rtol=1e-6,atol=1e-6)
        z=infer(X,r['state']);
        for mask,saved in ((c,cs),(he,ss)):
            use=mask[idx];pos=np.searchsorted(np.flatnonzero(mask),idx[use]);np.testing.assert_allclose(z[use],saved[pos],atol=.002,rtol=.0001)
        thresholds={}
        for p,l in POLICIES.items():
            t=float(r['thresholds'][p]);expected=0. if l is None else b.thresh(cs,y[c],l);req(t==expected,'Threshold parity')
            if l is not None:req(np.mean(cs[~y[c]]>t)<=l+1e-12,'Calibration budget exceeded')
            q=fm[(fm.fold==k)&(fm.policy==p)].iloc[0];req(np.isclose(t,q.threshold,atol=1e-7) and r['best_epoch']==q.best_epoch and q.cal_fold==r['cal_fold'],'Fold metrics mismatch')
            pheld=ss>t;req(np.array_equal(pheld,as_bool(old.loc[he,p])) and counts(y[he],pheld)==(q.TP,q.FP),'Historical decision mismatch');historical[p][he]=pheld;thresholds[p]=t
        states.append(r['state']);rots.append(dict(fold=k,cal_fold=int(r['cal_fold']),fit_folds=[j for j in range(1,6) if j not in (k,k%5+1)],best_epoch=int(r['best_epoch']),thresholds=thresholds,checkpoint=f'checkpoints/fold_{k}.pt'))
    for p in POLICIES:req(counts(y,historical[p])==EXPECTED[p],'Historical total mismatch '+p)
    verify(h);print('All five checkpoint identities, historical thresholds/decisions and 30-group audio regression: PASS',flush=True)
    OUT.mkdir(parents=True);(OUT/'checkpoints').mkdir();art={}
    for r,state in zip(rots,states):
        # Save only tensors for safe portable validation loading; no training.
        p=OUT/r['checkpoint'];torch.save(state,p);reloaded=torch.load(p,map_location='cpu',weights_only=True);req(set(state)==set(reloaded) and all(torch.equal(state[k],reloaded[k]) for k in state),'Frozen tensor parity');art[r['checkpoint']]=sha(p)
    b.write(CFG,dict(scope='post-test extension; selection only; five historical rotations; no refit',rotations=rots,source_sha256=h,checkpoint_sha256=art,torch=str(torch.__version__),librosa=b.librosa.__version__,numpy=np.__version__,parameters_per_network=389314,rule=RULE,test_access=False));(OUT/'freeze.sha256').write_text(sha(CFG)+'\n');print('FROZEN ITU SHA256:',sha(CFG),flush=True)

def validate():
    req(not (OUT/'selection.json').exists(),'Validation already completed; preserve results');h=sha(CFG);cfg=read(CFG);req(h==(OUT/'freeze.sha256').read_text().strip(),'Freeze mismatch');req(cfg['torch']==str(torch.__version__) and cfg['librosa']==b.librosa.__version__ and cfg['numpy']==np.__version__,'Environment version mismatch')
    def verify_art():
        req(sha(CFG)==h,'Config changed');verify(cfg['source_sha256']);
        for p,v in cfg['checkpoint_sha256'].items():req(sha(OUT/p)==v,'Changed checkpoint '+p)
    verify_art();m=pd.read_csv(b.MANIFEST);v=m.loc[m.partition.eq('val'),META].sort_values('filename').reset_index(drop=True);req(len(v)==823 and v.filename.is_unique and v.group.nunique()==12 and v.label.value_counts().to_dict()=={'drone':673,'background':150} and not set(v.group)&set(m.loc[~m.partition.eq('val'),'group']),'Validation identity mismatch')
    X,hs=maps(v.filename.tolist());scores=[];rotrows=[];y=v.label.eq('drone').to_numpy();g=v.group.to_numpy();thresholds={p:[] for p in POLICIES}
    for r in cfg['rotations']:
        s=infer(X,torch.load(OUT/r['checkpoint'],map_location='cpu',weights_only=True));scores.append(s)
        for p in POLICIES:
            t=r['thresholds'][p];thresholds[p].append(t);rotrows.append(dict(model='ITU_'+p,fold=r['fold'],threshold=t,**b.metrics(y,s>t,g)))
        print(f'Validation inference rotation {r["fold"]}/5 complete',flush=True)
    S=np.stack(scores);dec={'ITU_'+p:vote(S,t) for p,t in thresholds.items()};names=list(dec);votes={'ITU_'+p+'_votes':(S>np.asarray(t)[:,None]).sum(0) for p,t in thresholds.items()}
    # Only now read prior validation decisions. No use in scoring/calibration.
    paths=[CNN/'validation_decisions.csv',CNN/'selection.json',CNN/'frozen_cnn_candidates.json',CNN/'freeze.sha256'];vh=digest_map(paths);req(read(paths[1])['config_sha256']==sha(paths[2])==paths[3].read_text().strip(),'CNN reference freeze mismatch')
    ref=pd.read_csv(paths[0]).sort_values('filename').reset_index(drop=True);req(ref[META].equals(v),'Reference alignment')
    for n,expected in REFS.items():
        p=as_bool(ref[n]);req(counts(y,p)==expected,'Reference counts: '+n);dec[n]=p
    met=pd.DataFrame([dict(model=n,**b.metrics(y,p,g)) for n,p in dec.items()]);met['all_ok']=met.pooled_ok&met.worst_ok&met.PD.ge(.99)
    eligible=met[met.model.isin(names)&met.pooled_ok&met.worst_ok].copy();eligible['policy_order']=eligible.model.map({n:i for i,n in enumerate(names)});eligible=eligible.sort_values(['PD','worst_PD','FP','policy_order'],ascending=[False,False,True,True]);win=None if eligible.empty else eligible.model.iloc[0]
    groups=pd.DataFrame([dict(group=k,label=v.loc[g==k,'label'].iloc[0],clips=int((g==k).sum()),**{n:float(p[g==k].mean()) for n,p in dec.items()}) for k in sorted(set(g))]);pairs=pd.DataFrame([dict(reference=r,model=n,recovered_FN=int((y&~dec[r]&dec[n]).sum()),lost_TP=int((y&dec[r]&~dec[n]).sum()),new_FP=int((~y&~dec[r]&dec[n]).sum()),removed_FP=int((~y&dec[r]&~dec[n]).sum())) for r in ('Depth4_cal2','GB_final_pool','GB_final_robust','rbf_pool4','Recovery4') for n in names]);verify_art();verify(vh)
    for n,t in [('validation_metrics',met),('validation_groups',groups),('rotation_metrics',pd.DataFrame(rotrows)),('paired_changes',pairs)]:t.to_csv(OUT/f'{n}.csv',index=False)
    v.assign(**dec,**votes).to_csv(OUT/'validation_decisions.csv',index=False);np.savez_compressed(OUT/'validation_logits.npz',filename=v.filename.to_numpy(str),logits=S,**{p:np.asarray(t) for p,t in thresholds.items()})
    b.write(OUT/'selection.json',dict(selected_itu=win,config_sha256=h,rule=RULE,validation_audio_sha256=hs,validation_reference_sha256=vh,post_test_exploratory=True,test_access=False))
    print('\nVALIDATION (five-rotation majority; selection only)\n'+met[['model','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','all_ok']].round(4).to_string(index=False));print('\nPER ROTATION\n'+pd.DataFrame(rotrows)[['model','fold','PD','PFA','worst_PD','worst_PFA']].round(4).to_string(index=False));print('\nPAIRED CHANGES\n'+pairs.to_string(index=False));print('\nGROUP RATES\n'+groups.round(4).to_string(index=False));print('\nSELECTED ITU:',win or 'None feasible');return met,groups,pairs

def plots(m,g,p,show):
    names=['ITU_argmax','ITU_cal2','ITU_cal4','Depth4_cal2','GB_final_pool','GB_final_robust','rbf_pool4','Recovery4'];q=m.set_index('model').loc[names]
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for i,(n,r) in enumerate(q.iterrows(),1):
        for a,col in zip(ax,('PFA','worst_PFA')):a.scatter(r[col]*100,r.PD*100,label=f'{i}: {n}');a.annotate(str(i),(r[col]*100,r.PD*100),xytext=(4,4),textcoords='offset points')
    for a,col,t in zip(ax,('Pooled PFA','Worst group PFA'),(5,10)):a.axvline(t,c='k',ls='--');a.axhline(99,c='k',ls=':');a.set(xlabel=col+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('Frozen ITU validation — post-test extension');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(14,8),layout='constrained')
    for a,label in zip(ax,('drone','background')):
        z=g[g.label==label].set_index('group')[names];z.index=[i.split('_')[-1] for i in z.index];z.mul(100).plot.bar(ax=a);a.set(title=label,ylabel='Rate [%]');a.tick_params(axis='x',rotation=0);a.legend(ncol=3,fontsize=8)
        if label=='background':a.axhline(5,c='k',ls='--');a.axhline(10,c='k',ls=':')
    fig.savefig(OUT/'02_groups.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');z=p[p.reference=='Depth4_cal2'].set_index('model');z[['recovered_FN','lost_TP']].plot.barh(ax=ax[0]);z[['removed_FP','new_FP']].plot.barh(ax=ax[1]);fig.suptitle('Paired changes versus frozen Depth4');fig.savefig(OUT/'03_paired.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--freeze-only',action='store_true');ap.add_argument('--validate-only',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();req(a.threads>0 and not(a.freeze_only and a.validate_only),'Invalid arguments');torch.set_num_threads(a.threads);selftest()
    if a.self_test:return
    start=time.perf_counter()
    if not a.validate_only:freeze()
    if not a.freeze_only:plots(*validate(),not a.no_show)
    print(f'Saved: {OUT}; elapsed {time.perf_counter()-start:.1f}s. No refit or test audio/features/results read.')
if __name__=='__main__':main()
