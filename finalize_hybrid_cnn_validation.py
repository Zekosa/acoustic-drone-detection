"""Freeze matched Depth4+ITU frontend checkpoints, validate, and time frozen CNN pipelines.
Run from project root. No fitting, threshold tuning or test audio/results access.
"""
import argparse, hashlib, io, json, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile
import matplotlib.pyplot as plt
import compare_cnn_itu_matched as m
import finalize_cnn_validation as c
import finalize_itu_cnn_validation as i

ROOT=m.ROOT; SRC=m.OUT; OUT=ROOT/'results/ml_cnn_hybrid_validation'; CFG=OUT/'frozen_hybrid.json'
b=m.itu; req=b.req; sha=b.sha; read=i.read; META=i.META
NAME='Depth4_ITU'; LIMITS=(.02,.04); NAMES=['Hybrid_cal2','Hybrid_cal4']
EXPECTED={.02:(3124,16),.04:(3136,33)}
RULE='Freeze both previously evaluated policies. Among hybrid policies meeting PD >= 99%, pooled PFA <= 5%, worst group PFA <= 10%, maximize PD, then worst PD, then minimize FP, then prefer cal2. No feasible policy means no selected hybrid. Keep original CNN and ITU frozen.'

def verify(h):
    for p,v in h.items():req(sha(ROOT/p)==v,'Changed source: '+p)

def hashes(paths):return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def as_bool(q):return i.as_bool(q)

def audio(n,checks):
    p=(b.AUDIO/n).resolve();req(p.is_relative_to(b.AUDIO.resolve()),'Unsafe audio path')
    raw=p.read_bytes();h=hashlib.sha256(raw).hexdigest();req(checks.get(n)==h,'Audio checksum mismatch '+n)
    fs,x=wavfile.read(io.BytesIO(raw));req(fs==22050 and x.dtype==np.int16 and x.shape==(22050,),'Bad WAV '+n)
    return x,h

def frontend(x,kind):
    if kind=='Depth':return m.b.logmel(x.astype(np.float64)/32768)
    return b.representation(b.librosa.resample(x.astype(np.float32)/32768,orig_sr=22050,target_sr=b.FS,res_type='soxr_hq'))

@torch.inference_mode()
def infer(X,ck):
    model=m.network('Depth4');model.load_state_dict(ck['state'],strict=True);model.eval()
    t=torch.from_numpy(((X-ck['center'])/ck['scale']).astype(np.float32)[:,None])
    z=m.score(model,t,torch.device('cpu'));req(np.isfinite(z).all(),'Invalid scores');return z

def selftest():
    x=(np.sin(2*np.pi*440*np.arange(22050)/22050)*1000).astype(np.int16)
    a=frontend(x,'Depth');z=frontend(x,'ITU');req(a.shape==(128,83) and z.shape==(128,32),'Frontend shape')
    ck=dict(state=m.network('Depth4').state_dict(),center=.5,scale=.2)
    s=infer(np.stack([z,z]),ck);req(s.shape==(2,) and np.allclose(s[0],s[1]),'Inference parity')
    req(np.array_equal(i.vote(np.array([[1.,0.],[1,1],[1,1],[0,0],[0,0]]),np.zeros(5)),[True,False]),'Strict majority')
    req(b.thresh(np.array([1.,1.,0.]),np.array([False,False,True]),.02)==1.,'Strict threshold')
    print('Hybrid checks (frontends, inference, threshold ties, majority): PASS',flush=True)

def freeze():
    req(not OUT.exists(),'Output exists; preserve it or use --validate-only')
    pp=SRC/'protocol.json';proto=read(pp);verify(proto['hashes'])
    req(proto['torch']==str(torch.__version__) and proto['numpy']==np.__version__ and proto['librosa']==b.librosa.__version__,'Environment version mismatch')
    req(proto['limits']==list(LIMITS),'Historical limits mismatch')
    paths=[Path(__file__).resolve(),Path(c.__file__),Path(i.__file__),pp,SRC/'outer_decisions.csv',SRC/'fold_metrics.csv',SRC/'metrics.csv',*[SRC/f'{NAME}_fold{k}.pt' for k in range(1,6)]]
    # Reference freezes and selected policy identities are part of provenance.
    for mod,sel,expected in [(c,'selected_cnn','Depth4_cal2'),(i,'selected_itu','ITU_argmax')]:
        q=mod.OUT/'selection.json';h=mod.OUT/'freeze.sha256';cfg=read(mod.CFG)
        req(read(q)[sel]==expected and read(q)['config_sha256']==sha(mod.CFG)==h.read_text().strip(),'Reference freeze mismatch')
        paths += [q,h,mod.CFG]
        for p,v in cfg['checkpoint_sha256'].items():
            req(sha(mod.OUT/p)==v,'Reference checkpoint mismatch');paths.append(mod.OUT/p)
    h=hashes(paths);h.update(proto['hashes']);verify(h)
    d=b.load_meta();old=pd.read_csv(SRC/'outer_decisions.csv');fm=pd.read_csv(SRC/'fold_metrics.csv');cols=['filename','label','group','outer_fold']
    req(old[cols].equals(d[cols]),'Historical IDs/order mismatch')
    f=d.outer_fold.to_numpy();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy()
    # Full manifest training audio hash from published checksums, plus raw inference regression on 30 groups.
    checks=m.checksums();req(hashlib.sha256(''.join(checks[n] for n in d.filename).encode()).hexdigest()==proto['audio_hash'],'Training audio provenance mismatch')
    idx=np.sort(d.groupby('group').head(1).index.to_numpy());X=np.stack([frontend(audio(n,checks)[0],'ITU') for n in d.filename.iloc[idx]])
    preds={l:np.zeros(len(d),bool) for l in LIMITS};rots=[];copies=[]
    for k in range(1,6):
        p=SRC/f'{NAME}_fold{k}.pt';ck=torch.load(p,map_location='cpu',weights_only=True)
        req(ck['protocol']==sha(pp) and ck['name']==NAME and ck['fold']==k,'Checkpoint identity mismatch')
        ca=f==k%5+1;he=f==k;tr=~(ca|he);gs=[set(g[a]) for a in (tr,ca,he)]
        req(not(gs[0]&gs[1] or gs[0]&gs[2] or gs[1]&gs[2]),'Group leakage')
        cs=ck['cal'].numpy();hs=ck['held'].numpy();req(cs.shape==(ca.sum(),) and hs.shape==(he.sum(),),'Score shape')
        np.testing.assert_allclose(hs,old.loc[he,NAME+'_logit'],rtol=1e-6,atol=1e-6)
        z=infer(X,ck)
        for mask,saved in ((ca,cs),(he,hs)):
            use=mask[idx];pos=np.searchsorted(np.flatnonzero(mask),idx[use]);np.testing.assert_allclose(z[use],saved[pos],rtol=.0001,atol=.002)
        ts={}
        for l in LIMITS:
            t=b.thresh(cs,y[ca],l);q=fm[(fm.model==NAME)&(fm.fold==k)&np.isclose(fm.limit,l)]
            req(len(q)==1 and np.isclose(q.threshold.iloc[0],t,atol=1e-7),'Threshold parity')
            req(np.mean(cs[~y[ca]]>t)<=l+1e-12,'Calibration cap')
            pr=hs>t;req(np.array_equal(pr,as_bool(old.loc[he,f'{NAME}_cal{int(l*100)}'])),'Historical decision parity');preds[l][he]=pr;ts[str(int(l*100))]=t
        dest=f'checkpoints/fold{k}.pt';copies.append((p,dest));rots.append(dict(fold=k,cal_fold=k%5+1,fit_folds=[j for j in range(1,6) if j not in (k,k%5+1)],checkpoint=dest,thresholds=ts))
    for l,p in preds.items():req(i.counts(y,p)==EXPECTED[l],'Historical counts mismatch')
    verify(h);print('Hybrid checkpoint identity, historical thresholds/decisions and 30-group raw audio regression: PASS',flush=True)
    OUT.mkdir(parents=True);(OUT/'checkpoints').mkdir();art={}
    for p,dest in copies:
        shutil.copyfile(p,OUT/dest);art[dest]=sha(OUT/dest);req(art[dest]==sha(p),'Checkpoint copy mismatch')
    b.write(CFG,dict(scope='post-test extension; validation selection only; no refit',rotations=rots,source_sha256=h,checkpoint_sha256=art,rule=RULE,torch=str(torch.__version__),numpy=np.__version__,librosa=b.librosa.__version__,parameters_per_network=23665,test_access=False))
    (OUT/'freeze.sha256').write_text(sha(CFG)+'\n');print('FROZEN HYBRID SHA256:',sha(CFG),flush=True)

def check_frozen(cfg):
    req(sha(CFG)==(OUT/'freeze.sha256').read_text().strip(),'Freeze mismatch');verify(cfg['source_sha256'])
    req(cfg['torch']==str(torch.__version__) and cfg['numpy']==np.__version__ and cfg['librosa']==b.librosa.__version__,'Environment version mismatch')
    for p,v in cfg['checkpoint_sha256'].items():req(sha(OUT/p)==v,'Changed frozen checkpoint')

def validate():
    req(not (OUT/'selection.json').exists(),'Validation already completed; preserve results');cfg=read(CFG);check_frozen(cfg)
    meta=pd.read_csv(b.MANIFEST);v=meta.loc[meta.partition.eq('val'),META].sort_values('filename').reset_index(drop=True)
    req(len(v)==823 and v.filename.is_unique and v.group.nunique()==12 and v.label.value_counts().to_dict()=={'drone':673,'background':150} and not set(v.group)&set(meta.loc[~meta.partition.eq('val'),'group']),'Validation identity')
    checks=m.checksums();X=[];ah={};pcm=[]
    for j,n in enumerate(v.filename,1):
        x,h=audio(n,checks);pcm.append(x);X.append(frontend(x,'ITU'));ah[n]=h
        if j%100==0 or j==len(v):print(f'Validation ITU maps {j}/{len(v)}',flush=True)
    X=np.stack(X);y=v.label.eq('drone').to_numpy();g=v.group.to_numpy();S=[];ts={l:[] for l in LIMITS};rows=[]
    for r in cfg['rotations']:
        z=infer(X,torch.load(OUT/r['checkpoint'],map_location='cpu',weights_only=True));S.append(z)
        for l,n in zip(LIMITS,NAMES):
            t=r['thresholds'][str(int(l*100))];ts[l].append(t);rows.append(dict(model=n,fold=r['fold'],threshold=t,**b.metrics(y,z>t,g)))
        print(f'Hybrid validation rotation {r["fold"]}/5 complete',flush=True)
    S=np.stack(S);dec={n:i.vote(S,ts[l]) for l,n in zip(LIMITS,NAMES)}
    # Read prior validation results only after hybrid scores and decisions are fixed.
    refs={'Depth4_cal2':(673,0),'ITU_argmax':(672,1),'GB_final_pool':(673,3),'GB_final_robust':(671,1),'rbf_pool4':(666,1),'Recovery4':(659,2)}
    p=i.OUT/'validation_decisions.csv';rh=hashes([p]);ref=pd.read_csv(p).sort_values('filename').reset_index(drop=True);req(ref[META].equals(v),'Reference alignment')
    for n,expected in refs.items():
        z=as_bool(ref[n]);req(i.counts(y,z)==expected,'Reference counts '+n);dec[n]=z
    met=pd.DataFrame([dict(model=n,**b.metrics(y,z,g)) for n,z in dec.items()]);met['all_ok']=met.pooled_ok&met.worst_ok&met.PD.ge(.99)
    elig=met[met.model.isin(NAMES)&met.all_ok].sort_values(['PD','worst_PD','FP','model'],ascending=[False,False,True,True]);win=None if elig.empty else elig.model.iloc[0]
    groups=pd.DataFrame([dict(group=k,label=v.loc[g==k,'label'].iloc[0],clips=int((g==k).sum()),**{n:float(z[g==k].mean()) for n,z in dec.items()}) for k in sorted(set(g))])
    pairs=pd.DataFrame([dict(reference=r,model=n,recovered_FN=int((y&~dec[r]&dec[n]).sum()),lost_TP=int((y&dec[r]&~dec[n]).sum()),new_FP=int((~y&~dec[r]&dec[n]).sum()),removed_FP=int((~y&dec[r]&~dec[n]).sum())) for r in refs for n in NAMES])
    timing,raw=benchmark(v,pcm,dec,cfg)
    check_frozen(cfg);verify(rh)
    for n,t in [('validation_metrics',met),('rotation_metrics',pd.DataFrame(rows)),('validation_groups',groups),('paired_changes',pairs),('latency_summary',timing),('latency_samples',raw)]:t.to_csv(OUT/f'{n}.csv',index=False)
    v.assign(**dec,**{n+'_votes':(S>np.asarray(ts[l])[:,None]).sum(0) for l,n in zip(LIMITS,NAMES)}).to_csv(OUT/'validation_decisions.csv',index=False)
    np.savez_compressed(OUT/'validation_logits.npz',filename=v.filename.to_numpy(str),logits=S,cal2=np.asarray(ts[.02]),cal4=np.asarray(ts[.04]))
    b.write(OUT/'selection.json',dict(selected_hybrid=win,config_sha256=sha(CFG),rule=RULE,validation_audio_sha256=ah,validation_reference_sha256=rh,post_test_exploratory=True,test_access=False))
    print('\nVALIDATION (five-rotation majority; selection only)\n'+met[['model','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','all_ok']].round(4).to_string(index=False));print('\nPER ROTATION\n'+pd.DataFrame(rows)[['model','fold','PD','PFA','worst_PD','worst_PFA']].round(4).to_string(index=False));print('\nPAIRED CHANGES\n'+pairs.to_string(index=False));print('\nGROUP RATES\n'+groups.round(4).to_string(index=False));print('\nCPU PIPELINE LATENCY (PCM in memory, five networks)\n'+timing.round(3).to_string(index=False));print('\nSELECTED HYBRID:',win or 'None feasible');return met,groups,timing

@torch.inference_mode()
def benchmark(v,pcm,dec,cfg):
    # Load weights once; share frontend across 5 rotations; no disk I/O or model creation timed.
    def net(arch,state):
        z=m.network(arch);z.load_state_dict(state,strict=True);return z.eval()
    entries={n:[] for n in ['Depth4_cal2','Hybrid_cal2','ITU_argmax']}
    for r in read(c.CFG)['rotations']:
        cf=r['candidates']['Depth4_cal2'];req(cf['method']=='raw' and len(cf['keys'])==1,'Unexpected Depth4 fusion')
        ck=torch.load(c.OUT/r['checkpoints'][cf['keys'][0]],map_location='cpu',weights_only=True);center,scale=c.stats(ck)['mel']
        entries['Depth4_cal2'].append((net('Depth4',ck['state_dict']),center,scale,cf['threshold']))
    for r in cfg['rotations']:
        ck=torch.load(OUT/r['checkpoint'],map_location='cpu',weights_only=True);entries['Hybrid_cal2'].append((net('Depth4',ck['state']),ck['center'],ck['scale'],r['thresholds']['2']))
    for r in read(i.CFG)['rotations']:
        state=torch.load(i.OUT/r['checkpoint'],map_location='cpu',weights_only=True);entries['ITU_argmax'].append((net('ITU',state),0.,1.,r['thresholds']['argmax']))
    req(all(len(x)==5 for x in entries.values()),'Benchmark requires five networks each')
    def run(n,x):
        t=time.perf_counter_ns();z=frontend(x,'Depth' if n=='Depth4_cal2' else 'ITU');u=time.perf_counter_ns();votes=0
        for model,center,scale,threshold in entries[n]:
            a=torch.from_numpy(((z-center)/scale).astype(np.float32)[None,None]);s=float(m.margin(model,a).item());votes+=s>threshold
        p=votes>=3;w=time.perf_counter_ns();return p,(u-t)/1e6,(w-u)/1e6,(w-t)/1e6
    # Deterministic three clips per validation group, interleaved model order, three repeats.
    idx=np.sort(v.groupby('group').head(3).index.to_numpy());names=list(entries);raw=[]
    for n in names:
        for _ in range(3):run(n,pcm[idx[0]])
    for repeat in range(3):
        for j,k in enumerate(idx):
            for n in np.roll(names,(j+repeat)%len(names)):
                p,a,z,t=run(n,pcm[k]);req(p==dec[n][k],'Single-clip pipeline decision mismatch '+n+' '+v.filename.iloc[k]);raw.append(dict(model=n,filename=v.filename.iloc[k],repeat=repeat,frontend_ms=a,network_vote_ms=z,total_ms=t))
    df=pd.DataFrame(raw);out=[]
    for n,q in df.groupby('model',sort=False):
        out.append(dict(model=n,networks=5,clips=len(idx),measurements=len(q),threads=torch.get_num_threads(),frontend_median_ms=q.frontend_ms.median(),network_vote_median_ms=q.network_vote_ms.median(),total_median_ms=q.total_ms.median(),total_p95_ms=q.total_ms.quantile(.95),real_time_factor=q.total_ms.median()/1000,parameters=sum(sum(p.numel() for p in model.parameters()) for model,*_ in entries[n])))
    print('Timed raw-PCM pipeline decision parity: PASS',flush=True);return pd.DataFrame(out),df

def plots(met,groups,timing,show):
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for j,r in enumerate(met.itertuples(),1):
        for a,k in zip(ax,['PFA','worst_PFA']):
            a.scatter(100*getattr(r,k),100*r.PD,label=f'{j}: {r.model}');a.annotate(str(j),(100*getattr(r,k),100*r.PD),xytext=(4,4),textcoords='offset points')
    for a,k,lim in zip(ax,['Pooled PFA','Worst group PFA'],[5,10]):a.axvline(lim,c='k',ls='--');a.axhline(99,c='k',ls=':');a.set(xlabel=k+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('Frozen hybrid validation — post-test extension');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');q=timing.set_index('model');q[['frontend_median_ms','network_vote_median_ms']].plot.bar(ax=ax[0]);q[['total_median_ms','total_p95_ms']].plot.bar(ax=ax[1]);
    for a in ax:a.set_ylabel('Milliseconds');a.tick_params(axis='x',rotation=15)
    fig.suptitle('CPU inference: shared frontend and five-network vote');fig.savefig(OUT/'02_latency.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--freeze-only',action='store_true');ap.add_argument('--validate-only',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();req(a.threads>0 and not(a.freeze_only and a.validate_only),'Invalid arguments');torch.set_num_threads(a.threads);selftest()
    if a.self_test:return
    t=time.perf_counter()
    if not a.validate_only:freeze()
    if not a.freeze_only:plots(*validate(),not a.no_show)
    print(f'Saved {OUT}; elapsed {time.perf_counter()-t:.1f}s. No refit or test audio/features/results read. Original frozen models unchanged.')
if __name__=='__main__':main()
