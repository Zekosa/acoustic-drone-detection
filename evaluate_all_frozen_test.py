"""Consolidated ITU post-test benchmark. Run from repository root.
No fitting, calibration, threshold changes or test-based model selection.
Requires completed earlier evaluate_final_test.py and all four extension freezes.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/all_frozen_test_benchmark'
OLD=ROOT/'results/final_test_evaluation'
META=['filename','label','group','partition']
HASHES={
 'GB':'499e0bfce31350d29ff9cfeec72fb9e87a0084a5b58b1ae896134701ce2c5711',
 'CNN':'bd4692049ab301dc151fca38640c106b0481a5aed0398688198cea32b6c47139',
 'ITU':'2dd12472b46a84a6447a4e16bb25204d625b636d30954cb1c883d65ac95bb32d',
 'Hybrid':'4910bef08c835964deb2efa07af500c4b4946470cc1403b853156e123ec41ddf',
 'Logistic':'a872a8fc3e4e44df69d61f8674e5a7f4c3673c9be9159b4430e3d2d6e5540b61',
 'SVM':'18996299fbbccf183563458daaced1abe52cfe10601441a813b798d2b7ac8594'}
PRIMARY=['Recovery4','Original6','rbf_5','rbf_pool4','linear_6','RF_oob_pool','GB_final_pool','GB_final_robust','Depth4_cal2','ITU_argmax','Hybrid_cal2']
REFERENCES=['Recovery4','rbf_pool4','GB_final_pool','Depth4_cal2','ITU_argmax']


def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def add(h,p,expected=None):
    p=Path(p).resolve();v=sha(p);require(expected is None or v==expected,f'Hash mismatch: {p}');require(p not in h or h[p]==v,f'Conflicting hashes: {p}');h[p]=v

def verify(h):
    for p,v in h.items():require(sha(p)==v,f'Input changed: {p}')

def strict_bool(s):
    require(s.isin([True,False,0,1]).all(),'Invalid binary decisions');return s.to_numpy(bool)

def align(expected,d):
    require(d.filename.is_unique and set(d.filename)==set(expected.filename),'Filename mismatch')
    q=d.set_index('filename').loc[expected.filename].reset_index()
    require(q[META].equals(expected),'Label/group/partition mismatch');return q

def vote_margin(m):
    m=np.asarray(m);require(m.ndim==2 and m.shape[0]==5 and np.isfinite(m).all(),'Invalid rotation margins')
    s=np.sort(m,axis=0)[2];require(np.array_equal(s>0,(m>0).sum(0)>=3),'Vote parity');return s

def metric(y,p,g):
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum());pd_=tp/(tp+fn);pfa=fp/(fp+tn)
    dr=[p[g==k].mean() for k in np.unique(g[y])];bg=[p[g==k].mean() for k in np.unique(g[~y])]
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,PD=pd_,PFA=pfa,BA=(pd_+1-pfa)/2,accuracy=(tp+tn)/len(y),macro_PD=float(np.mean(dr)),macro_PFA=float(np.mean(bg)),worst_PD=float(min(dr)),worst_PFA=float(max(bg)),all_ok=bool(pd_>=.99 and pfa<=.05 and max(bg)<=.10))

def pairs(y,dec):
    rows=[]
    for ref in REFERENCES:
        if ref not in dec:continue
        a=dec[ref]
        for n,b in dec.items():
            if n==ref:continue
            rows.append(dict(reference=ref,model=n,recovered_FN=int((y&~a&b).sum()),lost_TP=int((y&a&~b).sum()),new_FP=int((~y&~a&b).sum()),removed_FP=int((~y&a&~b).sum())))
    return pd.DataFrame(rows)

def bootstrap(y,g,dec,nboot=4000):
    rng=np.random.default_rng(42);ids=[np.unique(g[y]),np.unique(g[~y])];draws=[rng.integers(len(k),size=(nboot,len(k))) for k in ids];rates={}
    for n,p in dec.items():
        a=[]
        for kk,dd in zip(ids,draws):
            size=np.array([(g==k).sum() for k in kk]);hits=np.array([(p&(g==k)).sum() for k in kk]);a.append(hits[dd].sum(1)/size[dd].sum(1))
        rates[n]=np.column_stack([a[0],a[1],(a[0]+1-a[1])/2])
    out=[]
    for n,z in rates.items():
        for ref in ['']+(['Depth4_cal2'] if 'Depth4_cal2' in rates and n!='Depth4_cal2' else []):
            v=z if not ref else z-rates[ref]
            for j,k in enumerate(['PD','PFA','BA']):
                lo,hi=np.quantile(v[:,j],[.025,.975]);out.append(dict(model=n,reference=ref,metric=k,lower=lo,upper=hi))
    return pd.DataFrame(out)

def selftest():
    m=np.array([[0,1,1],[-1,1,1],[1,1,0],[1,-1,0],[0,0,1]])
    np.testing.assert_array_equal(vote_margin(m)>0,[False,True,True])
    y=np.array([1,1,0,0],bool);g=np.array(['d','d','b','b']);p=np.array([1,0,0,1],bool);q=metric(y,p,g);require(q['FN']==q['FP']==1 and q['BA']==.5,'Metric error')
    d={'Recovery4':p,'Depth4_cal2':y};r=pairs(y,d).iloc[0];require(r.recovered_FN==r.removed_FP==1 and r.lost_TP==r.new_FP==0,'Paired error');require(len(bootstrap(y,g,d,20))==9,'Bootstrap error')
    v=pd.DataFrame(dict(filename=['a','b'],label=['drone','background'],group=['d','b'],partition='test'));require(align(v,v.iloc[::-1]).equals(v),'Alignment error')
    print('Consolidated metric, alignment, strict voting and group bootstrap checks: PASS',flush=True)

def plots(met,groups,dec,scores,y,ev,show):
    names=[n for n in PRIMARY if n in dec];ix=met.set_index('model').loc[names]
    fig,ax=plt.subplots(1,2,figsize=(15,6),layout='constrained')
    for j,(n,r) in enumerate(ix.iterrows(),1):
        for a,k in zip(ax,['PFA','worst_PFA']):
            a.scatter(100*r[k],100*r.PD,label=f'{j}: {n}');a.annotate(str(j),(100*r[k],100*r.PD),xytext=(4,4+4*(j%3)),textcoords='offset points')
    for a,k,t in zip(ax,['Pooled PFA','Worst group PFA'],[5,10]):a.axvline(t,c='k',ls='--');a.axhline(99,c='k',ls=':');a.set(xlabel=k+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('ITU test — pre-frozen reference points (post-test extension)');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(15,8),layout='constrained')
    for a,lab in zip(ax,['drone','background']):
        z=groups[groups.label==lab].pivot(index='group',columns='model',values='rate')[names]*100;z.index=[k.split('_')[-1] for k in z.index];z.plot.bar(ax=a,rot=0);a.set(title=lab,ylabel='Rate [%]');a.legend(ncol=4,fontsize=7)
        if lab=='background':a.axhline(5,c='k',ls='--');a.axhline(10,c='k',ls=':')
    fig.savefig(OUT/'02_group_rates.png',dpi=150)
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
    for n in names:
        if n not in scores:continue
        x,z=ev.roc(y,scores[n]);ax.plot(100*x,100*z,label=f'{n}: {ev.auc(y,scores[n]):.4f}')
        r=ix.loc[n];ax.scatter(100*r.PFA,100*r.PD,s=24)
    ax.axvline(5,c='k',ls='--');ax.set(xlim=(0,20),ylim=(0,101),xlabel='PFA [%]',ylabel='PD [%]',title='Descriptive ROC — no threshold selection');ax.legend(fontsize=8);fig.savefig(OUT/'03_roc.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(14,9),layout='constrained');ix[['FN','FP']].plot.bar(ax=ax[0],rot=25);ax[0].set_ylabel('Errors (clips)');(100*ix[['PD','BA']]).plot.bar(ax=ax[1],rot=25);ax[1].set_ylabel('Rate [%]');fig.savefig(OUT/'04_errors.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--check-only',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();selftest()
    if a.self_test:return
    require(a.threads>0,'Invalid thread count');require(not OUT.exists(),'Output already exists; preserve the first evaluation')
    import torch,joblib
    import evaluate_final_test as old
    import finalize_gradient_boosting_validation as gb
    import finalize_cnn_validation as c
    import finalize_itu_cnn_validation as itu
    import finalize_hybrid_cnn_validation as hy
    torch.set_num_threads(a.threads);t0=time.perf_counter();h={};ev=old.ev;ex=old.ex;lv=old.lv;sv=old.sv;rf=old.rf
    def bundle(path,kind=None):
        add(h,path,HASHES.get(kind));b=read(path);require(b['test_access'] is False,'Invalid freeze access flag')
        for k,v in b.get('inputs_sha256',b.get('source_sha256',{})).items():add(h,ROOT/k,v)
        return b
    def selected(folder,key,winner,path):
        p=folder/'selection.json';add(h,p);s=read(p);require(s[key]==winner and s['config_sha256']==sha(path),'Selection mismatch: '+key);return s
    def neural(mod,kind,key,winner):
        b=bundle(mod.CFG,kind);s=selected(mod.OUT,key,winner,mod.CFG);add(h,mod.OUT/'freeze.sha256');require((mod.OUT/'freeze.sha256').read_text().strip()==sha(mod.CFG),'Neural freeze SHA mismatch');require(b['torch']==str(torch.__version__),'Torch mismatch')
        if 'numpy' in b:require(b['numpy']==np.__version__ and b['librosa']==itu.b.librosa.__version__,'Frontend version mismatch')
        require([r['fold'] for r in b['rotations']]==list(range(1,6)),'Rotation identity')
        for p,v in b['checkpoint_sha256'].items():add(h,mod.OUT/p,v)
        return b
    # Original frozen configurations and verified validation parity.
    cfg,lm,sm,fm,plan,h0=old.preflight();
    for p,v in h0.items():add(h,p,v)
    lp=lv.OUT/'frozen_logistic_candidates.json';lb=bundle(lp,'Logistic');logmodels=lb['models']
    sb=bundle(sv.OUT/'frozen_svm_candidates.json','SVM');svmodels={n:sv.canonical(m) for n,m in sb['models'].items()}
    gc=gb.OUT/'frozen_gb_candidates.json';gbcfg=bundle(gc,'GB');gs=selected(gb.OUT,'selected_gb','GB_final_pool',gc);artifact=gb.OUT/'frozen_gb_models.joblib';add(h,artifact,gbcfg['artifact_sha256']);require(gs['artifact_sha256']==sha(artifact) and gbcfg['sklearn_version']==gb.base.sklearn.__version__,'GB artifact/version mismatch');gbmodels=joblib.load(artifact)
    require(set(gbmodels)==set(gbcfg['models']),'GB candidate mismatch')
    for n,cs in gbmodels.items():
        records=gbcfg['models'][n]['components'];require(len(cs)==len(records)==5,'GB component count')
        for (e,cols,th),r in zip(cs,records):require([list(k) for k in cols]==r['features'] and th==r['threshold'] and gb.gb.nodes(e)==r['nodes'],'GB component mismatch')
    cc=neural(c,'CNN','selected_cnn','Depth4_cal2');ic=neural(itu,'ITU','selected_itu','ITU_argmax');hc=neural(hy,'Hybrid','selected_hybrid','Hybrid_cal2')
    rfs={};excluded=[]
    for folder in (rf.OUT,ROOT/'results/ml_random_forest_optimization'):
        p=folder/'provisional_models.json'
        if not p.is_file():excluded.append(str(p.relative_to(ROOT)));continue
        b=bundle(p);require(b['validation_access'] is False,'RF provenance mismatch')
        for n,m in b['models'].items():require(n not in rfs,'Duplicate RF name '+n);rfs[n]=m
    require('RF_pool4' in rfs and rfs['RF_pool4']==fm,'Original RF mismatch')
    # Audit previous test archive, but do not use its outcomes to select candidates.
    complete=OLD/'completed.json';protocol=OLD/'evaluation_protocol.json';require(complete.is_file(),'Run original evaluate_final_test.py first (if not already completed)');add(h,complete);done=read(complete);add(h,protocol,done['protocol_sha256']);op=read(protocol)
    require(done['clips']==824 and done['groups']==13 and op['partition']=='test' and op['revision']==ex.base.REVISION,'Previous test provenance')
    require(op['dsp_config']==cfg and op['logistic']==lm and op['svm']==sm and op['random_forest']==fm,'Original frozen config mismatch')
    for n in ['test_features.csv','test_decisions.csv']:add(h,OLD/n,done['outputs_sha256'][n])
    # Explicit model inventory before scoring.
    cnnnames=list(c.SPECS);itunames=['ITU_'+p for p in itu.POLICIES];hynames=list(hy.NAMES)
    families={**{n:'DSP' for n in ev.NAMES},**{n:'Logistic' for n in logmodels},**{n:'SVM' for n in svmodels},**{n:'RF' for n in rfs},**{n:'GB' for n in gbmodels},**{n:'CNN' for n in cnnnames},**{n:'ITU reference' for n in itunames},**{n:'Hybrid' for n in hynames}}
    require(len(families)==sum(map(len,[ev.NAMES,logmodels,svmodels,rfs,gbmodels,cnnnames,itunames,hynames])),'Duplicate model names')
    manifest=ex.manifest();v=manifest.loc[manifest.partition.eq('test'),META].sort_values('filename').reset_index(drop=True);require(len(v)==824 and v.filename.is_unique and v.group.nunique()==13 and v.label.value_counts().to_dict()=={'drone':674,'background':150} and not set(v.group)&set(manifest.loc[~manifest.partition.eq('test'),'group']),'Test identity mismatch')
    checks=ex.base.load_checksums();require(all(n in checks and (ROOT/'data/itu'/n).is_file() for n in v.filename),'Missing test audio; restore original dataset WAVs')
    add(h,Path(__file__));verify(h);print(f'All frozen bundles and input hashes: PASS. {len(families)} model policies; {len(v)} test clips.',flush=True)
    if excluded:print('Unavailable optional RF archives:',excluded,flush=True)
    if a.check_only:print('Preflight only: no test feature parsing or test inference.');return
    OUT.mkdir(parents=True,exist_ok=False);lock=OUT/'protocol.json';write(lock,dict(scope='post-test comparative benchmark; no fit or selection',families=families,highlighted=PRIMARY,optional_missing=excluded,targets={'PD_min':.99,'PFA_max':.05,'worst_PFA_max':.10},inputs_sha256={str(p.relative_to(ROOT)):z for p,z in h.items()},test_audio_expected_sha256={n:checks[n] for n in v.filename},strict_threshold=True,bootstrap_reps=4000,bootstrap_seed=42));lh=sha(lock);print('TEST PROTOCOL SHA256:',lh,flush=True)
    # Reuse original checksum-locked feature cache. Verify raw audio for every clip below.
    d=align(v,pd.read_csv(OLD/'test_features.csv',float_precision='round_trip'));raw={n:d[n].to_numpy(float) for n in plan};prep={n:d[n].to_numpy(float) for n in ex.audit.CANDIDATES};vals={**raw,**prep};flat_specs=[tuple(s) for s in lb['feature_specs']];flat_missing=[s for s in flat_specs if gb.fl.name(s) not in d];
    for s in flat_specs:
        n=gb.fl.name(s);vals[n]=d[n].to_numpy(float) if n in d else np.empty(len(v))
    wanted=list(dict.fromkeys([tuple(k) for cs in gbmodels.values() for _,cols,_ in cs for k in cols]+[tuple(k) for m in rfs.values() for k in m['features'] if isinstance(k,list)]))
    cache={k:k[1] for k in gb.SIX if k[1] in vals};missing=[k for k in wanted if k not in cache];Z=np.empty((len(v),len(wanted)));extra_ix=[wanted.index(k) for k in missing]
    X={'mel':np.empty((len(v),128,83),np.float32),'filtered':np.empty((len(v),128,83),np.float32)};I=np.empty((len(v),128,32),np.float32)
    audit_idx=set(v.groupby('group').head(1).index);audiohash={};pcm_clips=[]
    for j,n in enumerate(v.filename):
        pcm,ah=hy.audio(n,checks);audiohash[n]=ah;pcm_clips.append(pcm);x=pcm.astype(np.float64)/32768
        if flat_missing:
            for k,z in lv.extract_selected(x,flat_missing).items():vals[k][j]=z
        if missing:Z[j,extra_ix]=gb.extract(x,missing)
        X['mel'][j]=c.b.logmel(x);X['filtered'][j]=c.dual.acf(x,True);I[j]=hy.frontend(pcm,'ITU')
        if j in audit_idx:
            rr,pp=ex.extract(x,plan);ff=lv.extract_selected(x,flat_specs)
            for k,z in {**rr,**pp,**ff}.items():np.testing.assert_allclose(z,vals[k][j],rtol=1e-10,atol=1e-8,err_msg='Raw feature parity '+k+' '+n)
        if (j+1)%100==0 or j+1==len(v):print(f'Test raw audio and additional features {j+1}/{len(v)}',flush=True)
    for k,n in cache.items():
        if k in wanted:Z[:,wanted.index(k)]=vals[n]
    require(np.isfinite(Z).all() and all(np.isfinite(q).all() for q in vals.values()),'Nonfinite features');print('13-group original feature/audio regression: PASS',flush=True)
    margins,dec=ev.predict_all(cfg,raw,prep);scores={'V1':margins['Overall'],'Recovery4':np.maximum(margins['Overall'],np.minimum(margins['Temporal'],margins['mid_relative_above500_all']))};scores['Both4_primary']=scores['Recovery4'].copy()
    for n,m in logmodels.items():scores[n]=lv.score(vals,m)-m['threshold'];dec[n]=scores[n]>0
    for n,m in svmodels.items():scores[n]=sv.score(m,vals)-m['threshold'];dec[n]=scores[n]>0
    for n,m in rfs.items():
        A=np.column_stack([Z[:,wanted.index(tuple(k))] if isinstance(k,list) else vals[k] for k in m['features']]);scores[n]=rf.portable_score(m,A)-m['threshold'];dec[n]=scores[n]>0
    for n,cs in gbmodels.items():scores[n]=gb.ensemble_margin(cs,Z,wanted,gbcfg['models'][n]['settings']['vote']);dec[n]=scores[n]>0
    # All rotations and policies reuse frozen margins; no test label passed to any predictor.
    rotations={n:[] for n in cnnnames+itunames+hynames}
    for r in cc['rotations']:
        z={k:c.infer(X,torch.load(c.OUT/p,map_location='cpu',weights_only=True)) for k,p in r['checkpoints'].items()}
        for n,cf in r['candidates'].items():rotations[n].append(c.margin(z,cf))
        print(f'CNN test rotation {r["fold"]}/5 complete',flush=True)
    for r in ic['rotations']:
        z=itu.infer(I,torch.load(itu.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for p in itu.POLICIES:rotations['ITU_'+p].append(z-r['thresholds'][p])
        print(f'ITU test rotation {r["fold"]}/5 complete',flush=True)
    for r in hc['rotations']:
        z=hy.infer(I,torch.load(hy.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for l,n in zip(hy.LIMITS,hy.NAMES):rotations[n].append(z-r['thresholds'][str(int(100*l))])
        print(f'Hybrid test rotation {r["fold"]}/5 complete',flush=True)
    for n,m in rotations.items():scores[n]=vote_margin(m);dec[n]=scores[n]>0
    require(set(dec)==set(families),'Model inventory mismatch');require(all(np.isfinite(z).all() and np.array_equal(z>0,dec[n]) for n,z in scores.items()),'Score/decision mismatch')
    prev=align(v,pd.read_csv(OLD/'test_decisions.csv')); 
    for n in old.NAMES:np.testing.assert_array_equal(dec[n],strict_bool(prev[n]),err_msg='Earlier test decision mismatch '+n)
    print('All six historical test decisions reproduced exactly: PASS',flush=True)
    # Labels enter only now for metric calculation (manifest identity checks above excepted).
    y=v.label.eq('drone').to_numpy();g=v.group.to_numpy();rows=[];groups=[];rr=[]
    for n in families:
        p=dec[n];row=dict(model=n,family=families[n],role='highlighted' if n in PRIMARY else 'secondary',**metric(y,p,g),AUC=ev.auc(y,scores[n]) if n in scores else np.nan)
        if n in cc['networks']:row.update(networks=cc['networks'][n],parameters=cc['model_parameters'][n])
        elif n in itunames:row.update(networks=5,parameters=5*ic['parameters_per_network'])
        elif n in hynames:row.update(networks=5,parameters=5*hc['parameters_per_network'])
        elif n in gbmodels:row.update(features=gbcfg['models'][n]['features'],tree_nodes=gbcfg['models'][n]['nodes'])
        elif n in rfs:row.update(features=len(rfs[n]['features']),trees=len(rfs[n]['trees']),tree_nodes=sum(len(t['left']) for t in rfs[n]['trees']))
        elif n in logmodels:row.update(features=len(logmodels[n]['features']))
        elif n in svmodels:row.update(features=len(svmodels[n]['features']),support_vectors=svmodels[n].get('n_support',0))
        rows.append(row)
        for k in sorted(set(g)):
            mask=g==k;groups.append(dict(model=n,group=k,label=v.loc[mask,'label'].iloc[0],clips=int(mask.sum()),rate=float(p[mask].mean()),errors=int((p[mask]!=y[mask]).sum())))
        if n in rotations:
            for j,s in enumerate(rotations[n],1):rr.append(dict(model=n,fold=j,**metric(y,s>0,g)))
    met=pd.DataFrame(rows);gr=pd.DataFrame(groups);pa=pairs(y,dec);ci=bootstrap(y,g,dec);timing,timing_raw=hy.benchmark(v,pcm_clips,dec,hc);verify(h);require(sha(lock)==lh,'Protocol changed')
    v.assign(**dec).to_csv(OUT/'test_decisions.csv',index=False);np.savez_compressed(OUT/'test_scores.npz',filename=v.filename.to_numpy(str),**scores);np.savez_compressed(OUT/'rotation_margins.npz',filename=v.filename.to_numpy(str),**{n:np.stack(m) for n,m in rotations.items()});np.savez_compressed(OUT/'additional_features.npz',filename=v.filename.to_numpy(str),family=np.array([k[0] for k in wanted]),feature=np.array([k[1] for k in wanted]),scores=Z)
    for n,q in [('test_metrics',met),('group_rates',gr),('paired_changes',pa),('group_bootstrap',ci),('rotation_metrics',pd.DataFrame(rr)),('cnn_latency_summary',timing),('cnn_latency_samples',timing_raw)]:q.to_csv(OUT/(n+'.csv'),index=False)
    write(OUT/'audio_sha256.json',audiohash);plots(met,gr,dec,scores,y,ev,False);verify(h);write(OUT/'completed.json',dict(protocol_sha256=lh,models=len(families),clips=len(v),post_test_exploratory=True,outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
    cols=['model','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','all_ok','AUC'];print('\nALL FROZEN ITU TEST RESULTS (post-test comparison; no selection)\n'+met[cols].round(4).to_string(index=False));print('\nPAIRED VS DEPTH4\n'+pa[pa.reference=='Depth4_cal2'].to_string(index=False));print('\nGROUP RATES — highlighted policies\n'+gr.pivot(index='group',columns='model',values='rate')[[n for n in PRIMARY if n in dec]].round(4).to_string());print('\nCPU LATENCY — raw PCM in memory, five-network pipelines\n'+timing.round(3).to_string(index=False));print(f'\nSaved {OUT}; elapsed {time.perf_counter()-t0:.1f}s. No refit or threshold changes. Frozen inputs unchanged.',flush=True)
    if not a.no_show:
        for p in sorted(OUT.glob('*.png')):
            fig,ax=plt.subplots(figsize=(14,7));ax.imshow(plt.imread(p));ax.axis('off');fig.tight_layout()
        plt.show()

if __name__=='__main__':main()
