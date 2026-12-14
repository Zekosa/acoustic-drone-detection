"""Freeze shortlisted logistic models and evaluate validation once. No model fitting.
Run from project root: python finalize_logistic_validation.py [--no-show]
Requires prior flatness optimization and frozen DSP validation outputs.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import optimize_spectral_flatness_ml as fl
import compare_dsp_ml_residuals as audit
import evaluate_frozen_dsp_validation as ev
import train_logistic_fusion as log

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'results/ml_flatness_optimization'
OUT=ROOT/'results/ml_logistic_validation'
NAMES=('Original6','Raw_replace4','Multiband4','Robust4')
ANCHORS=list(audit.FEATURES)
EXPECTED={'Original6':(3086,30),'Raw_replace4':(3104,27),'Multiband4':(3077,20),'Robust4':(3106,33)}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def digest(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')

def verify(h):
    for p,v in h.items(): req(digest(p)==v,f'Input changed: {p}')

def compact(m,names):
    ids=m['cols']; feats=[names[i] for i in ids]
    req(feats==m['features'] and len(set(feats))==len(feats),'Model feature mapping mismatch')
    req(len(ids)==len(m['center'])==len(m['scale'])==len(m['weights']),'Invalid model dimensions')
    q={k:m[k] for k in ('center','scale','weights','bias','threshold','selection')}
    q['features']=feats
    req(np.isfinite(np.r_[q['center'],q['scale'],q['weights'],q['bias'],q['threshold']]).all() and min(q['scale'])>0,'Invalid parameters')
    return q

def score(d,m):
    X=np.asfortranarray(np.column_stack([d[k] for k in m['features']]));return ((X-np.array(m['center']))/np.array(m['scale']))@np.array(m['weights'])+m['bias']

def extract_selected(x,wanted):
    cache={};out={}
    for spec in wanted:
        n,o,mode,lo,hi,stat=spec
        if (n,o) not in cache:
            f,_,P=fl.psd(x,n,o);cache[n,o]=(f,fl.versions(P,n))
        f,versions=cache[n,o];Q=versions[fl.MODES.index(mode)];v=fl.flat_trace(Q[(f>=lo)&(f<hi)])
        z=v.mean() if stat=='mean' else np.quantile(v,{'median':.5,'p25':.25,'p75':.75}[stat])
        out[fl.name(spec)]=float(z)
    req(np.isfinite(list(out.values())).all(),'Invalid flatness output')
    return out

def selftest():
    rng=np.random.default_rng(42);x=rng.normal(size=fl.FS)+np.sin(2*np.pi*245*np.arange(fl.FS)/fl.FS)
    spec=[fl.ORIG,(512,75,'raw',100,500,'p75'),(1024,50,'local_whiten',150,500,'mean'),(4096,75,'temporal_floor',100,750,'p25')]
    out=extract_selected(x,spec);full=fl.extract(x)
    np.testing.assert_allclose([out[fl.name(s)] for s in spec],[full[fl.SPEC.index(s)] for s in spec],rtol=0,atol=1e-12)
    m=dict(features=['a','b'],center=[1.,2.],scale=[2.,4.],weights=[3.,-1.],bias=.5,threshold=.5)
    s=score({'a':np.array([1.,3.]),'b':np.array([2.,6.])},m)
    np.testing.assert_allclose(s,[.5,2.5]);req(np.array_equal(s>m['threshold'],[False,True]),'Strict threshold test')
    print('Selected-feature numerical parity and strict threshold: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args()
    selftest()
    if args.self_test:return
    start=time.perf_counter();req(not OUT.exists(),f'{OUT} exists; preserve the first evaluation. Rename it before intentional rerun.')
    manifest=ev.extraction.manifest();train=manifest[manifest.partition.eq('train')]
    d,_,A,_,paths,h=audit.load(ROOT);audit.aligned(d,train,audit.KEYS[:3])
    req(A.shape==(3844,5),'Anchor count mismatch'); y=d.label.eq('drone').to_numpy();g=d.group.to_numpy()
    source=SRC/'provisional_full_models.json';archive=SRC/'flatness_scores.npz';prov=SRC/'audio_provenance.json';met=SRC/'metrics.csv'
    initial={paths[k]:v for k,v in h.items()};initial.update({q:digest(q) for q in (source,archive,prov,met,ROOT/'data/manifest.csv',ROOT/'data/itu/SHA256SUMS',Path(fl.__file__),Path(__file__))})
    with np.load(archive,allow_pickle=False) as z:
        fn=z['filename'].tolist();names=z['feature'].tolist();F=z['scores'];sig=str(z['signature'].item())
    provenance=json.loads(prov.read_text(encoding='utf-8'))
    req(sig==hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest(),'Flatness archive provenance mismatch')
    req(provenance['script']==digest(Path(fl.__file__)) and provenance['manifest']==digest(ROOT/'data/manifest.csv'),'Extraction source changed')
    req(fn==d.filename.tolist()==provenance['filename'] and names==[fl.name(s) for s in fl.SPEC]==provenance['features'],'Flatness IDs or feature order mismatch')
    req(F.shape==(len(d),len(names)) and np.isfinite(F).all(),'Invalid flatness matrix')
    allnames=ANCHORS+names;full=json.loads(source.read_text(encoding='utf-8'));nested=pd.read_csv(met).set_index('model')
    models={};rows=[];raw=dict(zip(allnames,np.column_stack([A,F]).T))
    for n in NAMES:
        req((int(nested.loc[n,'TP']),int(nested.loc[n,'FP']))==EXPECTED[n],f'Nested count mismatch {n}')
        m=compact(full[n],allnames);s=score(raw,m);pred=s>m['threshold'];limit=float(m['selection']['limit'])
        np.testing.assert_allclose(m['threshold'],np.sort(s[~y])[::-1][int(np.floor(limit*(~y).sum()+1e-10))],rtol=0,atol=1e-9)
        req(int((pred&~y).sum())<=int(np.floor(limit*(~y).sum()+1e-10)),'Training calibration cap exceeded')
        models[n]=m;rows.append(dict(model=n,features=len(m['features']),**audit.metrics(y,pred,g)))
    wanted=[s for s in fl.SPEC if fl.name(s) in {k for m in models.values() for k in m['features']}]
    req(len(wanted)>0,'No flatness features selected')
    checksums=ev.extraction.base.load_checksums()
    # Verify selected flatness extraction on one training clip per source group.
    for i in [int(v[0]) for v in d.groupby('group',sort=True).indices.values()]:
        x=ev.extraction.read_verified(d.filename.iloc[i],checksums);v=extract_selected(x,wanted)
        np.testing.assert_allclose(list(v.values()),[F[i,names.index(k)] for k in v],atol=1e-8,rtol=0)
    print('Training archive, full-fit threshold and 30-clip selected-feature regression: PASS')
    verify(initial)
    OUT.mkdir(parents=True,exist_ok=False)
    frozen=OUT/'frozen_logistic_candidates.json'
    write_json(frozen,dict(models=models,feature_specs=[list(s) for s in wanted],inputs_sha256={str(q.relative_to(ROOT)):v for q,v in initial.items()},validation_rule='Highest pooled PD among logistic candidates with FP <= 7/150; ties: worst PD, lower FP, fewer features, name.',test_access=False))
    fh=digest(frozen);print('\nFROZEN CONFIG SHA256:',fh,flush=True)
    print('\nAPPARENT TRAINING (not independent)\n'+pd.DataFrame(rows).round(4).to_string(index=False))
    for n,m in models.items(): print(n, ' | '.join(m['features']))
    # Only now open validation feature scores. No tuning or fitting anywhere.
    cfg,v,raw,prep,_,files=ev.load_inputs();req(not set(v.group)&set(g),'Group leakage')
    _,old=ev.predict_all(cfg,raw,prep);dsp=old['Recovery4'];yv=v.label.eq('drone').to_numpy();gv=v.group.to_numpy()
    req((int((dsp&yv).sum()),int((dsp&~yv).sum()))==(659,2),'Frozen DSP validation parity failed')
    vals={**raw,**prep};extra={fl.name(s):np.empty(len(v)) for s in wanted}
    for i,n in enumerate(v.filename):
        z=extract_selected(ev.extraction.read_verified(n,checksums),wanted)
        for k,w in z.items():extra[k][i]=w
        if (i+1)%200==0 or i+1==len(v):print(f'Validation flatness {i+1}/{len(v)}',flush=True)
    vals.update(extra);dec={'Recovery4':dsp};scores={};results=[dict(model='Recovery4',features=5,**audit.metrics(yv,dsp,gv),AUC=np.nan)]
    for n,m in json.loads(frozen.read_text(encoding='utf-8'))['models'].items():
        s=score(vals,m);scores[n]=s;dec[n]=s>m['threshold'];results.append(dict(model=n,features=len(m['features']),**audit.metrics(yv,dec[n],gv),AUC=log.auc(yv,s)))
    results=pd.DataFrame(results);results['meets_PFA']=results.FP<=7
    eligible=results[(results.model!='Recovery4')&results.meets_PFA].sort_values(['PD','worst_PD','FP','features','model'],ascending=[False,False,True,True,True]);winner=None if eligible.empty else str(eligible.iloc[0].model)
    paired=pd.DataFrame([dict(model=n,recovered_FN=int((~dsp&p&yv).sum()),lost_TP=int((dsp&~p&yv).sum()),new_FP=int((~dsp&p&~yv).sum()),removed_FP=int((dsp&~p&~yv).sum())) for n,p in dec.items()])
    groups=pd.DataFrame([dict(group=k,label=v.loc[gv==k,'label'].iloc[0],clips=int((gv==k).sum()),**{n:float(p[gv==k].mean()) for n,p in dec.items()}) for k in sorted(set(gv))])
    verify(initial);ev.verify(files);req(digest(frozen)==fh,'Frozen config changed')
    results.to_csv(OUT/'validation_metrics.csv',index=False);paired.to_csv(OUT/'paired_changes.csv',index=False);groups.to_csv(OUT/'validation_groups.csv',index=False)
    v[ev.META].assign(**dec,**{n+'_logit':s for n,s in scores.items()}).to_csv(OUT/'validation_decisions.csv',index=False)
    np.savez_compressed(OUT/'validation_flatness_scores.npz',filename=v.filename.to_numpy(dtype=str),feature=np.array(list(extra)),scores=np.column_stack(list(extra.values())))
    write_json(OUT/'selection.json',dict(logistic_candidate=winner,config_sha256=fh,test_access=False,validation_role='model selection; not independent final performance'))
    print('\nVALIDATION (selection only)\n'+results.round(4).to_string(index=False));print('\nPAIRED VS RECOVERY4\n'+paired.to_string(index=False));print('\nGROUP RATES\n'+groups.round(4).to_string(index=False));print('\nSELECTED LOGISTIC:',winner or 'None meets 5% PFA')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for r in results.itertuples():ax.scatter(100*r.PFA,100*r.PD);ax.annotate(r.model,(100*r.PFA,100*r.PD),xytext=(5,5),textcoords='offset points')
    ax.axvline(5,color='k',ls='--');ax.set(xlabel='PFA [%]',ylabel='PD [%]',title='Frozen logistic candidates vs DSP — validation');fig.savefig(OUT/'validation_operating_points.png',dpi=150)
    print('Saved:',OUT,'Elapsed:',round(time.perf_counter()-start,2),'s. No test audio or features read. No fitting or threshold changes.')
    if not args.no_show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
