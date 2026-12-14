"""Freeze final GB policies using training only, then evaluate on validation.
Post-test exploratory extension; never reads test audio, features or results.
Run from repo root: python finalize_gradient_boosting_validation.py
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import optimize_gradient_boosting as opt
import train_gradient_boosting as gb
import train_svm_fusion as base
import train_random_forest_fusion as rf
import evaluate_frozen_dsp_validation as ev
import finalize_logistic_validation as lv
import finalize_svm_validation as sv
import optimize_spectral_flatness_ml as fl
import optimize_frequency_bands as bands
import investigate_spectral_shape as shape
import investigate_spectral_dynamics as dyn
import optimize_temporal_features as temp
import optimize_harmonic_features as harm
import optimize_autocorrelation_features as acf
import build_training_features as orig
import investigate_interference_mitigation as prepmod

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'results/ml_gradient_boosting_optimization'
OUT=ROOT/'results/ml_gradient_boosting_validation'
SVM=ROOT/'results/ml_svm_validation'
REQ=base.req
POLICIES=opt.POLICIES
EXPECTED={'GB_final_pool':(3116,24),'GB_final_robust':(3104,18),'GB_final_six':(3086,17),'GB_final_expanded':(3097,17)}
REFS={'Recovery4':(659,2),'Original6':(664,4),'linear_6':(666,3),'rbf_5':(666,5),'rbf_pool4':(666,1)}
RULE='Among GB candidates with pooled PFA <= 5% and every background group PFA <= 10%, maximize pooled PD, then worst drone-group PD, then minimize FP, unique feature count, total nodes, then name. No eligible model means no selected GB.'
SIX=tuple([*opt.bank.ANCHORS,('shape',base.FEATURES[-1])])
MODULES={'band':bands,'shape':shape,'dynamics':dyn,'temporal':temp,'harmonic':harm,'acf':acf,'original':orig,'prep':prepmod}

def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def add(h,p):
    z=base.digest(p);REQ(p not in h or h[p]==z,f'Hash mismatch {p}');h[p]=z

def counts(y,p):return int((y&p).sum()),int((~y&p).sum())

def extract(x,keys):
    out={}
    for fam in sorted({k[0] for k in keys}):
        wanted=[k for k in keys if k[0]==fam];m=MODULES[fam]
        if fam=='original':v=m.extract_features(x)
        elif fam=='prep':v=m.scores(x)
        else:
            special=(fam,base.FEATURES[-1]);normal=[k for k in wanted if k!=special]
            v={}
            if normal:
                z=m.vectorize(m.extract(x)) if fam=='band' else m.extract(x)
                v.update({k[1]:float(z[m.NAMES.index(k[1])]) for k in normal})
            if special in wanted:v.update(lv.extract_selected(x,[fl.ORIG]))
        for k in wanted:out[k]=float(v[k[1]])
    z=np.array([out[k] for k in keys]);REQ(np.isfinite(z).all(),'Invalid selected features');return z

def ensemble_margin(components,X,keys,vote):
    return opt.combine([gb.raw(e,X[:,[keys.index(tuple(k)) for k in cols]])-t for e,cols,t in components],vote)

def select(m):
    q=m[m.model.isin(POLICIES)&m.pooled_ok&m.worst_ok]
    if q.empty:return None
    return str(q.sort_values(['PD','worst_PD','FP','features','nodes','model'],ascending=[False,False,True,True,True,True]).iloc[0].model)

def fit_candidates(X,y,g,f,keys,S=opt.SPECS,C=opt.CAL,policies=POLICIES):
    folds=tuple(sorted(set(f)));eng=opt.Engine(X,y,g,f,S,C);rows=eng.search(folds)
    models={};meta={};cache={}
    for name,p in policies.items():
        q=opt.choose(rows,*p);s,c=q['spec'],q['cal'];components=[];records=[]
        for k in folds:
            allowed=tuple(j for j in folds if j!=k);tr=f!=k;ca=f==k
            REQ(not set(g[tr])&set(g[ca]),'Group overlap')
            if (allowed,s) not in cache:
                cols=eng.columns(allowed,s[-1]);e=opt.fit(X[tr][:,cols],y[tr],g[tr],s);cache[allowed,s]=(e,cols)
            e,cols=cache[allowed,s];t=rf.calibrate(gb.raw(e,X[ca][:,cols]),y[ca],g[ca],c[:2]);fk=[keys[j] for j in cols]
            components.append((e,fk,t));records.append(dict(calibration_fold=int(k),fit_folds=list(map(int,allowed)),features=[list(v) for v in fk],threshold=t,nodes=gb.nodes(e)))
        models[name]=components;meta[name]=dict(settings=opt.info(s,c),components=records,selection_CV={k:float(q[k]) for k in ('PD','PFA','worst_PD','worst_PFA')},features=len(set(k for _,cols,_ in components for k in cols)),nodes=sum(gb.nodes(e) for e,_,_ in components))
    return models,meta

def selftest():
    rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),40);y=np.tile(np.repeat([False,True],20),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),16))+y[:,None];keys=[('toy',str(i)) for i in range(16)]
    S=[(1,8,.1,2,1.,'balanced','six'),(2,10,.1,2,.75,'balanced','expanded10')];C=[(.04,None,'majority'),(.04,None,'all')]
    m,a=fit_candidates(X,y,g,f,keys,S,C);REQ(len(m)==4,'Candidate count')
    for n,cs in m.items():
        z=ensemble_margin(cs,X,keys,a[n]['settings']['vote']);votes=np.stack([gb.raw(e,X[:,[keys.index(k) for k in cols]])>t for e,cols,t in cs]);p=votes.all(0) if a[n]['settings']['vote']=='all' else votes.sum(0)>len(cs)/2;np.testing.assert_array_equal(z>0,p)
        REQ(len(cs)==5 and all(c['calibration_fold'] not in c['fit_folds'] for c in a[n]['components']),'Invalid split')
    x=rng.normal(size=orig.FS)*.01;keys=list(SIX)+[('band',bands.NAMES[0]),('shape',shape.NAMES[0]),('dynamics',dyn.NAMES[0]),('original','rms_dbfs')];z=extract(x,keys);REQ(z.shape==(len(keys),),'Extractor shape')
    print('GB freeze checks (five components, group isolation, strict voting, raw extractor): PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();selftest()
    if args.self_test:return
    start=time.perf_counter();REQ(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning')
    d,X,keys,_,h=opt.load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);gb.audit_groups(y,g,f);REQ((len(y),int(y.sum()),int((~y).sum()))==(3844,3144,700),'Training counts');REQ(tuple(keys[:6])==SIX,'Six-feature mapping mismatch')
    for name in ('provenance.json','outer_decisions.csv','metrics.csv','outer_selections.csv','inner_search.csv'):add(h,SRC/name)
    p=read(SRC/'provenance.json');REQ(p['validation_access'] is False and p['test_access'] is False and p['full_deployment_fit'] is False,'Unexpected provenance');REQ(p['script_sha256']==base.digest(Path(opt.__file__)) and p['sklearn_version']==base.sklearn.__version__,'Optimization code/version mismatch')
    for k,v in p['inputs_sha256'].items():add(h,ROOT/k);REQ(h[ROOT/k]==v,f'Prior input changed {k}')
    prior=base.audit.aligned(d,pd.read_csv(SRC/'outer_decisions.csv'));met=pd.read_csv(SRC/'metrics.csv').set_index('model')
    for n,c in EXPECTED.items():REQ(counts(y,base.audit.binary(prior[n]))==c and (int(met.loc[n,'TP']),int(met.loc[n,'FP']))==c,f'Development count mismatch {n}')
    for m in [opt,gb,base,rf,ev,lv,sv,fl,opt.bank,opt.sf,*MODULES.values()]:add(h,Path(m.__file__))
    for p in (Path(__file__),ROOT/'data/manifest.csv',ROOT/'data/itu/SHA256SUMS'):add(h,p)
    print('Training provenance and nested GB counts: PASS. Selecting deployment settings using training folds only.',flush=True)
    models,meta=fit_candidates(X,y,g,f,keys);wanted=list(dict.fromkeys(k for cs in models.values() for _,cols,_ in cs for k in cols));ix=[keys.index(k) for k in wanted]
    checksums=ev.extraction.base.load_checksums()
    for i in [int(v[0]) for v in d.groupby('group',sort=True).indices.values()]:
        z=extract(ev.extraction.read_verified(d.filename.iloc[i],checksums),wanted);np.testing.assert_allclose(z,X[i,ix],rtol=1e-10,atol=1e-8,err_msg=f'Selected feature parity {d.filename.iloc[i]}')
    print('Selected-feature audio regression, one clip per training group: PASS',flush=True)
    ev.verify(h);OUT.mkdir(parents=True,exist_ok=False)
    artifact=OUT/'frozen_gb_models.joblib';joblib.dump(models,artifact,compress=3);artifact_hash=base.digest(artifact)
    config=OUT/'frozen_gb_candidates.json';write(config,dict(models=meta,artifact_sha256=artifact_hash,inputs_sha256={str(k.relative_to(ROOT)):v for k,v in h.items()},selection_rule=RULE,post_test_exploratory=True,validation_used_for_fitting=False,test_access=False,sklearn_version=base.sklearn.__version__));fh=base.digest(config)
    models=joblib.load(artifact) # trusted local file just written above
    print('FROZEN GB SHA256:',fh,flush=True)
    print('\nTRAINING-ONLY SETTINGS (selection CV, not independent)')
    print(pd.DataFrame([dict(model=n,**a['settings'],**a['selection_CV'],features=a['features'],nodes=a['nodes']) for n,a in meta.items()]).round(4).to_string(index=False),flush=True)
    # First validation feature access: no fitting, feature selection or calibration below.
    cfg,v,raw,prep,_,vh=ev.load_inputs();yv=v.label.eq('drone').to_numpy();gv=v.group.to_numpy();REQ((len(v),int(yv.sum()),int((~yv).sum()))==(823,673,150) and not set(g)&set(gv),'Validation split')
    for p in (SVM/'validation_decisions.csv',SVM/'selection.json',SVM/'frozen_svm_candidates.json'):add(vh,p)
    REQ(read(SVM/'selection.json')['config_sha256']==base.digest(SVM/'frozen_svm_candidates.json'),'SVM freeze mismatch')
    saved=base.audit.aligned(v,pd.read_csv(SVM/'validation_decisions.csv'),ev.META);dec={n:base.audit.binary(saved[n]) for n in REFS}
    for n,p in dec.items():REQ(counts(yv,p)==REFS[n],f'Validation reference counts {n}')
    _,old=ev.predict_all(cfg,raw,prep);np.testing.assert_array_equal(dec['Recovery4'],old['Recovery4'])
    # Reuse already verified validation columns where available; extract only missing columns.
    logarchive=ROOT/'results/ml_logistic_validation/validation_flatness_scores.npz';add(vh,logarchive)
    with np.load(logarchive,allow_pickle=False) as z:
        REQ(z['filename'].tolist()==v.filename.tolist(),'Flatness alignment');flat=z['scores'][:,z['feature'].tolist().index(base.FEATURES[-1])].copy()
    cached={k:({**raw,**prep}[k[1]] if k[1]!=base.FEATURES[-1] else flat) for k in SIX}
    missing=[k for k in wanted if k not in cached];Z=np.empty((len(v),len(wanted)))
    for j,k in enumerate(wanted):
        if k in cached:Z[:,j]=cached[k]
    if missing:
        jj=[wanted.index(k) for k in missing]
        for i,fn in enumerate(v.filename):
            Z[i,jj]=extract(ev.extraction.read_verified(fn,checksums),missing)
            if (i+1)%100==0 or i+1==len(v):print(f'Validation additional features {i+1}/{len(v)}',flush=True)
    REQ(np.isfinite(Z).all(),'Validation scores nonfinite')
    # Independent parity check for cached anchor extraction on one validation clip per group.
    for i in [int(vv[0]) for vv in v.groupby('group',sort=True).indices.values()]:
        np.testing.assert_allclose(extract(ev.extraction.read_verified(v.filename.iloc[i],checksums),wanted),Z[i],rtol=1e-10,atol=1e-8)
    scores={}
    for n,cs in models.items():scores[n]=ensemble_margin(cs,Z,wanted,meta[n]['settings']['vote']);dec[n]=scores[n]>0
    rows=[]
    for n,p in dec.items():
        r=gb.metrics(yv,p,gv);rows.append(dict(model=n,features=meta[n]['features'] if n in meta else (5 if n in ('Recovery4','rbf_5') else 6),nodes=meta[n]['nodes'] if n in meta else np.nan,**r,pooled_ok=r['PFA']<=.05+1e-12,worst_ok=r['worst_PFA']<=.10+1e-12))
    met=pd.DataFrame(rows);win=select(met);pairs=pd.DataFrame([dict(reference=b,model=n,recovered_FN=int((yv&~dec[b]&p).sum()),lost_TP=int((yv&dec[b]&~p).sum()),new_FP=int((~yv&~dec[b]&p).sum()),removed_FP=int((~yv&dec[b]&~p).sum())) for b in ('Recovery4','Original6','rbf_pool4') for n,p in dec.items() if n!=b]);groups=pd.DataFrame([dict(group=k,label=v.loc[gv==k,'label'].iloc[0],clips=int((gv==k).sum()),**{n:float(p[gv==k].mean()) for n,p in dec.items()}) for k in sorted(set(gv))])
    ev.verify(h);ev.verify(vh);REQ(base.digest(config)==fh and base.digest(artifact)==artifact_hash,'Frozen candidate changed')
    met.to_csv(OUT/'validation_metrics.csv',index=False);pairs.to_csv(OUT/'paired_changes.csv',index=False);groups.to_csv(OUT/'validation_groups.csv',index=False);v[ev.META].assign(**dec,**{n+'_margin':s for n,s in scores.items()}).to_csv(OUT/'validation_decisions.csv',index=False)
    np.savez_compressed(OUT/'validation_selected_features.npz',filename=v.filename.to_numpy(dtype=str),family=np.array([k[0] for k in wanted]),feature=np.array([k[1] for k in wanted]),scores=Z)
    write(OUT/'selection.json',dict(selected_gb=win,config_sha256=fh,artifact_sha256=artifact_hash,rule=RULE,post_test_exploratory=True,test_access=False,validation_inputs_sha256={str(k.relative_to(ROOT)):a for k,a in vh.items()}))
    print('\nVALIDATION (post-test extension; selection only)\n'+met[['model','features','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','pooled_ok','worst_ok']].round(4).to_string(index=False));print('\nPAIRED VS RBF POOL4\n'+pairs[(pairs.reference=='rbf_pool4')&pairs.model.isin(POLICIES)].to_string(index=False));print('\nGROUP RATES\n'+groups.round(4).to_string(index=False));print('\nSELECTED GB:',win or 'None satisfies both false-alarm limits')
    # Reuse plot formatting; redirect its output to this new folder only.
    sv.OUT=OUT;sv.plots(met,groups,pairs,not args.no_show)
    print(f'Saved: {OUT}; elapsed {time.perf_counter()-start:.2f}s. Frozen inputs unchanged. No test access.')

if __name__=='__main__':main()
