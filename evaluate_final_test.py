"""One locked test evaluation of frozen DSP, logistic, SVM and RF benchmark.
Run from repo root: python evaluate_final_test.py [--offline] [--no-show]
No fitting, calibration, or model selection. --check-only stops before test audio.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import finalize_svm_validation as sv
import finalize_logistic_validation as lv
import evaluate_frozen_dsp_validation as ev
import finalize_validated_dsp as dv
import train_random_forest_fusion as rf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/final_test_evaluation'
ex = ev.extraction
base = sv.base
audit = base.audit
req = sv.REQ
FEATURES = list(sv.FEATURES)
PRIMARY = ['Recovery4', 'Original6', 'rbf_5']
SECONDARY = ['linear_6', 'rbf_pool4', 'RF_pool4']
NAMES = PRIMARY + SECONDARY
VAL_COUNTS = {'Recovery4':(659,2), 'Original6':(664,4), 'rbf_5':(666,5),
              'linear_6':(666,3), 'rbf_pool4':(666,1)}
LOG_HASH = 'a872a8fc3e4e44df69d61f8674e5a7f4c3673c9be9159b4430e3d2d6e5540b61'
SVM_HASH = '18996299fbbccf183563458daaced1abe52cfe10601441a813b798d2b7ac8594'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def add(h, p, expected=None):
    actual = base.digest(p)
    req(expected is None or actual == expected, f'Hash mismatch: {p}')
    req(p not in h or h[p] == actual, f'Conflicting hash: {p}')
    h[p] = actual


def bundle(h, path, expected=None):
    add(h, path, expected)
    b = read(path)
    req(b['test_access'] is False, 'Source has accessed test')
    for key, value in b['inputs_sha256'].items():
        add(h, ROOT/key, value)
    return b


def predict(cfg, lm, sm, fm, raw, prep, flat):
    margins, ds = ev.predict_all(cfg, raw, prep)
    vals = {**raw, **prep, FEATURES[-1]:flat}
    # max/min is the continuous extension of the existing binary recovery gate.
    # It is NOT a new detector or threshold; only use it for the parity audit.
    dm = np.maximum(margins['Overall'], np.minimum(margins['Temporal'],
                   margins['mid_relative_above500_all']))
    req(np.array_equal(dm > 0, ds['Recovery4']), 'DSP recovery margin mismatch')
    ls = lv.score(vals,lm)
    scores = {'Original6':ls}
    dec = {'Recovery4':ds['Recovery4'], 'Original6':ls > lm['threshold']}
    for n,m in sm.items():
        scores[n] = sv.score(m,vals)
        dec[n] = scores[n] > m['threshold']
    X = np.column_stack([vals[k] for k in fm['features']])
    scores['RF_pool4'] = rf.portable_score(fm,X)
    dec['RF_pool4'] = scores['RF_pool4'] > fm['threshold']
    req(all(np.isfinite(s).all() for s in scores.values()), 'Invalid score')
    return {n:dec[n] for n in NAMES}, scores, dm


def preflight():
    cfg,v,raw,prep,_,h = ev.load_inputs()
    # Existing DSP export, selection and source snapshots are checked as well.
    dp = dv.OUT/'recovery4_model.json'; rp = dv.OUT/'reference_manifest.json'
    for p in (dp,rp,dv.OUT/'SHA256SUMS.json'): add(h,p)
    for k,val in read(dv.OUT/'SHA256SUMS.json').items(): add(h,dv.OUT/k,val)
    ref = read(rp)
    req(ref['selected_candidate']=='Recovery4' and ref['config_sha256']==ex.EXPECTED_HASH,'DSP selection mismatch')
    req(read(dp)==dv.export_model(cfg),'DSP runtime export differs')
    lp = lv.OUT/'frozen_logistic_candidates.json'; sp = sv.OUT/'frozen_svm_candidates.json'
    lb = bundle(h,lp,LOG_HASH); sb = bundle(h,sp,SVM_HASH)
    for folder in (lv.OUT,sv.OUT):
        for n in ('selection.json','validation_decisions.csv','validation_metrics.csv'): add(h,folder/n)
    lsel=read(lv.OUT/'selection.json'); ssel=read(sv.OUT/'selection.json')
    req(lsel['logistic_candidate']=='Original6' and lsel['config_sha256']==LOG_HASH and lsel['test_access'] is False,'Logistic selection mismatch')
    req(ssel['selected_svm']=='rbf_5' and ssel['config_sha256']==SVM_HASH and ssel['test_access'] is False,'SVM selection mismatch')
    for k,val in ssel['validation_inputs_sha256'].items(): add(h,ROOT/k,val)
    lm=lb['models']['Original6']; sm={n:sv.canonical(sb['models'][n]) for n in ('rbf_5','linear_6','rbf_pool4')}
    req(lm['features']==FEATURES,'Original6 representation mismatch')
    # RF was not validation selected. Use the existing pooled-budget model only.
    fb=bundle(h,rf.OUT/'provisional_models.json'); req(fb['validation_access'] is False,'RF validation flag')
    fm=fb['models']['RF_pool4']; req(fm['features']==FEATURES,'RF features mismatch')
    for n in ('metrics.csv','full_training_metrics.csv','outer_decisions.csv'): add(h,rf.OUT/n)
    td,X,_,th=base.load()
    for k,val in th.items(): add(h,k,val)
    yy=td.label.eq('drone').to_numpy(); fs=rf.portable_score(fm,X); pp=fs>fm['threshold']
    m=pd.read_csv(rf.OUT/'full_training_metrics.csv').set_index('model').loc['RF_pool4']
    req(sv.counts(yy,pp)==(int(m.TP),int(m.FP)),'RF full training prediction mismatch')
    rr=audit.aligned(td,pd.read_csv(rf.OUT/'outer_decisions.csv'))
    req(sv.counts(yy,audit.binary(rr.RF_pool4))==(3006,30),'RF outer predictions mismatch')
    # Validate the selected score path against all saved validation predictions.
    p=lv.OUT/'validation_flatness_scores.npz'; add(h,p)
    with np.load(p,allow_pickle=False) as z:
        req(z['filename'].tolist()==v.filename.tolist(),'Validation flatness IDs')
        flat=z['scores'][:,z['feature'].tolist().index(FEATURES[-1])].copy()
    # RF is deliberately excluded from validation evaluation (not a finalist).
    vals={**raw,**prep,FEATURES[-1]:flat}; _,ds=ev.predict_all(cfg,raw,prep)
    old=audit.aligned(v,pd.read_csv(sv.OUT/'validation_decisions.csv'),ev.META)
    y=v.label.eq('drone').to_numpy(); scores={'Original6':lv.score(vals,lm)}
    scores.update({n:sv.score(m,vals) for n,m in sm.items()})
    d={'Recovery4':ds['Recovery4'],'Original6':scores['Original6']>lm['threshold']}
    d.update({n:scores[n]>m['threshold'] for n,m in sm.items()})
    for n,pred in d.items():
        req(sv.counts(y,pred)==VAL_COUNTS[n],f'Validation counts: {n}')
        np.testing.assert_array_equal(pred,audit.binary(old[n]))
        if n in scores: np.testing.assert_allclose(scores[n],old[n+'_score'],rtol=1e-10,atol=1e-8)
    plan=ex.feature_plan(cfg)
    req(set(FEATURES[:-1]).issubset(set(plan)|set(ex.audit.CANDIDATES)),'Missing features for ML')
    req(sv.fl.name(sv.fl.ORIG)==FEATURES[-1],'Flatness mismatch')
    for p in ROOT.glob('*.py'): add(h,p)
    ev.verify(h)
    print('All freeze hashes, RF training parity and saved validation decisions: PASS',flush=True)
    return cfg,lm,sm,fm,plan,h


def rates(y,g,dec,scores):
    rows=[]; groups=[]
    for n,p in dec.items():
        m=audit.metrics(y,p,g)
        rows.append(dict(model=n,role='primary' if n in PRIMARY else 'secondary',**m,
                         pooled_ok=m['PFA']<=.05+1e-12,worst_ok=m['worst_PFA']<=.10+1e-12,
                         AUC=ev.auc(y,scores[n]) if n in scores else np.nan))
        for k in sorted(set(g)):
            ix=g==k
            groups.append(dict(model=n,group=k,label='drone' if y[ix][0] else 'background',
                               clips=int(ix.sum()),positive=int(p[ix].sum()),rate=float(p[ix].mean())))
    return pd.DataFrame(rows),pd.DataFrame(groups)


def bootstrap(y,g,dec,nboot=4000):
    # Stratified resampling of whole source groups, identical draws for all models.
    # With just three background groups this interval is descriptive and unstable.
    rng=np.random.default_rng(42); ids=[np.unique(g[y]),np.unique(g[~y])]
    draws=[rng.integers(len(k),size=(nboot,len(k))) for k in ids]
    rates={}
    for n,p in dec.items():
        parts=[]
        for kk,dd in zip(ids,draws):
            size=np.array([(g==k).sum() for k in kk]); hits=np.array([(p&(g==k)).sum() for k in kk])
            parts.append(hits[dd].sum(1)/size[dd].sum(1))
        rates[n]=np.column_stack([parts[0],parts[1],(parts[0]+1-parts[1])/2])
    out=[]
    for n,a in rates.items():
        for ref in [None]+(['Recovery4'] if n!='Recovery4' else []):
            z=a if ref is None else a-rates[ref]
            for i,k in enumerate(('PD','PFA','BA')):
                lo,hi=np.quantile(z[:,i],[.025,.975]);out.append(dict(model=n,reference=ref or '',metric=k,lower=lo,upper=hi))
    return pd.DataFrame(out)


def plots(met,groups,dec,y,scores,show):
    fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for a,key,cap in zip(ax,['PFA','worst_PFA'],[5,10]):
        for i,r in enumerate(met.itertuples(),1):
            xy=(100*getattr(r,key),100*r.PD);a.scatter(*xy,label=f'{i}: {r.model}');a.annotate(str(i),xy,xytext=(5,4+4*(i%3)),textcoords='offset points')
        a.axvline(cap,color='k',ls='--');a.set(xlabel=key+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('Final test — frozen operating points');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    for a,lab in zip(ax,['drone','background']):
        q=groups[groups.label==lab].pivot(index='group',columns='model',values='rate')[NAMES]*100
        q.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in q.index];q.plot.bar(ax=a,rot=0);a.set(title=lab,ylabel='Rate [%]');a.legend(ncol=3,fontsize=8)
        if lab=='background':a.axhline(5,color='k',ls='--');a.axhline(10,color='k',ls=':')
    fig.savefig(OUT/'02_group_rates.png',dpi=150)
    fig,ax=plt.subplots(2,3,figsize=(11,7),layout='constrained')
    for a,r in zip(ax.flat,met.itertuples()):
        v=np.array([[r.TP,r.FN],[r.FP,r.TN]]);a.imshow(v,cmap='Blues',vmin=0,vmax=int(y.sum()))
        for i,j in np.ndindex(2,2):a.text(j,i,str(v[i,j]),ha='center',va='center',color='white' if v[i,j]>y.sum()/2 else 'black')
        a.set(xticks=[0,1],xticklabels=['Drone','BG'],yticks=[0,1],yticklabels=['Drone','BG'],title=r.model,xlabel='Predicted',ylabel='Actual')
    fig.savefig(OUT/'03_confusion.png',dpi=150)
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for n,s in scores.items():
        x,z=ev.roc(y,s);ax.plot(100*x,100*z,label=f'{n}: {ev.auc(y,s):.4f}')
    ax.axvline(5,color='k',ls='--');ax.set(xlim=(0,20),ylim=(0,101),xlabel='PFA [%]',ylabel='PD [%]',title='Test ROC — descriptive only; no threshold tuning');ax.legend(fontsize=8);fig.savefig(OUT/'04_ml_roc.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')


def selftest():
    y=np.array([1,1,1,0,0,0],bool);g=np.array(['d1','d1','d2','b1','b1','b2'])
    d={'Recovery4':np.array([1,0,1,0,1,0],bool),'Original6':np.array([1,1,1,0,0,0],bool)}
    m,_=rates(y,g,d,{});req(m.iloc[0].FN==1 and m.iloc[0].FP==1 and m.iloc[1].BA==1,'Metrics test')
    b=bootstrap(y,g,d,100);req(len(b)==9 and np.isfinite(b[['lower','upper']]).all().all(),'Bootstrap test')
    sv.selftest(); print('Final metrics and paired group bootstrap: PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--check-only',action='store_true');ap.add_argument('--offline',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args()
    selftest()
    if args.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve the first evaluation.');start=time.perf_counter()
    cfg,lm,sm,fm,plan,h=preflight()
    if args.check_only:print('Preflight only. No test WAV or scores opened.');return
    manifest=ex.manifest();test=manifest.loc[manifest.partition.eq('test'),ev.META].reset_index(drop=True)
    req((len(test),int(test.label.eq('drone').sum()),test.group.nunique())==(824,674,13),'Wrong test partition')
    checksums=ex.base.load_checksums();req(set(test.filename).issubset(checksums),'Missing test checksums')
    missing=[n for n in test.filename if not (ROOT/'data/itu'/n).is_file()]
    req(not(missing and args.offline),'Test WAVs absent in offline mode')
    # Freeze all evaluation decisions before opening any test WAV or feature.
    OUT.mkdir(parents=True,exist_ok=False)
    lock=OUT/'evaluation_protocol.json'
    write(lock,dict(primary=PRIMARY,secondary=SECONDARY,partition='test',revision=ex.base.REVISION,
                    target_pooled_PFA=.05,target_worst_PFA=.10,selection='none; report every fixed model',
                    rf_role='training-only chosen secondary benchmark; not validation-selected',
                    score_rule='strict greater than frozen threshold',bootstrap_seed=42,bootstrap_replicates=4000,
                    inputs_sha256={str(p.relative_to(ROOT)):v for p,v in h.items()},
                    dsp_config=cfg,logistic=lm,svm=sm,random_forest=fm))
    lockhash=base.digest(lock);print('PRE-TEST PROTOCOL SHA256:',lockhash,flush=True)
    if missing:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=ex.base.REPO,repo_type='dataset',revision=ex.base.REVISION,local_dir=ROOT/'data/itu',allow_patterns=missing,max_workers=8)
    rows=[]
    for i,rec in enumerate(test.to_dict('records'),1):
        x=ex.read_verified(rec['filename'],checksums);raw,prep=ex.extract(x,plan);flat=lv.extract_selected(x,[sv.fl.ORIG])
        rows.append({**rec,**raw,**prep,**flat})
        if i%50==0 or i==len(test):print(f'Test feature extraction {i}/{len(test)}',flush=True)
    d=pd.DataFrame(rows);req(d[ev.META].equals(test),'Test alignment')
    raw={n:d[n].to_numpy(float) for n in plan};prep={n:d[n].to_numpy(float) for n in ex.audit.CANDIDATES};flat=d[FEATURES[-1]].to_numpy(float)
    dec,scores,dm=predict(cfg,lm,sm,fm,raw,prep,flat)
    y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();met,groups=rates(y,g,dec,scores);pairs=sv.paired(y,dec);ci=bootstrap(y,g,dec)
    ev.verify(h);req(base.digest(lock)==lockhash,'Protocol changed')
    d.to_csv(OUT/'test_features.csv',index=False,float_format='%.17g')
    d[ev.META].assign(**dec,**{n+'_score':s for n,s in scores.items()},Recovery4_margin=dm).to_csv(OUT/'test_decisions.csv',index=False,float_format='%.17g')
    for name,table in [('test_metrics',met),('test_groups',groups),('paired_changes',pairs),('group_bootstrap_intervals',ci)]:table.to_csv(OUT/(name+'.csv'),index=False)
    print('\nFINAL TEST (no selection)\n'+met[['model','role','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','pooled_ok','worst_ok']].round(4).to_string(index=False))
    print('\nPAIRED VS DSP\n'+pairs[pairs.reference=='Recovery4'].to_string(index=False))
    print('\nGROUP RATES\n'+groups.pivot(index='group',columns='model',values='rate')[NAMES].round(4).to_string())
    plots(met,groups,dec,y,scores,False)
    write(OUT/'completed.json',dict(protocol_sha256=lockhash,clips=824,groups=13,outputs_sha256={p.name:base.digest(p) for p in OUT.iterdir() if p.is_file()}))
    print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f}s. Frozen inputs unchanged; no refit or selection.')
    if not args.no_show:
        # Open saved figures after persisting the result (no evaluation changes).
        for p in sorted(OUT.glob('*.png')):
            fig,ax=plt.subplots(figsize=(12,7));ax.imshow(plt.imread(p));ax.axis('off');fig.canvas.manager.set_window_title(p.name);fig.tight_layout()
        plt.show()

if __name__=='__main__':main()
