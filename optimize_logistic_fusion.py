"""Phase 6.1b: training-only nested optimization of five-feature logistic fusion.
Requires train_logistic_fusion.py and the existing project scripts/archives.
Run: python optimize_logistic_fusion.py [--no-show] [--self-test]
No validation feature or test feature/audio access. Never overwrites reference.
"""
import os
# Avoid BLAS thread overhead on many tiny 5-column optimization problems.
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, itertools, json, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import train_logistic_fusion as base

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_logistic_optimization'
LAMBDAS=(.0001,.001,.01,.1,1.)
WEIGHTS=('balanced','natural','group_balanced')
SCALERS=('standard','robust')
LIMITS=(.025,.04,.05)
SUBSETS=(tuple(range(5)),)+tuple(tuple(j for j in range(5) if j!=i) for i in range(5))
FITS=list(itertools.product(LAMBDAS,WEIGHTS,SCALERS,SUBSETS))
CANDIDATES=[(i,l) for i in range(len(FITS)) for l in LIMITS]
BASELINE=(FITS.index((.01,'balanced','standard',SUBSETS[0])),.04)

def req(ok,msg):
    if not ok: raise ValueError(msg)

def weights(y,g,kind):
    if kind=='natural': return np.full(len(y),1/len(y))
    if kind=='balanced': return np.where(y,.5/y.sum(),.5/(~y).sum())
    a=np.zeros(len(y))
    for c in (False,True):
        groups=np.unique(g[y==c]); req(len(groups)>0,'Class absent')
        for k in groups:
            ix=(g==k)&(y==c); a[ix]=.5/(len(groups)*ix.sum())
    return a

def fit(X,y,g,spec):
    lam,wtype,stype,cols=spec
    Z=X[:,cols]; req(np.isfinite(Z).all() and y.any() and (~y).any(),'Invalid fit inputs')
    if stype=='standard': center=Z.mean(0); scale=Z.std(0)
    else:
        center=np.median(Z,axis=0); scale=np.percentile(Z,75,axis=0)-np.percentile(Z,25,axis=0)
        # Persistence can have zero IQR; fall back to standard deviation, then 1.
        scale=np.where(scale>1e-12,scale,Z.std(0))
    scale=np.where(scale>1e-12,scale,1.)
    Z=(Z-center)/scale; a=weights(y,g,wtype)
    opt=minimize(base.loss_grad,np.zeros(len(cols)+1),args=(Z,y,a,lam),jac=True,
                 method='L-BFGS-B',options={'maxiter':2000,'gtol':1e-10,'ftol':1e-13,'maxls':50})
    if not opt.success:
        opt=minimize(base.loss_grad,opt.x,args=(Z,y,a,lam),jac=True,method='BFGS',options={'maxiter':2000,'gtol':1e-8})
    req(np.isfinite(opt.x).all() and (opt.success or np.max(np.abs(opt.jac))<1e-7),f'Fit failed: {spec}: {opt.message}')
    m=dict(mean=center.tolist(),scale=scale.tolist(),weights=opt.x[:-1].tolist(),bias=float(opt.x[-1]),
           feature_indices=list(cols),feature_names=[base.FEATURES[i] for i in cols],lambda_l2=lam,
           weighting=wtype,scaler=stype,iterations=int(opt.nit))
    return m

def score(X,m):
    return base.score(X[:,m['feature_indices']],m)

def describe(c):
    i,lim=c; lam,w,s,cols=FITS[i]
    return dict(candidate_id=f'{i:03d}_{lim:.3f}',fit_index=i,limit=lim,lambda_l2=lam,weighting=w,scaler=s,
                subset='all5' if len(cols)==5 else 'without_'+base.SHORT[next(j for j in range(5) if j not in cols)],n_features=len(cols))

def rank(row):
    # Strict pooled budget; if no candidate feasible prioritize lower PFA.
    feasible=row['PFA']<=.05+1e-12
    return (int(feasible),0 if feasible else -row['PFA'],row['PD'],row['macro_PD'],row['worst_PD'],-row['PFA'],-row['n_features'], -row['fit_index'],-row['limit'])

def pick(rows,predicate=lambda r:True):
    r=max((r for r in rows if predicate(r)),key=rank)
    return (r['fit_index'],r['limit'])

def search(X,y,g,folds,allowed,cache):
    """All predictions on allowed folds are from fits excluding that held fold.
    Cache only exact train-fold sets; no other fold's OOF predictions used to fit.
    """
    idx=np.flatnonzero(np.isin(folds,allowed)); yi=y[idx]; gi=g[idx]
    pred=np.zeros((len(CANDIDATES),len(idx)),dtype=bool)
    auc_sum=np.zeros(len(FITS)); auc_n=0
    for held in allowed:
        trset=tuple(f for f in allowed if f!=held); tr=np.isin(folds,trset); te=folds==held
        req(not (set(g[tr])&set(g[te])),'Group leakage')
        loc=folds[idx]==held
        for k,spec in enumerate(FITS):
            key=(trset,k)
            if key not in cache: cache[key]=fit(X[tr],y[tr],g[tr],spec)
            m=cache[key]; s=score(X[te],m); cal=score(X[tr],m)
            auc_sum[k]+=base.auc(y[te],s)
            for j,lim in enumerate(LIMITS):
                t=base.threshold(cal,y[tr],lim); pred[k*len(LIMITS)+j,loc]=s>t
        auc_n+=1
    rows=[]
    for j,c in enumerate(CANDIDATES):
        r=dict(**describe(c),**base.metrics(yi,pred[j],gi),mean_fold_AUC=float(auc_sum[c[0]]/auc_n))
        r['feasible']=r['PFA']<=.05+1e-12; rows.append(r)
    return rows,pred

def fit_predict(X,y,g,folds,trainset,testset,c,cache):
    tr=np.isin(folds,trainset); te=np.isin(folds,testset); i,lim=c
    req(not (set(g[tr])&set(g[te])),'Outer leakage')
    key=(tuple(trainset),i)
    if key not in cache: cache[key]=fit(X[tr],y[tr],g[tr],FITS[i])
    m=dict(cache[key]); m['threshold']=base.threshold(score(X[tr],m),y[tr],lim); m['calibration_limit']=lim
    s=score(X[te],m); return s>m['threshold'],s,m

def run_nested(X,y,g,folds,verbose=True):
    allfolds=tuple(sorted(set(folds))); req(len(allfolds)==5,'Expected five folds')
    req(all(y[folds==f].any() and (~y[folds==f]).any() for f in allfolds),'Each fold needs both classes')
    cache={}; decisions={k:np.zeros(len(y),bool) for k in ('Baseline','Full5_nested','Any_subset_nested')}
    selection=[]; inner=[]; foldmodels={k:[] for k in decisions}
    for held in allfolds:
        trainset=tuple(f for f in allfolds if f!=held); te=folds==held
        rows,_=search(X,y,g,folds,trainset,cache)
        inner.extend(dict(outer_fold=int(held),**r) for r in rows)
        choices={'Baseline':BASELINE,'Full5_nested':pick(rows,lambda r:r['subset']=='all5'),'Any_subset_nested':pick(rows)}
        lookup={(r['fit_index'],r['limit']):r for r in rows}
        for name,c in choices.items():
            p,s,m=fit_predict(X,y,g,folds,trainset,(held,),c,cache); decisions[name][te]=p; foldmodels[name].append(m)
            ri=lookup[c]; rr=base.metrics(y[te],p,g[te])
            selection.append(dict(outer_fold=int(held),method=name,**describe(c),inner_PD=ri['PD'],inner_PFA=ri['PFA'],inner_feasible=ri['feasible'],held_AUC=base.auc(y[te],s),**rr))
        if verbose: print(f'Nested outer fold {held}/5 complete',flush=True)
    # Full training CV is for final parameter selection only, not a new held-out result.
    rows,pred=search(X,y,g,folds,allfolds,cache)
    selected={'Baseline':BASELINE,'Full5_nested':pick(rows,lambda r:r['subset']=='all5'),'Any_subset_nested':pick(rows)}
    models={}; full=[]
    for name,c in selected.items():
        i,lim=c; m=fit(X,y,g,FITS[i]); s=score(X,m); m['threshold']=base.threshold(s,y,lim); m['calibration_limit']=lim
        m['decision']='score > threshold'; m['reference_model_sha256']=base.MODEL_HASH; m['selection']='training-only grouped CV'; models[name]=m
        full.append(dict(method=name,**describe(c),**base.metrics(y,s>m['threshold'],g),AUC=base.auc(y,s)))
    return decisions,selection,inner,rows,models,full,foldmodels

def make_figures(rows,summary,groups,models,ablation,out,show):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for name,sub in rows.groupby('subset'):
        ax[0].scatter(100*sub.PFA,100*sub.PD,s=13,alpha=.5,label=name)
    ax[0].axvline(5,ls='--',color='black'); ax[0].set(xlabel='PFA [%]',ylabel='PD [%]',title='Training CV search (selection, not independent)'); ax[0].legend(fontsize=7)
    for _,r in summary.iterrows(): ax[1].scatter(100*r.PFA,100*r.PD,s=75,label=r.method)
    ax[1].axvline(5,ls='--',color='black'); ax[1].set(xlabel='PFA [%]',ylabel='PD [%]',title='Nested outer development'); ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,5)); p=np.arange(len(ablation)); ax[0].bar(p,100*ablation.PD); ax[1].bar(p,100*ablation.PFA); ax[1].axhline(5,ls='--',color='black')
    for a,l in zip(ax,['PD [%]','PFA [%]']): a.set_xticks(p,ablation.subset,rotation=35,ha='right'); a.set_ylabel(l)
    fig.suptitle('Feature ablation: best setting per subset in training CV (selection-biased)'); fig.tight_layout(); fig.savefig(out/'02_ablation.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(12,7))
    for a,c in zip(ax,['drone','background']):
        d=groups[groups.label==c]; x=np.arange(len(d)); cols=list(models)
        for j,k in enumerate(cols): a.bar(x+(j-1)*.25,100*d[k],width=.25,label=k)
        a.set_xticks(x,[v.replace('drone_interval_','D').replace('background_block_','B') for v in d.group]); a.set_ylabel('PD [%]' if c=='drone' else 'PFA [%]'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'03_groups.png',dpi=150)
    fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(5)
    for j,(name,m) in enumerate(models.items()):
        # Convert to common raw units then normalize by baseline training SD.
        w=np.zeros(5); ii=m['feature_indices']; w[ii]=np.asarray(m['weights'])/np.asarray(m['scale'])*np.asarray(models['Baseline']['scale'])[ii]
        ax.bar(x+(j-1)*.25,w,width=.25,label=name)
    ax.set_xticks(x,base.SHORT,rotation=20,ha='right'); ax.set_ylabel('Coefficient per baseline training SD'); ax.legend(); fig.tight_layout(); fig.savefig(out/'04_weights.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def tables(X,y,g,folds,d,show,out,verbose=True):
    dec,sel,inner,rows,models,full,_=run_nested(X,y,g,folds,verbose)
    summary=pd.DataFrame([dict(method=k,**base.metrics(y,p,g)) for k,p in dec.items()]); summary['feasible']=summary.PFA<=.05
    baseline=dec['Baseline']; paired=pd.DataFrame([dict(method=k,recovered_FN=int((~baseline&p&y).sum()),lost_TP=int((baseline&~p&y).sum()),new_FP=int((~baseline&p&~y).sum()),removed_FP=int((baseline&~p&~y).sum())) for k,p in dec.items()])
    groups=pd.DataFrame([dict(group=k,label='drone' if y[g==k][0] else 'background',clips=int((g==k).sum()),**{n:float(p[g==k].mean()) for n,p in dec.items()}) for k in sorted(set(g))])
    abl=[]
    for sub in dict.fromkeys(r['subset'] for r in rows):
        r=max((r for r in rows if r['subset']==sub),key=rank); abl.append(r)
    ablation=pd.DataFrame(abl); rframe=pd.DataFrame(rows); sframe=pd.DataFrame(sel)
    out.mkdir(parents=True,exist_ok=False)
    for name,df in [('nested_metrics',summary),('outer_selection',sframe),('inner_search',pd.DataFrame(inner)),('full_training_cv_search',rframe),('full_training_selected',pd.DataFrame(full)),('ablation',ablation),('paired_changes',paired),('group_rates',groups)]: df.to_csv(out/f'{name}.csv',index=False)
    d[['filename','label','group','outer_fold']].assign(**dec).to_csv(out/'outer_decisions.csv',index=False)
    for k,m in models.items(): (out/f'{k}.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8')
    print('\nNESTED TRAINING-DEVELOPMENT (not independent)\n',summary.round(4).to_string(index=False)); print('\nPAIRED CHANGES VS LOGISTIC BASELINE\n',paired.to_string(index=False))
    print('\nOUTER SELECTED SETTINGS\n',sframe[['outer_fold','method','subset','lambda_l2','weighting','scaler','limit','inner_PD','inner_PFA','PD','PFA']].round(4).to_string(index=False))
    print('\nABLATION (full training CV selection only)\n',ablation[['subset','lambda_l2','weighting','scaler','limit','PD','PFA','macro_PD','worst_PD']].round(4).to_string(index=False))
    print('\nFULL-TRAINING FITS (apparent performance)\n',pd.DataFrame(full).round(4).to_string(index=False)); print('\nGROUP RATES\n',groups.round(4).to_string(index=False))
    make_figures(rframe,summary,groups,models,ablation,out,show)
    return summary,models

def self_test():
    base.self_test(); rng=np.random.default_rng(42); y=np.tile(np.repeat([False,True],8),5); folds=np.repeat(np.arange(1,6),16); g=np.array([f'{f}_{int(c)}' for f,c in zip(folds,y)])
    X=rng.normal(size=(len(y),5))+y[:,None]*2; X[:,0]=np.round(X[:,0]);
    for kind in WEIGHTS:
        a=weights(y,g,kind); req(np.isclose(a.sum(),1),'Weight sum')
        if kind!='natural': req(np.isclose(a[y].sum(),.5),'Class weight sum')
    m=fit(X,y,g,FITS[BASELINE[0]]); orig=base.fit(X,y); req(np.allclose(score(X,m),base.score(X,orig),atol=1e-10),'Baseline parity')
    p,s,m=fit_predict(X,y,g,folds,(1,2,3,4),(5,),BASELINE,{})
    altered=X.copy(); altered[folds==5]+=100
    _,_,m2=fit_predict(altered,y,g,folds,(1,2,3,4),(5,),BASELINE,{})
    req(m==m2,'Outer data affected fit')
    req(np.array_equal(score(X,m),score(X,json.loads(json.dumps(m)))),'Serialization')
    print('Optimization checks (weighting, baseline parity, held-out perturbation, serialization): PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--no-show',action='store_true'); a=ap.parse_args(); self_test()
    if a.self_test:return
    if a.no_show:
        import matplotlib; matplotlib.use('Agg')
    import evaluate_frozen_dsp_validation as ev
    import investigate_residual_errors as audit
    import optimize_final_dsp_fusion as fusion
    import finalize_validated_dsp as final
    start=time.perf_counter(); req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerun')
    mp=base.REFERENCE/'recovery4_model.json'; req(base.digest(mp)==base.MODEL_HASH,'Reference model mismatch'); model=json.loads(mp.read_text(encoding='utf-8'))
    cfg=json.loads(ev.CONFIG.read_text(encoding='utf-8')); ev.extraction.verify_hashes(cfg)
    d,X=base.load_train(cfg,model,ev,audit,fusion); y=d.label.eq('drone').to_numpy(); g=d.group.to_numpy(); folds=d.outer_fold.to_numpy(int)
    dsp=final.runtime_functions()['predict'](dict(zip(base.FEATURES,X.T)),model); req((int((dsp&y).sum()),int((dsp&~y).sum()))==(3019,31),'DSP training parity failed')
    original=base.fit(X,y); req((int((base.predict(X,original)&y).sum()),int((base.predict(X,original)&~y).sum()))==(2981,28),'Logistic training parity failed')
    print(f'Training parity: PASS. {len(FITS)} fit settings x {len(LIMITS)} thresholds = {len(CANDIDATES)} candidates.',flush=True)
    summary,models=tables(X,y,g,folds,d,not a.no_show,OUT)
    b=summary[summary.method=='Baseline'].iloc[0]; req((int(b.TP),int(b.FP))==(2978,35),'Baseline outer parity failed')
    ev.extraction.verify_hashes(cfg); req(base.digest(mp)==base.MODEL_HASH,'Reference changed')
    (OUT/'provenance.json').write_text(json.dumps(dict(reference_model_sha256=base.MODEL_HASH,model_hashes={k:base.digest(OUT/f'{k}.json') for k in models},candidates=len(CANDIDATES),training_only=True,validation_features_accessed=False,test_features_accessed=False,selection_rule='pooled PFA <= 5%, then PD, macro PD, worst PD, lower PFA, fewer features; fallback lowest PFA',note='Feature set chosen during earlier DSP development; nested results remain exploratory.'),indent=2),encoding='utf-8')
    print('Baseline outer parity and frozen inputs: PASS'); print('Saved:',OUT,'Elapsed:',round(time.perf_counter()-start,2),'s'); print('Training only; no validation/test scores or audio read. No reference modified.')

if __name__=='__main__':main()
