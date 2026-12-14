"""Phase 6.1d — training-only nonlinear logistic fusion.
Run in project root: python optimize_polynomial_logistic.py [--no-show] [--self-test]
Requires prior train_logistic_fusion.py and optimize_logistic_fusion.py.
No validation/test scores or audio are loaded. Outputs never overwrite prior runs.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import argparse, itertools, json, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import optimize_logistic_fusion as prev
base=prev.base
req=prev.req
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_polynomial_logistic'
CORE=(1,4)  # harmonic and ACF
SUBSETS=tuple(tuple(sorted(CORE+c)) for n in range(4) for c in itertools.combinations((0,2,3),n))
FAMILIES=('linear','interaction','quadratic','cubic')
LIMITS=(.01,.02,.025,.03,.04,.05)
FITS=list(itertools.product(prev.LAMBDAS,prev.WEIGHTS,prev.SCALERS,SUBSETS,FAMILIES))
BASELINE=(FITS.index((.01,'balanced','standard',tuple(range(5)),'linear')),.04)
# (families, subset size or None, inner pooled PFA budget)
POLICIES={
 'Baseline':(('linear',),5,.05),
 'Linear2_budget4':(('linear',),2,.04),
 'Linear_any_budget3':(('linear',),None,.03),
 'Linear_any_budget4':(('linear',),None,.04),
 'Linear5_budget5':(('linear',),5,.05),
 'Interaction_budget4':(('interaction',),None,.04),
 'Quadratic_budget4':(('quadratic',),None,.04),
 'Cubic_budget4':(('cubic',),None,.04),
 'Nonlinear2_budget4':(FAMILIES[1:],2,.04),
 'Nonlinear_any_budget3':(FAMILIES[1:],None,.03),
 'Nonlinear_any_budget4':(FAMILIES[1:],None,.04),
 'Nonlinear_any_budget5':(FAMILIES[1:],None,.05),
}
PRIMARY='Nonlinear_any_budget3'

def terms(n,family):
    p=[(i,) for i in range(n)]
    if family=='interaction':p+=list(itertools.combinations(range(n),2))
    if family in ('quadratic','cubic'):p+=list(itertools.combinations_with_replacement(range(n),2))
    if family=='cubic':p+=list(itertools.combinations_with_replacement(range(n),3))
    req(family in FAMILIES,'Unknown family')
    return p

def expand(Z,p):
    return np.column_stack([np.prod(Z[:,t],axis=1) for t in p])

def fit(X,y,g,spec):
    lam,wtype,stype,cols,family=spec
    if family=='linear':
        m=prev.fit(X,y,g,(lam,wtype,stype,cols));m['family']='linear';m['terms']=[list(t) for t in terms(len(cols),family)]
        return m
    R=X[:,cols]; req(np.isfinite(R).all() and y.any() and (~y).any(),'Invalid input')
    if stype=='standard':center=R.mean(0);scale=R.std(0)
    else:
        center=np.median(R,axis=0);scale=np.percentile(R,75,axis=0)-np.percentile(R,25,axis=0)
        scale=np.where(scale>1e-12,scale,R.std(0))
    scale=np.where(scale>1e-12,scale,1.)
    p=terms(len(cols),family);Z=expand((R-center)/scale,p)
    # Keep linear columns on their original scale; standardize ONLY new terms.
    # This avoids magnitudes of powers changing regularization arbitrarily.
    n=len(cols);mc=np.zeros(len(p));ms=np.ones(len(p))
    mc[n:]=Z[:,n:].mean(0);sd=Z[:,n:].std(0);ms[n:]=np.where(sd>1e-12,sd,1.)
    Z=(Z-mc)/ms;req(np.isfinite(Z).all(),'Nonfinite expanded features')
    a=prev.weights(y,g,wtype)
    opt=minimize(base.loss_grad,np.zeros(Z.shape[1]+1),args=(Z,y,a,lam),jac=True,method='L-BFGS-B',options={'maxiter':2500,'gtol':1e-9,'ftol':1e-12,'maxls':50})
    if not opt.success and np.max(np.abs(opt.jac))>=1e-7:
        opt=minimize(base.loss_grad,opt.x,args=(Z,y,a,lam),jac=True,method='BFGS',options={'maxiter':2000,'gtol':1e-8})
    req(np.isfinite(opt.x).all() and (opt.success or np.max(np.abs(opt.jac))<1e-7),f'Fit failed {spec}: {opt.message}')
    return dict(mean=center.tolist(),scale=scale.tolist(),feature_indices=list(cols),feature_names=[base.FEATURES[i] for i in cols],family=family,terms=[list(t) for t in p],term_center=mc.tolist(),term_scale=ms.tolist(),weights=opt.x[:-1].tolist(),bias=float(opt.x[-1]),lambda_l2=lam,weighting=wtype,scaler=stype,iterations=int(opt.nit))

def score(X,m):
    if m['family']=='linear':return prev.score(X,m)
    Z=(X[:,m['feature_indices']]-np.asarray(m['mean']))/np.asarray(m['scale'])
    P=expand(Z,m['terms']); P=(P-np.asarray(m['term_center']))/np.asarray(m['term_scale'])
    return P@np.asarray(m['weights'])+m['bias']

def desc(k,lim):
    lam,w,s,cols,family=FITS[k]
    return dict(fit_index=k,limit=lim,lambda_l2=lam,weighting=w,scaler=s,n_features=len(cols),n_terms=len(terms(len(cols),family)),family=family,subset=' + '.join(base.SHORT[j] for j in cols))

def select(rows,policy):
    fam,n,budget=policy
    eligible=[r for r in rows if r['family'] in fam and (n is None or r['n_features']==n)]
    def key(r):
        ok=r['PFA']<=budget+1e-12
        return (ok,0 if ok else -r['PFA'],r['PD'],r['macro_PD'],r['worst_PD'],-r['PFA'],-r['n_terms'],-r['fit_index'],-r['limit'])
    req(bool(eligible),'Empty policy search')
    return max(eligible,key=key)

def choices(rows):
    lookup={(r['fit_index'],r['limit']):r for r in rows}
    return {name:lookup[BASELINE] if name=='Baseline' else select(rows,p) for name,p in POLICIES.items()}

def getfit(X,y,g,folds,trset,k,cache):
    key=(tuple(trset),k)
    if key not in cache:
        tr=np.isin(folds,trset);cache[key]=fit(X[tr],y[tr],g[tr],FITS[k])
    return cache[key]

def search(X,y,g,folds,allowed,cache,verbose=False):
    idx=np.flatnonzero(np.isin(folds,allowed));yi=y[idx];gi=g[idx]
    pred=np.zeros((len(FITS)*len(LIMITS),len(idx)),bool)
    for held in allowed:
        trset=tuple(f for f in allowed if f!=held);tr=np.isin(folds,trset);te=folds==held;loc=folds[idx]==held
        req(not set(g[tr])&set(g[te]),'Group leakage')
        for k in range(len(FITS)):
            m=getfit(X,y,g,folds,trset,k,cache);s=score(X[te],m);cal=score(X[tr],m)
            for j,lim in enumerate(LIMITS):pred[k*len(LIMITS)+j,loc]=s>base.threshold(cal,y[tr],lim)
        if verbose:print(f'  inner held fold {held}, fit on {trset}: complete',flush=True)
    tp=pred[:,yi].sum(1);fp=pred[:,~yi].sum(1);pdv=tp/yi.sum();pfa=fp/(~yi).sum()
    gr=np.column_stack([pred[:,gi==v].mean(1) for v in np.unique(gi[yi])]);macro=gr.mean(1);worst=gr.min(1)
    rows=[]
    for k in range(len(FITS)):
        for j,lim in enumerate(LIMITS):
            i=k*len(LIMITS)+j;rows.append(dict(**desc(k,lim),PD=float(pdv[i]),PFA=float(pfa[i]),macro_PD=float(macro[i]),worst_PD=float(worst[i]),TP=int(tp[i]),FP=int(fp[i])))
    return rows

def calibrated(X,y,g,folds,trset,r,cache):
    k=r['fit_index'];lim=r['limit'];tr=np.isin(folds,trset)
    m=dict(getfit(X,y,g,folds,trset,k,cache));m['threshold']=base.threshold(score(X[tr],m),y[tr],lim);m['calibration_limit']=lim;m['decision']='score > threshold';m['reference_model_sha256']=base.MODEL_HASH
    req(np.sum(score(X[tr],m)[~y[tr]]>m['threshold'])<=int(np.floor(lim*(~y[tr]).sum()+1e-10)),'Calibration check')
    return m

def nested(X,y,g,folds,verbose=True):
    allfolds=tuple(sorted(set(folds)));req(len(allfolds)==5,'Expected five folds');req(all(len(set(folds[g==v]))==1 for v in set(g)),'Group overlap')
    req(all(y[folds==f].any() and (~y[folds==f]).any() for f in allfolds),'Each fold needs both classes')
    cache={};dec={k:np.zeros(len(y),bool) for k in POLICIES};margins={k:np.zeros(len(y)) for k in POLICIES};sel=[];inner=[];foldmodels={k:{} for k in POLICIES}
    for held in allfolds:
        allowed=tuple(f for f in allfolds if f!=held);te=folds==held
        rows=search(X,y,g,folds,allowed,cache,verbose);inner.extend(dict(outer_fold=int(held),**r) for r in rows)
        for name,r in choices(rows).items():
            m=calibrated(X,y,g,folds,allowed,r,cache);s=score(X[te],m);p=s>m['threshold'];dec[name][te]=p;margins[name][te]=s-m['threshold'];foldmodels[name][str(int(held))]=m
            sel.append(dict(method=name,outer_fold=int(held),**desc(r['fit_index'],r['limit']),inner_PD=r['PD'],inner_PFA=r['PFA'],inner_feasible=bool(r['PFA']<=POLICIES[name][2]+1e-12),held_AUC=base.auc(y[te],s),**base.metrics(y[te],p,g[te])))
        if verbose:print(f'Outer fold {held}/5 complete',flush=True)
    rows=search(X,y,g,folds,allfolds,cache,verbose);models={};full=[]
    for name,r in choices(rows).items():
        m=calibrated(X,y,g,folds,allfolds,r,cache);m['selection']='training-only grouped CV';models[name]=m;s=score(X,m)
        full.append(dict(method=name,**desc(r['fit_index'],r['limit']),CV_PD=r['PD'],CV_PFA=r['PFA'],**base.metrics(y,s>m['threshold'],g),AUC=base.auc(y,s)))
    return dec,margins,sel,inner,rows,models,full,foldmodels

def figures(X,y,summary,groups,best,models,out,show):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(15,6))
    for family,d in best.groupby('family'):
        ax[0].scatter(100*d.PFA,100*d.PD,label=family,s=35)
    ax[0].legend();ax[0].set_title('Best per family/subset (selection-biased CV)')
    for _,r in summary.iterrows():
        ax[1].scatter(100*r.PFA,100*r.PD,s=45);ax[1].annotate(r.method,(100*r.PFA,100*r.PD),xytext=(4,4),textcoords='offset points',fontsize=7)
    ax[1].set_title('Nested outer development')
    for a in ax:a.axvline(5,ls='--',color='black');a.set(xlabel='PFA [%]',ylabel='PD [%]');a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'01_operating_points.png',dpi=150)
    names=['Linear2_budget4','Nonlinear2_budget4','Linear_any_budget4','Interaction_budget4','Quadratic_budget4','Cubic_budget4','Nonlinear_any_budget3'];d=summary.set_index('method').loc[names];x=np.arange(len(d))
    fig,ax=plt.subplots(1,2,figsize=(15,6));ax[0].bar(x,100*d.PD);ax[1].bar(x,100*d.PFA);ax[1].axhline(5,ls='--',color='black')
    for a,label in zip(ax,['PD [%]','PFA [%]']):a.set_xticks(x,names,rotation=35,ha='right');a.set_ylabel(label)
    fig.suptitle('Nested comparison: compact and polynomial models');fig.tight_layout();fig.savefig(out/'02_model_comparison.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(14,8));names=['Baseline','Linear2_budget4','Nonlinear2_budget4','Linear_any_budget3',PRIMARY]
    for a,label in zip(ax,['drone','background']):
        d=groups[groups.label==label];x=np.arange(len(d))
        for j,n in enumerate(names):a.bar(x+(j-2)*.16,100*d[n],width=.16,label=n)
        a.set_xticks(x,[v.replace('drone_interval_','D').replace('background_block_','B') for v in d.group]);a.set_ylabel('PD [%]' if label=='drone' else 'PFA [%]');a.legend(fontsize=8)
        if label=='background':a.axhline(5,ls='--',color='black')
    fig.tight_layout();fig.savefig(out/'03_groups.png',dpi=150)
    # Actual full-training 2D boundary, displayed in raw feature units. No holdout data.
    A=X[:,4];H=X[:,1];a=np.linspace(A.min(),A.max(),200);h=np.linspace(H.min(),H.max(),200);aa,hh=np.meshgrid(a,h)
    grid=np.tile(np.median(X,axis=0),(aa.size,1));grid[:,4]=aa.ravel();grid[:,1]=hh.ravel()
    fig,ax=plt.subplots(1,2,figsize=(14,6))
    for ax0,name in zip(ax,['Linear2_budget4','Nonlinear2_budget4']):
        m=models[name];margin=(score(grid,m)-m['threshold']).reshape(aa.shape)
        ax0.contourf(aa,hh,(margin>0).astype(float),levels=[-.5,.5,1.5],alpha=.20)
        if margin.min()<0<margin.max():ax0.contour(aa,hh,margin,levels=[0],colors='black',linewidths=1.5)
        for c,label in [(False,'Background'),(True,'Drone')]:ax0.scatter(A[y==c],H[y==c],s=7,alpha=.35,label=label)
        ax0.set(xlabel='Wave ACF (raw)',ylabel='Harmonic mean8 (raw)',title=f'{name}: {m["family"]}');ax0.legend()
    fig.suptitle('Full-training fitted boundaries — descriptive, not held-out');fig.tight_layout();fig.savefig(out/'04_compact_boundaries.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def run(X,y,g,folds,d,out,show,verbose=True):
    dec,margins,sel,inner,rows,models,full,foldmodels=nested(X,y,g,folds,verbose)
    summary=pd.DataFrame([dict(method=k,**base.metrics(y,p,g)) for k,p in dec.items()]);summary['feasible']=summary.PFA<=.05+1e-12
    paired=[]
    for reference in ('Baseline','Linear2_budget4','Linear_any_budget3'):
        b=dec[reference]
        for k,p in dec.items():paired.append(dict(reference=reference,method=k,recovered_FN=int((~b&p&y).sum()),lost_TP=int((b&~p&y).sum()),new_FP=int((~b&p&~y).sum()),removed_FP=int((b&~p&~y).sum())))
    paired=pd.DataFrame(paired);groups=pd.DataFrame([dict(group=v,label='drone' if y[g==v][0] else 'background',clips=int((g==v).sum()),**{n:float(p[g==v].mean()) for n,p in dec.items()}) for v in sorted(set(g))])
    by={}
    for r in rows:by.setdefault((r['family'],r['subset']),[]).append(r)
    best=pd.DataFrame([select(rr,((family,),None,.05)) for (family,_),rr in by.items()]);best['feasible']=best.PFA<=.05+1e-12
    selection=pd.DataFrame(sel);full=pd.DataFrame(full);out.mkdir(parents=True,exist_ok=False)
    for name,df in [('nested_metrics',summary),('outer_selection',selection),('inner_search',pd.DataFrame(inner)),('full_training_cv_search',pd.DataFrame(rows)),('best_family_subset',best),('full_training_selected',full),('paired_changes',paired),('group_rates',groups)]:df.to_csv(out/f'{name}.csv',index=False)
    d[['filename','label','group','outer_fold']].assign(**dec).to_csv(out/'outer_decisions.csv',index=False)
    d[['filename','label','group','outer_fold']].assign(**margins).to_csv(out/'outer_margins.csv',index=False)
    for name,m in models.items():(out/f'{name}.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8')
    (out/'outer_models.json').write_text(json.dumps(foldmodels,indent=2,allow_nan=False),encoding='utf-8')
    print('\nNESTED TRAINING-DEVELOPMENT (not independent)\n',summary.round(4).to_string(index=False));print('\nPAIRED CHANGES VS BASELINE\n',paired[paired.reference=='Baseline'].to_string(index=False));print('\nOUTER SELECTED SETTINGS\n',selection[['outer_fold','method','family','subset','n_terms','lambda_l2','weighting','scaler','limit','inner_PD','inner_PFA','inner_feasible','PD','PFA']].round(4).to_string(index=False));print('\nBEST FAMILY/SUBSET (selection-biased CV)\n',best[['family','subset','n_terms','PD','PFA','macro_PD','worst_PD','feasible']].round(4).to_string(index=False));print('\nFULL TRAINING FITS (apparent)\n',full.round(4).to_string(index=False));print('\nGROUP RATES\n',groups.round(4).to_string(index=False));figures(X,y,summary,groups,best,models,out,show)
    return summary,models

def self_test():
    prev.self_test();req(len(SUBSETS)==8 and len(FITS)==960 and len(FITS)*len(LIMITS)==5760,'Grid size')
    req([len(terms(2,f)) for f in FAMILIES]==[2,3,5,9] and [len(terms(5,f)) for f in FAMILIES]==[5,15,20,55],'Term counts')
    req(np.array_equal(expand(np.array([[2.,3.]]),terms(2,'quadratic')),[[2,3,4,6,9]]),'Term order')
    rng=np.random.default_rng(42);X=rng.normal(size=(500,5));y=(X[:,1]*X[:,4])>0;g=np.array([f'{int(c)}_{i%5}' for i,c in enumerate(y)])
    a=fit(X,y,g,(.001,'balanced','standard',CORE,'linear'));b=fit(X,y,g,(.001,'balanced','standard',CORE,'interaction'))
    req(base.auc(y,score(X,b))>.98 and base.auc(y,score(X,b))>base.auc(y,score(X,a))+.2,'Interaction XOR check')
    for family in FAMILIES:
        spec=(.01,'balanced','robust',CORE,family);m=fit(X[:400],y[:400],g[:400],spec);X2=X.copy();X2[400:]+=100
        req(m==fit(X2[:400],y[:400],g[:400],spec),'Holdout affected transform/fit');req(np.array_equal(score(X,m),score(X,json.loads(json.dumps(m)))),'Serialization')
    req(np.array_equal(score(X,a),prev.score(X,a)),'Linear parity');print('Polynomial checks (term counts/order, XOR, holdout isolation, serialization, linear parity): PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');a=ap.parse_args();self_test()
    if a.self_test:return
    if a.no_show:
        import matplotlib;matplotlib.use('Agg')
    import evaluate_frozen_dsp_validation as ev
    import investigate_residual_errors as audit
    import optimize_final_dsp_fusion as fusion
    import finalize_validated_dsp as final
    start=time.perf_counter();req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerun')
    mp=base.REFERENCE/'recovery4_model.json';req(base.digest(mp)==base.MODEL_HASH,'Reference model mismatch');model=json.loads(mp.read_text(encoding='utf-8'))
    cfg=json.loads(ev.CONFIG.read_text(encoding='utf-8'));ev.extraction.verify_hashes(cfg)
    d,X=base.load_train(cfg,model,ev,audit,fusion);y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();folds=d.outer_fold.to_numpy(int)
    dsp=final.runtime_functions()['predict'](dict(zip(base.FEATURES,X.T)),model);req((int((dsp&y).sum()),int((dsp&~y).sum()))==(3019,31),'DSP training parity failed')
    original=base.fit(X,y);p=base.predict(X,original);req((int((p&y).sum()),int((p&~y).sum()))==(2981,28),'Logistic training parity failed')
    print('Training parity: PASS. 960 fit settings x 6 thresholds = 5760 candidates.',flush=True)
    summary,models=run(X,y,g,folds,d,OUT,not a.no_show)
    for name,counts in [('Baseline',(2978,35)),('Linear2_budget4',(2966,31)),('Linear_any_budget3',None),('Linear5_budget5',(2995,33))]:
        # unrestricted linear subset policy excludes subsets without both core features,
        # so do not assert its previous unrestricted count.
        if counts is not None:
            r=summary[summary.method==name].iloc[0];req((int(r.TP),int(r.FP))==counts,f'{name} outer parity failed')
    ev.extraction.verify_hashes(cfg);req(base.digest(mp)==base.MODEL_HASH,'Reference changed')
    (OUT/'provenance.json').write_text(json.dumps(dict(reference_model_sha256=base.MODEL_HASH,model_hashes={k:base.digest(OUT/f'{k}.json') for k in models},candidates=5760,training_only=True,validation_features_accessed=False,test_features_accessed=False,primary=PRIMARY,policies=POLICIES,raw_subsets=[list(c) for c in SUBSETS],note='Repeatedly explored training groups; not independent. Fit-only background threshold. Inner pooled budget separate. Raw linear terms scaled as previous; new terms standardized on fit data. Candidate models only.'),indent=2),encoding='utf-8')
    print('Linear baseline/compact/full5 outer parity and frozen inputs: PASS');print('Saved:',OUT,'Elapsed:',round(time.perf_counter()-start,2),'s');print('Training only; no validation/test scores or audio read. No reference modified.')
if __name__=='__main__':main()
