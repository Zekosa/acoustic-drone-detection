"""Phase 6.1c: exhaustive logistic subsets; training only.
Requires optimize_logistic_fusion.py and its existing dependencies.
python optimize_logistic_subsets.py [--no-show] [--self-test]
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import argparse, itertools, json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import optimize_logistic_fusion as prev
base=prev.base
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_logistic_subsets'
SUBSETS=tuple(c for n in range(1,6) for c in itertools.combinations(range(5),n))
LIMITS=(.01,.02,.025,.03,.04,.05)
FITS=list(itertools.product(prev.LAMBDAS,prev.WEIGHTS,prev.SCALERS,SUBSETS))
BASELINE=(FITS.index((.01,'balanced','standard',tuple(range(5)))),.04)
REQ=prev.req
POLICIES={'Baseline':(5,.05),'Full5_budget5':(5,.05), 'Any_budget3':(None,.03), 'Any_budget4':(None,.04), 'Any_budget5':(None,.05), **{f'Size{n}_budget4':(n,.04) for n in range(1,6)}}

def desc(k,lim):
    lam,w,s,cols=FITS[k]
    return dict(fit_index=k,limit=lim,lambda_l2=lam,weighting=w,scaler=s,n_features=len(cols),subset=' + '.join(base.SHORT[j] for j in cols))

def select(rows, n, budget):
    eligible=[r for r in rows if n is None or r['n_features']==n]
    def key(r):
        ok=r['PFA']<=budget+1e-12
        return (ok,0 if ok else -r['PFA'],r['PD'],r['macro_PD'],r['worst_PD'],-r['PFA'],-r['n_features'],-r['fit_index'],-r['limit'])
    r=max(eligible,key=key)
    return r

def choices(rows):
    lookup={(r['fit_index'],r['limit']):r for r in rows}
    return {name:lookup[BASELINE] if name=='Baseline' else select(rows,n,b) for name,(n,b) in POLICIES.items()}

def calc_metrics(y,p,g):
    return base.metrics(y,p,g)

def search(X,y,g,folds,allowed,cache,verbose=False):
    idx=np.flatnonzero(np.isin(folds,allowed)); yi=y[idx]; gi=g[idx]
    pred=np.zeros((len(FITS)*len(LIMITS),len(idx)),bool)
    aucs=np.zeros(len(FITS))
    for held in allowed:
        trset=tuple(f for f in allowed if f!=held); tr=np.isin(folds,trset); te=folds==held
        REQ(not set(g[tr])&set(g[te]),'Group leakage')
        loc=folds[idx]==held
        for k,spec in enumerate(FITS):
            key=(trset,k)
            if key not in cache:cache[key]=prev.fit(X[tr],y[tr],g[tr],spec)
            m=cache[key]; s=prev.score(X[te],m); cal=prev.score(X[tr],m)
            aucs[k]+=base.auc(y[te],s)
            for j,lim in enumerate(LIMITS):pred[k*len(LIMITS)+j,loc]=s>base.threshold(cal,y[tr],lim)
        if verbose:print(f'  inner held fold {held}, train folds {trset}: complete',flush=True)
    # Vectorized metrics across configurations; never select using outer labels.
    tp=pred[:,yi].sum(1); fp=pred[:,~yi].sum(1); pdv=tp/yi.sum(); pfa=fp/(~yi).sum()
    gr=np.column_stack([pred[:,gi==v].mean(1) for v in np.unique(gi[yi])]); macro=gr.mean(1); worst=gr.min(1)
    rows=[]
    for k in range(len(FITS)):
        for j,lim in enumerate(LIMITS):
            i=k*len(LIMITS)+j
            rows.append(dict(**desc(k,lim),PD=float(pdv[i]),PFA=float(pfa[i]),macro_PD=float(macro[i]),worst_PD=float(worst[i]),TP=int(tp[i]),FP=int(fp[i]),mean_fold_AUC=float(aucs[k]/len(allowed))))
    return rows

def fit_model(X,y,g,tr,r,cache=None,trset=None):
    k=r['fit_index']; lim=r['limit']; key=(trset,k)
    if cache is not None and key in cache:m=dict(cache[key])
    else:
        m=prev.fit(X[tr],y[tr],g[tr],FITS[k]);
        if cache is not None:cache[key]=m.copy()
    m['threshold']=base.threshold(prev.score(X[tr],m),y[tr],lim); m['calibration_limit']=lim
    m['reference_model_sha256']=base.MODEL_HASH; m['decision']='score > threshold'
    return m

def nested(X,y,g,folds,verbose=True):
    allfolds=tuple(sorted(set(folds))); REQ(len(allfolds)==5,'Expected five folds')
    REQ(all(y[folds==f].any() and (~y[folds==f]).any() for f in allfolds),'Each fold needs both classes')
    REQ(all(len(set(folds[g==v]))==1 for v in set(g)),'Source group overlap')
    cache={}; decisions={k:np.zeros(len(y),bool) for k in POLICIES}; selected=[]; inner=[]
    for held in allfolds:
        allowed=tuple(f for f in allfolds if f!=held); tr=np.isin(folds,allowed); te=folds==held
        rows=search(X,y,g,folds,allowed,cache,verbose)
        inner.extend(dict(outer_fold=int(held),**r) for r in rows)
        for name,r in choices(rows).items():
            m=fit_model(X,y,g,tr,r,cache,allowed); s=prev.score(X[te],m); p=s>m['threshold']; decisions[name][te]=p
            budget=POLICIES[name][1]
            selected.append(dict(method=name,outer_fold=int(held),**desc(r['fit_index'],r['limit']),inner_PD=r['PD'],inner_PFA=r['PFA'],inner_feasible=bool(r['PFA']<=budget+1e-12),held_AUC=base.auc(y[te],s),**calc_metrics(y[te],p,g[te])))
        if verbose:print(f'Outer fold {held}/5 complete',flush=True)
    fullrows=search(X,y,g,folds,allfolds,cache,verbose)
    models={}; full=[]
    for name,r in choices(fullrows).items():
        m=fit_model(X,y,g,np.ones(len(y),bool),r,cache,allfolds); m['selection']='training-only grouped CV'; models[name]=m
        s=prev.score(X,m); full.append(dict(method=name,**desc(r['fit_index'],r['limit']),CV_PD=r['PD'],CV_PFA=r['PFA'],**calc_metrics(y,s>m['threshold'],g),AUC=base.auc(y,s)))
    return decisions,selected,inner,fullrows,models,full

def correlations(X,y,g):
    def corr(a):return pd.DataFrame(a,columns=base.SHORT).corr(method='spearman')
    ranks=np.column_stack([rankdata(X[:,j]) for j in range(X.shape[1])]); centered=ranks.copy()
    for v in np.unique(g):
        ix=g==v; centered[ix]-=ranks[ix].mean(0)
    within=pd.DataFrame(centered,columns=base.SHORT).corr()
    return {'pooled_spearman':corr(X),'drone_spearman':corr(X[y]),'background_spearman':corr(X[~y]),'within_group_rank_correlation':within}

def figures(summary, best, groups, corrs, out, show):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(14,6))
    for n,d in best.groupby('n_features'):
        ax[0].scatter(100*d.PFA,100*d.PD,label=f'{n} features',s=30)
    ax[0].axvline(5,ls='--',color='black'); ax[0].set(xlabel='PFA [%]',ylabel='PD [%]',title='Best per subset (selection-biased CV)');ax[0].legend()
    for _,r in summary.iterrows():
        ax[1].scatter(100*r.PFA,100*r.PD,s=45); ax[1].annotate(r.method,(100*r.PFA,100*r.PD),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax[1].axvline(5,ls='--',color='black');ax[1].set(xlabel='PFA [%]',ylabel='PD [%]',title='Nested outer development');fig.tight_layout();fig.savefig(out/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,5)); d=summary[summary.method.str.startswith('Size')]; x=np.arange(len(d))
    ax[0].bar(x,100*d.PD);ax[0].set_ylabel('PD [%]');ax[1].bar(x,100*d.PFA);ax[1].axhline(5,ls='--',color='black');ax[1].set_ylabel('PFA [%]')
    for a in ax:a.set_xticks(x,[f'{i+1} features' for i in x]);a.set_xlabel('Subset size')
    fig.suptitle('Nested selection by subset size (4% inner pooled budget)');fig.tight_layout();fig.savefig(out/'02_subset_size.png',dpi=150)
    fig,ax=plt.subplots(2,2,figsize=(13,10),layout='constrained')
    for a,(name,c) in zip(ax.ravel(),corrs.items()):
        im=a.imshow(c.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm');a.set_xticks(range(5),base.SHORT,rotation=35,ha='right');a.set_yticks(range(5),base.SHORT);a.set_title(name.replace('_',' '))
        for i,j in itertools.product(range(5),repeat=2):a.text(j,i,f'{c.iloc[i,j]:.2f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.8);fig.savefig(out/'03_correlations.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(14,8)); names=['Baseline','Full5_budget5','Any_budget3','Any_budget4','Any_budget5']
    for a,label in zip(ax,['drone','background']):
        d=groups[groups.label==label]; x=np.arange(len(d));
        for j,n in enumerate(names):a.bar(x+(j-2)*.16,100*d[n],width=.16,label=n)
        a.set_xticks(x,[v.replace('drone_interval_','D').replace('background_block_','B') for v in d.group]);a.set_ylabel('PD [%]' if label=='drone' else 'PFA [%]');a.legend(fontsize=8)
        if label=='background':a.axhline(5,ls='--',color='black')
    fig.tight_layout();fig.savefig(out/'04_groups.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def run(X,y,g,folds,d,out,show,verbose=True):
    dec,sel,inner,rows,models,full=nested(X,y,g,folds,verbose)
    summary=pd.DataFrame([dict(method=k,**calc_metrics(y,p,g)) for k,p in dec.items()]);summary['feasible']=summary.PFA<=.05+1e-12
    baseline=dec['Baseline'];paired=pd.DataFrame([dict(method=k,recovered_FN=int((~baseline&p&y).sum()),lost_TP=int((baseline&~p&y).sum()),new_FP=int((~baseline&p&~y).sum()),removed_FP=int((baseline&~p&~y).sum())) for k,p in dec.items()])
    groups=pd.DataFrame([dict(group=k,label='drone' if y[g==k][0] else 'background',clips=int((g==k).sum()),**{n:float(p[g==k].mean()) for n,p in dec.items()}) for k in sorted(set(g))]); corrs=correlations(X,y,g)
    best=pd.DataFrame([select([r for r in rows if r['subset']==s],None,.05) for s in dict.fromkeys(r['subset'] for r in rows)]).sort_values(['n_features','PD'],ascending=[True,False]);best['feasible']=best.PFA<=.05+1e-12
    selection=pd.DataFrame(sel);full=pd.DataFrame(full)
    out.mkdir(parents=True,exist_ok=False)
    for name,df in [('nested_metrics',summary),('outer_selection',selection),('inner_search',pd.DataFrame(inner)),('full_training_cv_search',pd.DataFrame(rows)),('best_per_subset',best),('full_training_selected',full),('paired_changes',paired),('group_rates',groups)]:df.to_csv(out/f'{name}.csv',index=False)
    d[['filename','label','group','outer_fold']].assign(**dec).to_csv(out/'outer_decisions.csv',index=False)
    for name,c in corrs.items():c.to_csv(out/f'{name}.csv')
    for name,m in models.items():(out/f'{name}.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8')
    print('\nNESTED TRAINING-DEVELOPMENT (not independent)\n',summary.round(4).to_string(index=False));print('\nPAIRED CHANGES VS BASELINE\n',paired.to_string(index=False))
    print('\nOUTER SELECTED SETTINGS\n',selection[['outer_fold','method','subset','lambda_l2','weighting','scaler','limit','inner_PD','inner_PFA','inner_feasible','PD','PFA']].round(4).to_string(index=False))
    print('\nBEST PER SUBSET (selection-biased CV)\n',best[['subset','n_features','lambda_l2','weighting','scaler','limit','PD','PFA','macro_PD','worst_PD','feasible']].round(4).to_string(index=False))
    print('\nFULL TRAINING FITS (apparent)\n',full.round(4).to_string(index=False));print('\nGROUP RATES\n',groups.round(4).to_string(index=False))
    for name,c in corrs.items():print('\n'+name+'\n',c.round(3).to_string())
    figures(summary,best,groups,corrs,out,show)
    return summary,models

def self_test():
    prev.self_test();REQ(len(SUBSETS)==31 and len(FITS)==930 and len(FITS)*len(LIMITS)==5580,'Search count')
    r=dict(fit_index=0,limit=.04,n_features=1,PD=.9,PFA=.04,macro_PD=.9,worst_PD=.8)
    q=dict(r,fit_index=1,PD=.95,PFA=.05);REQ(select([r,q],None,.04)==r and select([r,q],None,.03)==r and select([r,q],None,.05)==q,'Budget rank')
    rng=np.random.default_rng(42);y=np.tile(np.repeat([False,True],8),5);folds=np.repeat(np.arange(1,6),16);g=np.array([f'{f}_{int(c)}' for f,c in zip(folds,y)]);X=rng.normal(size=(len(y),5))+y[:,None]*2
    r=dict(fit_index=BASELINE[0],limit=.04);tr=folds!=5;m=fit_model(X,y,g,tr,r);X2=X.copy();X2[~tr]+=100;REQ(m==fit_model(X2,y,g,tr,r),'Held fold affected fit')
    c=correlations(X,y,g);REQ(np.allclose(c['pooled_spearman'],c['pooled_spearman'].T) and np.allclose(np.diag(c['within_group_rank_correlation']),1),'Correlation check')
    print('Subset checks (31 subsets, 5580 settings, budgets, holdout isolation, correlation): PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');a=ap.parse_args();self_test()
    if a.self_test:return
    if a.no_show:
        import matplotlib;matplotlib.use('Agg')
    import evaluate_frozen_dsp_validation as ev
    import investigate_residual_errors as audit
    import optimize_final_dsp_fusion as fusion
    import finalize_validated_dsp as final
    start=time.perf_counter();REQ(not OUT.exists(),f'{OUT} exists; preserve or rename before rerun')
    mp=base.REFERENCE/'recovery4_model.json';REQ(base.digest(mp)==base.MODEL_HASH,'Reference model mismatch');model=json.loads(mp.read_text(encoding='utf-8'))
    cfg=json.loads(ev.CONFIG.read_text(encoding='utf-8'));ev.extraction.verify_hashes(cfg)
    d,X=base.load_train(cfg,model,ev,audit,fusion);y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();folds=d.outer_fold.to_numpy(int)
    dsp=final.runtime_functions()['predict'](dict(zip(base.FEATURES,X.T)),model);REQ((int((dsp&y).sum()),int((dsp&~y).sum()))==(3019,31),'DSP training parity failed')
    original=base.fit(X,y);p=base.predict(X,original);REQ((int((p&y).sum()),int((p&~y).sum()))==(2981,28),'Logistic training parity failed')
    print('Training parity: PASS. 930 fit settings x 6 thresholds = 5580 candidates.',flush=True)
    summary,models=run(X,y,g,folds,d,OUT,not a.no_show)
    b=summary[summary.method=='Baseline'].iloc[0];REQ((int(b.TP),int(b.FP))==(2978,35),'Baseline outer parity failed')
    ev.extraction.verify_hashes(cfg);REQ(base.digest(mp)==base.MODEL_HASH,'Reference changed')
    (OUT/'provenance.json').write_text(json.dumps(dict(reference_model_sha256=base.MODEL_HASH,model_hashes={k:base.digest(OUT/f'{k}.json') for k in models},candidates=5580,training_only=True,validation_features_accessed=False,test_features_accessed=False,primary='Any_budget4',policy_budgets={k:v[1] for k,v in POLICIES.items()},note='Nested selection on repeatedly explored training groups; not independent. Calibration on fit background, inner budget on held-out predictions. Models are candidates only.'),indent=2),encoding='utf-8')
    print('Baseline outer parity and frozen inputs: PASS');print('Saved:',OUT,'Elapsed:',round(time.perf_counter()-start,2),'s');print('Training only; no validation/test scores or audio read. No reference modified.')
if __name__=='__main__':main()
