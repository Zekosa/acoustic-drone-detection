"""Phase 6.1e: group-aware logistic calibration, training development only.
Run in project root: python optimize_group_calibration.py [--no-show] [--self-test]
Reuses optimize_polynomial_logistic.py and its existing dependencies.
One scalar threshold per fitted model; no group identity at inference.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import optimize_polynomial_logistic as poly
base=poly.base
req=poly.req
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_group_calibration'
RULES=('pooled','upper_quartile','max_group10','max_group5')
CAL=tuple((r,l) for r in RULES for l in poly.LIMITS)
# family filter, feature count, calibration-rule filter, inner pooled budget,
# optional inner worst-background cap, selection objective
POLICIES={
 'Baseline':(('linear',),5,('pooled',),.05,None,'PD'),
 'Linear2_pooled4':(('linear',),2,('pooled',),.04,None,'PD'),
 'Linear5_pooled5':(('linear',),5,('pooled',),.05,None,'PD'),
 'Any_pooled4':(poly.FAMILIES,None,('pooled',),.04,None,'PD'),
 'Any_quartile4':(poly.FAMILIES,None,('upper_quartile',),.04,None,'PD'),
 'Any_max10_4':(poly.FAMILIES,None,('max_group10',),.04,None,'PD'),
 'Any_max5_4':(poly.FAMILIES,None,('max_group5',),.04,None,'PD'),
 'Any_robust4':(poly.FAMILIES,None,RULES,.04,.10,'PD'),
 'Any_robust3':(poly.FAMILIES,None,RULES,.03,.10,'PD'),
 'Linear2_robust4':(('linear',),2,RULES,.04,.10,'PD'),
 'Linear5_robust4':(('linear',),5,RULES,.04,.10,'PD'),
 'Any_macro4':(poly.FAMILIES,None,RULES,.04,.10,'macro_PD'),
 'Any_minimax4':(poly.FAMILIES,None,RULES,.04,.10,'worst_PD'),
}
PRIMARY='Any_robust4'

def order_threshold(sorted_asc,limit):
    req(len(sorted_asc)>0 and 0<=limit<1,'Invalid threshold input')
    return float(sorted_asc[len(sorted_asc)-1-int(np.floor(limit*len(sorted_asc)+1e-10))])

def thresholds(s,y,g):
    """All thresholds derived solely from fitting backgrounds, using strict >."""
    bg=np.sort(s[~y]); groups=[np.sort(s[(g==v)&~y]) for v in np.unique(g[~y])]
    req(np.isfinite(s).all() and len(groups)>0,'Bad calibration data')
    pooled={l:order_threshold(bg,l) for l in poly.LIMITS}
    q={l:float(np.quantile([order_threshold(v,l) for v in groups],.75,method='higher')) for l in poly.LIMITS}
    caps={l:max(order_threshold(v,l) for v in groups) for l in (.05,.10)}
    return np.array([max(pooled[l],q[l]) if r=='upper_quartile' else max(pooled[l],caps[.10]) if r=='max_group10' else max(pooled[l],caps[.05]) if r=='max_group5' else pooled[l] for r,l in CAL])

def metrics(y,p,g):
    m=base.metrics(y,p,g); rates=[p[g==v].mean() for v in np.unique(g[~y])]
    m.update(worst_PFA=float(max(rates)),macro_PFA=float(np.mean(rates)),bg_groups_above5=int(np.sum(np.array(rates)>.05+1e-12)),bg_groups_above10=int(np.sum(np.array(rates)>.10+1e-12)))
    return m

def describe(k,j):
    r,l=CAL[j];return dict(**poly.desc(k,l),cal_index=j,calibration=r)

def search(X,y,g,folds,allowed,cache,verbose=False):
    """Exact held-out group counts via searchsorted; equivalent to score > t.
    No pooled out-of-fold margins are used as training inputs.
    """
    groups=np.unique(g[np.isin(folds,allowed)]); n=np.array([(g==v).sum() for v in groups]); drone=np.array([y[g==v][0] for v in groups]); F=len(poly.FITS); C=len(CAL)
    counts=np.zeros((F,C,len(groups)),dtype=np.int32)
    for held in allowed:
        trset=tuple(f for f in allowed if f!=held);tr=np.isin(folds,trset);te=folds==held
        req(not set(g[tr])&set(g[te]),'Group leakage')
        gl=[(i,g[te]==v) for i,v in enumerate(groups) if np.any(g[te]==v)]
        for k in range(F):
            m=poly.getfit(X,y,g,folds,trset,k,cache);s=poly.score(X[te],m);t=thresholds(poly.score(X[tr],m),y[tr],g[tr])
            for i,ix in gl:
                ss=np.sort(s[ix]);counts[k,:,i]=len(ss)-np.searchsorted(ss,t,side='right')
        if verbose:print(f'  inner held fold {held}, fitting folds {trset}: complete',flush=True)
    tp=counts[:,:,drone].sum(2);fp=counts[:,:,~drone].sum(2);rates=counts/n[None,None,:];dp=rates[:,:,drone];bp=rates[:,:,~drone]
    pdv=tp/n[drone].sum();pfa=fp/n[~drone].sum();macro=dp.mean(2);worst=dp.min(2);maxbg=bp.max(2);mbg=bp.mean(2)
    return [dict(**describe(k,j),PD=float(pdv[k,j]),PFA=float(pfa[k,j]),macro_PD=float(macro[k,j]),worst_PD=float(worst[k,j]),worst_PFA=float(maxbg[k,j]),macro_PFA=float(mbg[k,j]),TP=int(tp[k,j]),FP=int(fp[k,j])) for k in range(F) for j in range(C)]

def feasible(row,policy):
    _,_,_,budget,cap,_=policy
    return row['PFA']<=budget+1e-12 and (cap is None or row['worst_PFA']<=cap+1e-12)

def choose(rows,name):
    policy=POLICIES[name];families,size,rules,budget,cap,obj=policy
    if name=='Baseline':
        return next(r for r in rows if poly.FITS[r['fit_index']]==(.01,'balanced','standard',tuple(range(5)),'linear') and r['calibration']=='pooled' and r['limit']==.04)
    eligible=[r for r in rows if r['family'] in families and (size is None or r['n_features']==size) and r['calibration'] in rules]
    req(bool(eligible),f'Empty selection policy {name}')
    def key(r):
        ok=feasible(r,policy)
        # If infeasible, minimize normalized worst constraint violation, then total.
        v1=max(0.,r['PFA']/budget-1);v2=0. if cap is None else max(0.,r['worst_PFA']/cap-1)
        # Preserve previous pooled PD-first ranking exactly for parity.
        secondary=(r['PD'],r['macro_PD'],r['worst_PD'],-r['PFA'])
        if cap is not None:secondary+=(-r['worst_PFA'],)
        return (ok,-max(v1,v2),-(v1+v2),r[obj],*secondary,-r['n_terms'],-r['fit_index'],-r['limit'],-r['cal_index'])
    return max(eligible,key=key)

def calibrated(X,y,g,folds,allowed,r,cache):
    tr=np.isin(folds,allowed);k=r['fit_index'];j=r['cal_index'];m=dict(poly.getfit(X,y,g,folds,allowed,k,cache));s=poly.score(X[tr],m);t=thresholds(s,y[tr],g[tr])[j];p=s>t
    rule,lim=CAL[j]; rates=metrics(y[tr],p,g[tr]);req(rates['PFA']<=lim+1e-12,'Pooled calibration failed')
    if rule.startswith('max_group'):req(rates['worst_PFA']<=(.10 if rule=='max_group10' else .05)+1e-12,'Group cap failed')
    m.update(threshold=float(t),calibration=rule,calibration_limit=lim,decision='score > threshold',reference_model_sha256=base.MODEL_HASH)
    return m,rates

def run(X,y,g,folds,d,out,show=False,verbose=True):
    allfolds=tuple(sorted(set(folds)));req(len(allfolds)==5,'Expected five folds');req(all(len(set(folds[g==v]))==1 and len(set(y[g==v]))==1 for v in set(g)),'Group or label mismatch')
    req(all(y[folds==f].any() and (~y[folds==f]).any() for f in allfolds),'Each fold needs both classes')
    cache={};dec={k:np.zeros(len(y),bool) for k in POLICIES};sel=[];foldmodels={k:{} for k in POLICIES};inner=[];margins={k:np.zeros(len(y)) for k in POLICIES}
    for held in allfolds:
        allowed=tuple(f for f in allfolds if f!=held);te=folds==held
        rows=search(X,y,g,folds,allowed,cache,verbose);inner.extend(dict(outer_fold=int(held),**r) for r in rows)
        for name in POLICIES:
            r=choose(rows,name);m,cal=calibrated(X,y,g,folds,allowed,r,cache);s=poly.score(X[te],m);p=s>m['threshold'];dec[name][te]=p;margins[name][te]=s-m['threshold'];foldmodels[name][str(int(held))]=m
            sel.append(dict(method=name,outer_fold=int(held),**describe(r['fit_index'],r['cal_index']),inner_PD=r['PD'],inner_PFA=r['PFA'],inner_worst_PFA=r['worst_PFA'],inner_feasible=feasible(r,POLICIES[name]),fit_PFA=cal['PFA'],fit_worst_PFA=cal['worst_PFA'],**metrics(y[te],p,g[te])))
        if verbose:print(f'Outer fold {held}/5 complete',flush=True)
    rows=search(X,y,g,folds,allfolds,cache,verbose);models={};full=[]
    for name in POLICIES:
        r=choose(rows,name);m,cal=calibrated(X,y,g,folds,allfolds,r,cache);models[name]=m
        full.append(dict(method=name,**describe(r['fit_index'],r['cal_index']),CV_PD=r['PD'],CV_PFA=r['PFA'],CV_worst_PFA=r['worst_PFA'],CV_feasible=feasible(r,POLICIES[name]),**cal))
    summary=pd.DataFrame([dict(method=k,**metrics(y,p,g)) for k,p in dec.items()]);summary['pooled_feasible']=summary.PFA<=.05+1e-12;summary['robust_feasible']=summary.pooled_feasible&(summary.worst_PFA<=.10+1e-12)
    groups=pd.DataFrame([dict(group=v,label='drone' if y[g==v][0] else 'background',clips=int((g==v).sum()),**{k:float(p[g==v].mean()) for k,p in dec.items()}) for v in sorted(set(g))])
    paired=[]
    for ref in ('Baseline','Linear2_pooled4','Linear5_pooled5','Any_pooled4'):
        b=dec[ref]
        for k,p in dec.items():paired.append(dict(reference=ref,method=k,recovered_FN=int((~b&p&y).sum()),lost_TP=int((b&~p&y).sum()),new_FP=int((~b&p&~y).sum()),removed_FP=int((b&~p&~y).sum())))
    paired=pd.DataFrame(paired);selection=pd.DataFrame(sel);full=pd.DataFrame(full)
    # Select best CV setting by calibration family for diagnostics only.
    out.mkdir(parents=True,exist_ok=False)
    for name,df in [('nested_metrics',summary),('outer_selection',selection),('inner_search',pd.DataFrame(inner)),('full_training_cv_search',pd.DataFrame(rows)),('full_training_selected',full),('paired_changes',paired),('group_rates',groups)]:df.to_csv(out/f'{name}.csv',index=False)
    d[['filename','label','group','outer_fold']].assign(**dec).to_csv(out/'outer_decisions.csv',index=False)
    d[['filename','label','group','outer_fold']].assign(**margins).to_csv(out/'outer_margins.csv',index=False)
    for name,m in models.items():(out/f'{name}.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8')
    (out/'outer_models.json').write_text(json.dumps(foldmodels,indent=2,allow_nan=False),encoding='utf-8')
    cols=['method','PD','PFA','macro_PD','worst_PD','worst_PFA','bg_groups_above5','bg_groups_above10','TP','FP','BA','pooled_feasible','robust_feasible']
    print('\nNESTED TRAINING-DEVELOPMENT (not independent)\n',summary[cols].round(4).to_string(index=False));print('\nPAIRED CHANGES VS BASELINE\n',paired[paired.reference=='Baseline'].to_string(index=False));print('\nPRIMARY OUTER SETTINGS\n',selection[selection.method==PRIMARY].round(4).to_string(index=False));print('\nFULL-TRAINING FITS (apparent)\n',full.round(4).to_string(index=False));print('\nGROUP RATES\n',groups.round(4).to_string(index=False))
    figures(summary,groups,selection,paired,out,show)
    return summary,models,dec

def figures(s,g,sel,pair,out,show):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(15,6))
    for a,col,label,cap in [(ax[0],'PFA','Pooled PFA [%]',5),(ax[1],'worst_PFA','Worst background-group PFA [%]',10)]:
        for _,r in s.iterrows():
            a.scatter(100*r[col],100*r.PD,s=35);a.annotate(r.method,(100*r[col],100*r.PD),xytext=(4,3),textcoords='offset points',fontsize=7)
        a.axvline(cap,ls='--',color='black');a.set(xlabel=label,ylabel='PD [%]');a.grid(alpha=.2);a.margins(.18)
    fig.suptitle('Nested operating points (training development)');fig.tight_layout();fig.savefig(out/'01_operating_points.png',dpi=150)
    names=['Baseline','Linear2_pooled4','Linear5_pooled5','Any_pooled4','Any_quartile4','Any_max10_4','Any_max5_4','Any_robust4','Any_robust3','Any_macro4','Any_minimax4'];z=s.set_index('method').loc[names];x=np.arange(len(z));fig,ax=plt.subplots(1,2,figsize=(16,6))
    for a,cols in [(ax[0],['PD','macro_PD','worst_PD']),(ax[1],['PFA','worst_PFA'])]:
        for i,col in enumerate(cols):a.bar(x+(i-(len(cols)-1)/2)*.24,100*z[col],width=.24,label=col)
        a.set_xticks(x,names,rotation=40,ha='right');a.set_ylabel('Rate [%]');a.legend();a.grid(axis='y',alpha=.2)
    ax[1].axhline(5,ls='--',color='black');ax[1].axhline(10,ls=':',color='black');fig.tight_layout();fig.savefig(out/'02_robustness_metrics.png',dpi=150)
    names=['Baseline','Linear2_pooled4','Linear5_pooled5','Any_robust4','Any_macro4','Any_minimax4'];fig,ax=plt.subplots(2,1,figsize=(15,8))
    for a,label in zip(ax,['drone','background']):
        z=g[g.label==label];x=np.arange(len(z))
        for i,k in enumerate(names):a.bar(x+(i-2.5)*.13,100*z[k],width=.13,label=k)
        a.set_xticks(x,[v.replace('drone_interval_','D').replace('background_block_','B') for v in z.group],rotation=25);a.set_ylabel('PD [%]' if label=='drone' else 'PFA [%]');a.legend(ncol=3,fontsize=8)
        if label=='background':a.axhline(5,ls='--',color='black');a.axhline(10,ls=':',color='black')
    fig.tight_layout();fig.savefig(out/'03_groups.png',dpi=150)
    names=['Any_pooled4','Any_quartile4','Any_max10_4','Any_max5_4','Any_robust4','Any_robust3','Linear2_robust4','Linear5_robust4','Any_macro4','Any_minimax4'];fig,ax=plt.subplots(1,2,figsize=(15,7));z=pair[pair.reference=='Baseline'].set_index('method').loc[names];x=np.arange(len(z))
    for a,cols in [(ax[0],['recovered_FN','lost_TP']),(ax[1],['removed_FP','new_FP'])]:
        for i,col in enumerate(cols):a.barh(x+(i-.5)*.35,z[col],height=.35,label=col)
        a.set_yticks(x,names);a.invert_yaxis();a.set_xlabel('Clips');a.legend()
    fig.suptitle('Paired changes relative to original logistic regression');fig.tight_layout();fig.savefig(out/'04_paired_changes.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def self_test():
    poly.self_test()
    s=np.array([0.,1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,10.]);y=np.array([False]*10+[True]*2);g=np.array(['a']*5+['b']*5+['d']*2)
    ts=thresholds(s,y,g)
    for j,(r,l) in enumerate(CAL):
        req(ts[j]>=base.threshold(s,y,l),'Nonpooled threshold too low');p=s>ts[j];req(p[~y].mean()<=l+1e-12,'Calibration count')
        if r.startswith('max_group'):req(max(p[g=='a'].mean(),p[g=='b'].mean())<=(.1 if r=='max_group10' else .05),'Group cap')
    ss=np.array([1.,2.,2.,4.]);t=np.array([0.,2.,4.,5.]);req(np.array_equal(len(ss)-np.searchsorted(ss,t,side='right'),(ss[:,None]>t).sum(0)),'Tie handling')
    req(np.array_equal(ts,thresholds(s+np.where(y,1000,0),y,g)),'Drone scores affected calibration')
    print('Group calibration tests (pooled parity, caps, strict ties, background-only): PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');a=ap.parse_args();self_test()
    if a.self_test:return
    if a.no_show:
        import matplotlib;matplotlib.use('Agg')
    import evaluate_frozen_dsp_validation as ev
    import investigate_residual_errors as audit
    import optimize_final_dsp_fusion as fusion
    import finalize_validated_dsp as final
    start=time.perf_counter();req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerun');mp=base.REFERENCE/'recovery4_model.json';req(base.digest(mp)==base.MODEL_HASH,'Reference model mismatch');model=json.loads(mp.read_text(encoding='utf-8'));cfg=json.loads(ev.CONFIG.read_text(encoding='utf-8'));ev.extraction.verify_hashes(cfg)
    d,X=base.load_train(cfg,model,ev,audit,fusion);y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();folds=d.outer_fold.to_numpy(int)
    dsp=final.runtime_functions()['predict'](dict(zip(base.FEATURES,X.T)),model);req((int((dsp&y).sum()),int((dsp&~y).sum()))==(3019,31),'DSP training parity failed')
    print(f'Training parity: PASS. {len(poly.FITS)} fit settings x {len(CAL)} calibration settings = {len(poly.FITS)*len(CAL)} candidates.',flush=True)
    summary,models,dec=run(X,y,g,folds,d,OUT,not a.no_show)
    for name,expected in [('Baseline',(2978,35)),('Linear2_pooled4',(2966,31)),('Linear5_pooled5',(2995,33))]:
        r=summary[summary.method==name].iloc[0];req((int(r.TP),int(r.FP))==expected,f'{name} prior outer count parity failed')
    ev.extraction.verify_hashes(cfg);req(base.digest(mp)==base.MODEL_HASH,'Reference changed')
    (OUT/'provenance.json').write_text(json.dumps(dict(training_only=True,validation_scores_accessed=False,test_scores_accessed=False,primary=PRIMARY,policies=POLICIES,calibrations=CAL,candidates=len(poly.FITS)*len(CAL),model_hashes={k:base.digest(OUT/f'{k}.json') for k in models},reference_model_sha256=base.MODEL_HASH,note='Repeated training folds; fit-score calibration; global scalar threshold; caps are empirical, not guarantees. Full training candidates not final selected models.'),indent=2),encoding='utf-8')
    print('Prior pooled-model outer counts and frozen inputs: PASS');print('Saved:',OUT,'Elapsed:',round(time.perf_counter()-start,2),'s');print('No validation/test scores or audio read. Reference unchanged.')
if __name__=='__main__':main()
