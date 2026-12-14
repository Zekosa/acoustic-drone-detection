"""Extended RF study, TRAINING ONLY. Run at repo root, after train_random_forest_fusion.py.
Uses existing six-feature and expanded raw training archives. No validation/test inputs.
OOB is clip-bootstrap, not group-independent; outer evaluation is group-disjoint.
"""
import train_random_forest_fusion as rf
import train_svm_fusion as base
import optimize_expanded_feature_bank as bank
import optimize_svm_features as sf
import argparse, itertools, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_random_forest_optimization'
req=base.req
metrics=rf.metrics
# spec: n_trees, depth, min_leaf, max_features, weight, representation
ANCHOR=(64,3,2,'sqrt','balanced','six')
SPECS=list(dict.fromkeys([ANCHOR]+[
    (64,d,l,m,'balanced','six') for d,l,m in itertools.product((3,6,10,None),(2,8),('sqrt',1.0))]+[
    (n,6,2,'sqrt','balanced','six') for n in (32,128,256)]+[
    (64,d,2,'sqrt','group_balanced','six') for d in (3,6,10,None)]+[
    (64,d,2,'sqrt','balanced',rep) for d,rep in itertools.product((3,6,10),('periodic2','spectral4','drop_flatness','drop_acf','expanded10','expanded14'))]))
# Strict threshold from in-bag/full-fit or OOB training scores; optional background-group cap.
CAL=[(source,lim,cap) for source in ('fit','oob') for lim,cap in ((.02,None),(.03,None),(.04,None),(.05,None),(.03,.10),(.04,.10))]

def describe(s):
    n,d,l,m,w,r=s
    return dict(n_trees=n,max_depth=d,min_leaf=l,max_features=m,weighting=w,representation=r)

def cols_for(X,y,g,r):
    fixed={'six':(0,1,2,3,4,5),'periodic2':(1,4),'spectral4':(0,2,3,5),'drop_flatness':(0,1,2,3,4),'drop_acf':(0,1,2,3,5)}
    if r in fixed:return fixed[r]
    return sf.rank(X,y,g,'marginal','linear',maximum=int(r.removeprefix('expanded')))

def fit(X,y,g,s,cols):
    n,d,l,m,w,r=s
    e=RandomForestClassifier(n_estimators=n,max_depth=d,min_samples_leaf=l,max_features=m,bootstrap=True,oob_score=True,n_jobs=1,random_state=42,criterion='gini')
    # sklearn emits this warning for zero-vote rows; handled explicitly below.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Some inputs do not have OOB scores.*',category=UserWarning)
        e.fit(X[:,cols],y.astype(int),sample_weight=base.weights(y,g,w))
    req(np.array_equal(e.classes_,[0,1]),'Class order')
    return e

def conservative_oob(o):
    """Return calibration scores and missing-vote mask, not imputed predictions.

    A missing row is all zeros (no contributing trees). Give that row the
    maximum possible score solely for threshold calibration. Thus no missing
    background sample is silently counted as an easy negative or dropped from
    a pooled/group denominator. With strict >, the calibration false-alarm
    count is an upper bound over any completion of missing scores in [0,1].
    """
    o=np.asarray(o,dtype=float)
    req(o.ndim==2 and o.shape[1]==2 and np.isfinite(o).all(),'Invalid OOB probability array')
    req(np.all(o>=0) and np.all(o<=1+1e-12),'Invalid OOB probability values')
    missing=np.all(o==0,axis=1)
    req(np.allclose(o[~missing].sum(1),1),'Malformed nonmissing OOB probabilities')
    req((~missing).any(),'All OOB votes missing; increase tree count')
    return np.where(missing,1.,o[:,1]),missing

def threshold(scores,y,g,c):
    _,lim,cap=c
    return rf.calibrate(scores,y,g,(lim,cap))

def rates_at(scores,y,g,cal):
    return np.array([threshold(scores[c[0]],y,g,c) for c in cal])

class Engine:
    def __init__(self,X,y,g,f,S,C):self.X=X;self.y=y;self.g=g;self.f=f;self.S=S;self.C=C;self.cache={};self.ranks={}
    def fitted(self,allowed,s):
        tr=np.isin(self.f,allowed);X,y,g=self.X[tr],self.y[tr],self.g[tr];r=s[-1];key=(allowed,r)
        if key not in self.ranks:self.ranks[key]=cols_for(X,y,g,r)
        cols=self.ranks[key];e=fit(X,y,g,s,cols);v=rf.score(e,X[:,cols]);o=e.oob_decision_function_
        o,missing=conservative_oob(o)
        e.oob_missing_count_=int(missing.sum());e.oob_missing_background_=int((missing&~y).sum())
        if missing.any():
            print(f'OOB coverage: {s[0]} trees, {missing.sum()}/{len(y)} missing votes ({e.oob_missing_background_} background); conservative calibration bound applied.',flush=True)
        t=rates_at({'fit':v,'oob':o},y,g,self.C)
        return e,cols,t,v,o
    def get(self,allowed,s):
        key=(allowed,s)
        if key not in self.cache:
            tr=np.isin(self.f,allowed);e,cols,t,v,o=self.fitted(allowed,s);h=np.full(len(self.y),np.nan);h[~tr]=rf.score(e,self.X[~tr][:,cols]);self.cache[key]=(h,t,rf.complexity(e)['nodes'])
        return self.cache[key]
    def search(self,allowed):
        y,g,f=self.y,self.g,self.f;ix=np.isin(f,allowed);rows=[]
        for s in self.S:
            p=np.zeros((len(self.C),len(y)),bool);nodes=[];au=[];pa=[]
            for k in allowed:
                h,t,n=self.get(tuple(j for j in allowed if j!=k),s);te=f==k;p[:,te]=h[te][None,:]>t[:,None];nodes.append(n);au.append(roc_auc_score(y[te],h[te]));pa.append(roc_auc_score(y[te],h[te],max_fpr=.05))
            for j,c in enumerate(self.C):rows.append(dict(spec=s,cal=c,nodes=float(np.mean(nodes)),fold_auc=float(np.mean(au)),fold_pauc=float(np.mean(pa)),**metrics(y[ix],p[j,ix],g[ix])))
        return rows

def choose(rows,mode,source=None,rep=None):
    pool=[r for r in rows if (source is None or r['cal'][0]==source) and (rep is None or r['spec'][-1]==rep)]
    def key(r):
        ok=r['PFA']<=.04+1e-12;w=r['worst_PFA']<=.10+1e-12
        return (ok,0 if ok else -r['PFA'],w if mode=='robust' else True,-r['worst_PFA'] if mode=='robust' and not w else 0,r['PD'],r['macro_PD'],-r['PFA'],-r['nodes'])
    return max(pool,key=key)

def controls(S,C):
    out={}
    for d in (3,6,10,None):
        s=(64,d,2,'sqrt','balanced','six')
        if s in S:out['Depth_'+str(d)]=(s,('fit',.04,None))
    for n in (32,64,128,256):
        s=(n,6,2,'sqrt','balanced','six')
        if s in S:out['Trees_'+str(n)]=(s,('fit',.04,None))
    for r in ('periodic2','spectral4','drop_flatness','drop_acf','six','expanded10','expanded14'):
        s=(64,6,2,'sqrt','balanced',r)
        if s in S:out['Features_'+r]=(s,('fit',.04,None))
    return {n:(s,c) for n,(s,c) in out.items() if c in C}

def run(X,y,g,f,keys,S=SPECS,C=CAL,verbose=True):
    req(np.isfinite(X).all() and all(len(set(f[g==k]))==1 and len(set(y[g==k]))==1 for k in set(g)),'Bad input or group overlap')
    eng=Engine(X,y,g,f,S,C);folds=tuple(sorted(set(f)));fixed=controls(S,C)
    pol={'RF_fit_pool':('pooled','fit',None),'RF_oob_pool':('pooled','oob',None),'RF_fit_robust':('robust','fit',None),'RF_oob_robust':('robust','oob',None),'RF_any_robust':('robust',None,None)}
    if any(s[-1]=='six' for s in S):pol['RF_six_robust']=('robust',None,'six')
    names=[*pol,*fixed];dec={n:np.zeros(len(y),bool) for n in names};margin={n:np.zeros(len(y)) for n in names};sel=[];features=[];calrows=[];rocrows=[];searchlog=[]
    for held in folds:
        allowed=tuple(k for k in folds if k!=held);tr=f!=held;te=~tr;rows=eng.search(allowed);fitted={}
        searchlog.extend(dict(outer_fold=int(held),**describe(q['spec']),source=q['cal'][0],limit=q['cal'][1],group_cap=q['cal'][2],**{k:v for k,v in q.items() if k not in ('spec','cal')}) for q in rows)
        choices={n:(q['spec'],q['cal']) for n,p in pol.items() for q in [choose(rows,*p)]};choices.update(fixed)
        for n,(s,c) in choices.items():
            if s not in fitted:fitted[s]=eng.fitted(allowed,s)
            e,cols,t,v,o=fitted[s];cut=t[C.index(c)];h=rf.score(e,X[te][:,cols]);dec[n][te]=h>cut;margin[n][te]=h-cut
            met=metrics(y[te],dec[n][te],g[te]);sel.append(dict(model=n,outer_fold=int(held),**describe(s),source=c[0],limit=c[1],group_cap=c[2],threshold=cut,n_features=len(cols),oob_missing=e.oob_missing_count_,oob_missing_background=e.oob_missing_background_,**rf.complexity(e),**met,auc=roc_auc_score(y[te],h),pauc=roc_auc_score(y[te],h,max_fpr=.05)))
            features.extend(dict(model=n,outer_fold=int(held),family=keys[j][0],feature=keys[j][1]) for j in cols)
            if n in pol:
                for src in ('fit','oob'):
                    alt=(src,c[1],c[2]);tc=threshold(v if src=='fit' else o,y[tr],g[tr],alt);p=h>tc
                    calrows.append(dict(model=n,outer_fold=int(held),source=src,threshold=tc,fit_PFA=float((v[~y[tr]]>tc).mean()),oob_PFA_upper=float((o[~y[tr]]>tc).mean()),oob_missing=e.oob_missing_count_,oob_missing_background=e.oob_missing_background_,**metrics(y[te],p,g[te])))
            if n in pol or n.startswith('Depth_'):
                fa,pd_,_=roc_curve(y[te],h);grid=np.linspace(0,.1,101);vals=np.array([max(pd_[fa<=a+1e-12],default=0) for a in grid]);rocrows.extend(dict(model=n,outer_fold=int(held),PFA=a,PD=b) for a,b in zip(grid,vals))
        if verbose:print(f'Nested outer fold {held}/{len(folds)} complete',flush=True)
    rows=eng.search(folds);models={};full=[];fitted={}
    for n,p in pol.items():
        q=choose(rows,*p);s,c=q['spec'],q['cal']
        if s not in fitted:fitted[s]=eng.fitted(folds,s)
        e,cols,t,v,o=fitted[s];cut=float(t[C.index(c)]);m=rf.portable(e,s[:5],cut);m['features']=[list(keys[j]) for j in cols];m['settings'].update(representation=s[-1],calibration_source=c[0],calibration_limit=c[1],train_group_cap=c[2]);np.testing.assert_allclose(rf.portable_score(m,X[:,cols]),v,rtol=0,atol=1e-12);models[n]=m
        full.append(dict(model=n,**describe(s),source=c[0],limit=c[1],group_cap=c[2],threshold=cut,n_features=len(cols),oob_missing=e.oob_missing_count_,oob_missing_background=e.oob_missing_background_,**rf.complexity(e),**metrics(y,v>cut,g)))
    return dec,margin,pd.DataFrame(sel),pd.DataFrame(features),pd.DataFrame(calrows),pd.DataFrame(rocrows),pd.DataFrame(searchlog),models,pd.DataFrame(full)

def load():
    d,X6,refs,hashes=rf.load();d2,A,keys,anc,y,g,f,_,paths,h=bank.load(ROOT);base.audit.aligned(d,d2);req(d.filename.tolist()==d2.filename.tolist(),'Bank row order mismatch');np.testing.assert_array_equal(A[:,anc],X6[:,:5]);hashes.update({paths[k]:v for k,v in h.items()});old=('shape','flatness 80-1000');six=('shape',base.FEATURES[-1]);np.testing.assert_allclose(A[:,keys.index(old)],X6[:,5],rtol=0,atol=1e-8)
    extra=[j for j in range(len(keys)) if j not in anc and keys[j] not in (old,six)];X=np.column_stack([X6,A[:,extra]]);keys=[*bank.ANCHORS,six]+[keys[j] for j in extra];req(len(keys)==len(set(keys)),'Duplicate feature keys')
    p=ROOT/'results/ml_random_forest_fusion/outer_decisions.csv';hashes[p]=base.digest(p);prior=base.audit.aligned(d,pd.read_csv(p));a=base.audit.binary(prior['RF_pool4']);req((int((a&y).sum()),int((a&~y).sum()))==(3006,30),'RF reference mismatch');refs['Prior_RF_pool4']=a
    return d,X,keys,refs,hashes

def summarize(dec,refs,y,g):
    ref=refs['Prior_RF_pool4'];rows=[];groups=[]
    for n,p in {**refs,**dec}.items():
        rows.append(dict(model=n,**metrics(y,p,g),recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),removed_FP=int((~y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum())))
        groups.extend(dict(model=n,group=k,label='drone' if y[g==k][0] else 'background',rate=float(p[g==k].mean())) for k in np.unique(g))
    m=pd.DataFrame(rows);m['pooled_ok']=m.PFA<=.05+1e-12;m['worst_ok']=m.worst_PFA<=.10+1e-12
    return m,pd.DataFrame(groups)

def plots(m,sel,cal,roc,groups,X,y,models,keys,out,show):
    import matplotlib.pyplot as plt
    def save(fig,name):fig.tight_layout();fig.savefig(out/name,dpi=150)
    q=m.set_index('model');focus=['Prior_RF_pool4','Logistic Original6','rbf_pool4']+[n for n in q.index if n.startswith('RF_')]
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for a,col,cap in zip(ax,('PFA','worst_PFA'),(5,10)):
        for i,n in enumerate(focus,1):r=q.loc[n];a.scatter(100*r[col],100*r.PD,label=f'{i}: {n}');a.annotate(str(i),(100*r[col],100*r.PD),xytext=(4,4+4*(i%3)),textcoords='offset points')
        a.axvline(cap,ls='--',color='k');a.set(xlabel=col+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);save(fig,'01_operating_points.png')
    fig,ax=plt.subplots(2,2,figsize=(12,8));
    for j,(ns,labels) in enumerate([(['Depth_'+str(d) for d in (3,6,10,None)],['3','6','10','unlimited']),(['Trees_'+str(n) for n in (32,64,128,256)],['32','64','128','256'])]):
        z=q.loc[ns];a=ax[0,j];a.plot(labels,z.PD*100,'o-',label='Pooled PD');a.plot(labels,z.worst_PD*100,'o-',label='Worst PD');a.set(ylabel='PD [%]',title=['Depth (64 trees)','Trees (depth 6)'][j]);a.legend();b=ax[1,j];b.plot(labels,z.PFA*100,'o-',label='Pooled PFA');b.plot(labels,z.worst_PFA*100,'o-',label='Worst PFA');b.axhline(5,ls='--',color='k');b.axhline(10,ls=':',color='k');b.set(ylabel='PFA [%]');b.legend()
    save(fig,'02_depth_and_trees.png')
    fig,ax=plt.subplots(1,2,figsize=(13,5));z=q.loc[[n for n in q.index if n.startswith('Features_')]];z.index=[n.removeprefix('Features_') for n in z.index];(z[['PD','worst_PD']]*100).plot.bar(ax=ax[0],rot=25);(z[['PFA','worst_PFA']]*100).plot.bar(ax=ax[1],rot=25);ax[1].axhline(5,ls='--',color='k');ax[1].axhline(10,ls=':',color='k');fig.suptitle('Fixed RF architecture: representation controls');save(fig,'03_feature_controls.png')
    z=cal.groupby(['model','source'])[['TP','FN','FP','TN']].sum();z['PD']=z.TP/(z.TP+z.FN);z['PFA']=z.FP/(z.FP+z.TN);fig,ax=plt.subplots(1,2,figsize=(12,5));
    for a,c in zip(ax,('PD','PFA')):(z[c].unstack()*100).plot.bar(ax=a,rot=25);a.set(ylabel=c+' [%]')
    ax[1].axhline(5,color='k',ls='--');fig.suptitle('Same selected forest and budget: fit versus OOB thresholds');save(fig,'04_calibration.png')
    fig,ax=plt.subplots(1,2,figsize=(12,5));r=roc.groupby(['model','PFA']).PD.mean().reset_index();
    for a,prefix in zip(ax,('Depth_','RF_')):
        for n,z in r[r.model.str.startswith(prefix)].groupby('model'):a.plot(z.PFA*100,z.PD*100,label=n)
        a.axvline(5,ls='--',color='k');a.set(xlabel='PFA [%]',ylabel='Mean fold PD [%]');a.legend(fontsize=8);a.grid(alpha=.2)
    fig.suptitle('Group-held-out ROC: descriptive ranking, not threshold selection');save(fig,'05_roc.png')
    # Full-training partial dependence slice, fixed other inputs at training medians.
    fig,ax=plt.subplots(1,2,figsize=(12,5));x=np.linspace(X[:,4].min(),X[:,4].max(),100);h=np.linspace(np.quantile(X[:,1],.005),np.quantile(X[:,1],.995),100);xx,hh=np.meshgrid(x,h)
    for a,n in zip(ax,('RF_six_robust','RF_any_robust')):
        model=models[n];cols=[keys.index(tuple(k)) for k in model['features']];grid=np.tile(np.median(X[:,cols],axis=0),(xx.size,1));
        if 4 in cols:grid[:,cols.index(4)]=xx.ravel()
        if 1 in cols:grid[:,cols.index(1)]=hh.ravel()
        z=rf.portable_score(model,grid).reshape(xx.shape);a.contourf(xx,hh,z,levels=np.linspace(0,1,11),cmap='viridis');cut=model['threshold'];
        if z.min()<cut<z.max():a.contour(xx,hh,z,levels=[cut],colors='white',linewidths=2)
        a.scatter(X[~y,4],X[~y,1],s=4,alpha=.16,c='tab:blue');a.scatter(X[y,4],X[y,1],s=4,alpha=.12,c='tab:orange');a.set(xlabel='Wave ACF',ylabel='Harmonic mean8',title=n)
    fig.suptitle('Full-training score slices (other features fixed at medians)');save(fig,'06_boundary_slices.png')
    if show:plt.show()
    else:plt.close('all')

def selftest():
    # Regression: a legitimate zero drone probability is NOT a missing vote.
    a,missing=conservative_oob([[1,0],[0,0],[.6,.4],[0,1]])
    np.testing.assert_array_equal(missing,[False,True,False,False])
    np.testing.assert_allclose(a,[0,1,.4,1])
    yy=np.array([False,False,False,True]);gg=np.array(['b','b','b','d'])
    cut=threshold(a,yy,gg,('oob',.34,.34))
    for possible in np.linspace(0,1,101):
        completed=a.copy();completed[1]=possible
        req((completed[~yy]>cut).sum()<=1,'Missing vote threshold bound failed')
    # Force missing OOB votes using one tree, without changing production grid.
    rr=np.random.default_rng(7);xx=rr.normal(size=(100,6));yy=np.tile([False,True],50);gg=np.where(yy,'d','b')
    est=fit(xx,yy,gg,(1,3,2,'sqrt','balanced','six'),tuple(range(6)))
    aa,mm=conservative_oob(est.oob_decision_function_)
    req(mm.any() and (~mm).any() and np.all(aa[mm]==1),'Real missing OOB regression failed')
    print('Missing OOB vote regression (synthetic and actual forest): PASS')
    rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),40);y=np.tile(np.repeat([False,True],20),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),14))+y[:,None];keys=[('synthetic',str(j)) for j in range(X.shape[1])];S=[(32,3,2,'sqrt','balanced','six'),(32,6,2,'sqrt','balanced','expanded10')];C=[('fit',.04,None),('oob',.04,None)];e=Engine(X,y,g,f,S,C);allowed=(2,3,4,5);_,_,t,_,_=e.fitted(allowed,S[0]);X2=X.copy();X2[f==1]+=100;_,_,t2,_,_=Engine(X2,y,g,f,S,C).fitted(allowed,S[0]);np.testing.assert_array_equal(t,t2)
    dec,mar,sel,feat,cal,roc,search,models,full=run(X,y,g,f,keys,S,C,False);req(all(np.array_equal(dec[k],mar[k]>0) for k in dec),'Decision alignment');req(len(sel)==5*len(dec),'Fold count');req(len(cal)==2*len(sel),'Matched threshold count');json.dumps(models,allow_nan=False);print('RF extension checks (fit/OOB thresholds, holdout isolation, nested run, portable scoring): PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--no-show',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning');start=time.perf_counter();d,X,keys,refs,hashes=load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);print(f'{X.shape[1]} aligned raw columns; {len(SPECS)} forest settings x {len(CAL)} threshold choices.',flush=True)
    dec,margin,sel,feat,cal,roc,search,models,full=run(X,y,g,f,keys);m,groups=summarize(dec,refs,y,g);req(all(base.digest(p)==v for p,v in hashes.items()),'Input changed');OUT.mkdir(parents=True,exist_ok=False)
    for n,t in [('metrics',m),('outer_selections',sel),('selected_features',feat),('matched_calibration',cal),('fold_roc',roc),('inner_search',search),('full_training_metrics',full),('group_rates',groups)]:t.to_csv(OUT/(n+'.csv'),index=False)
    d[base.audit.KEYS].assign(**dec).to_csv(OUT/'outer_decisions.csv',index=False);d[base.audit.KEYS].assign(**margin).to_csv(OUT/'outer_margins.csv',index=False);(OUT/'provisional_models.json').write_text(json.dumps(dict(models=models,sklearn_version=base.sklearn.__version__,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in hashes.items()},test_access=False,validation_access=False,oob_missing_policy='maximum score for calibration only; retain all denominators'),indent=2,allow_nan=False),encoding='utf-8')
    fields=['model','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','pooled_ok','worst_ok'];focus=m[~m.model.str.startswith(('Depth_','Trees_','Features_'))];print('\nNESTED TRAINING DEVELOPMENT (exploratory)\n'+focus[fields].round(4).to_string(index=False));print('\nFIXED CONTROLS\n'+m[m.model.str.startswith(('Depth_','Trees_','Features_'))][fields].round(4).to_string(index=False));print('\nMEAN FOLD AUC AND STANDARDIZED PARTIAL AUC (PFA <= 5%)\n'+sel.groupby('model')[['auc','pauc','nodes']].mean().round(4).to_string());z=cal.groupby(['model','source'])[['TP','FN','FP','TN']].sum();z['PD']=z.TP/(z.TP+z.FN);z['PFA']=z.FP/(z.FP+z.TN);print('\nMATCHED CALIBRATION (same forest, same nominal budget)\n'+z[['PD','PFA','FN','FP']].round(4).to_string());print('\nSELECTED SETTINGS\n'+sel[sel.model.str.startswith('RF_')][['model','outer_fold','n_trees','max_depth','min_leaf','max_features','weighting','representation','source','limit','group_cap']].to_string(index=False));print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f} s. No validation/test features or audio read.');plots(m,sel,cal,roc,groups,X,y,models,keys,OUT,not a.no_show)

if __name__=='__main__':main()
