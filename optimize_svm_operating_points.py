"""Focused six-feature SVM optimization. Run from repository root.
Requires train_svm_fusion.py and its existing results. Training only.
"""
import train_svm_fusion as base
import argparse, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_svm_operating_optimization'
PREV=ROOT/'results/ml_svm_fusion'
# Refine near previous winners, retaining both weighting and scaling choices.
SPECS=[('linear',c,0.,w,s) for c,w,s in itertools.product((.03,.1,.3,1.,3.,10.),('balanced','group_balanced'),('standard','robust'))]
SPECS += [('rbf',c,g,w,s) for c,g,w,s in itertools.product((.3,1.,3.,10.,30.),(.01,.03,.06,.15),('balanced','group_balanced'),('standard','robust'))]
# (global background cap, optional maximum individual training group cap)
CAL=[(l,None) for l in (.015,.025,.03,.035,.04,.05)]+[(l,b) for l,b in itertools.product((.025,.035,.04),(.10,.15))]
# (name, kernel, inner pooled cap, selection rule)
POLICIES=[(f'{k}_{tag}',k,b,r) for k in ('linear','rbf') for tag,b,r in [('pool5',.05,'pd'),('pool4',.04,'pd'),('pool3',.03,'pd'),('robust4',.04,'robust'),('tradeoff4',.04,'tradeoff')]]
req=base.req
metrics=base.audit.metrics

def calibrate(s,y,g,c):
    l,b=c;t=base.threshold(s,y,l)
    if b is not None:
        t=max([t]+[base.threshold(s[g==k],y[g==k],b) for k in np.unique(g[~y])])
    return t

def select(rows,k,b,r):
    pool=[q for q in rows if q['spec'][0]==k]; feasible=[q for q in pool if q['PFA']<=b+1e-12]
    if not feasible:
        return min(pool,key=lambda q:(q['PFA'],q['worst_PFA'],-q['PD'])),False,False
    good=[q for q in feasible if q['worst_PFA']<=.10+1e-12]
    if r=='robust':
        q=max(good,key=lambda q:(q['PD'],q['macro_PD'],-q['PFA'])) if good else min(feasible,key=lambda q:(q['worst_PFA'],-q['PD'],-q['macro_PD']))
    elif r=='tradeoff':
        # Soft penalty: 1 pp of PD per 4 pp of excess worst-group PFA.
        q=max(feasible,key=lambda q:(q['PD']-.25*max(0.,q['worst_PFA']-.10),q['macro_PD'],-q['PFA']))
    else:q=max(feasible,key=lambda q:(q['PD'],q['macro_PD'],-q['PFA'],-q['worst_PFA'],-q['n_support']))
    return q,True,q['worst_PFA']<=.10+1e-12

def describe(q):
    return dict(**base.describe(q['spec'],q['cal'][0]),train_group_cap=q['cal'][1])

class Engine:
    def __init__(self,X,y,g,f,specs=SPECS):
        self.X=X;self.y=y;self.g=g;self.f=f;self.specs=specs;self.cache={};self.gids=np.unique(g)
        self.group_ix={k:np.flatnonzero(g==k) for k in self.gids}
    def get(self,allowed,held,spec):
        key=(tuple(allowed),held,spec)
        if key not in self.cache:
            tr=np.isin(self.f,allowed);te=self.f==held;req(not (tr&te).any(),'Fold overlap')
            X,y,g=self.X,self.y,self.g
            m=base.fit(X[tr],y[tr],g[tr],spec)
            s=base.score(m,X[tr]);h=base.score(m,X[te]);t=np.array([calibrate(s,y[tr],g[tr],c) for c in CAL]);
            self.cache[key]=(h,t,len(m[0].support_))
        return self.cache[key]
    def search(self,allowed):
        f,y,g=self.f,self.y,self.g;ix=np.isin(f,allowed);rows=[]
        dr=[self.group_ix[k] for k in self.gids if y[self.group_ix[k][0]] and ix[self.group_ix[k][0]]]
        bg=[self.group_ix[k] for k in self.gids if not y[self.group_ix[k][0]] and ix[self.group_ix[k][0]]]
        for spec in self.specs:
            p=np.zeros((len(CAL),len(y)),bool);counts=[]
            for held in allowed:
                h,t,n=self.get(tuple(v for v in allowed if v!=held),held,spec);p[:,f==held]=h[None,:]>t[:,None];counts.append(n)
            pd_=p[:,ix&y].mean(1);fa=p[:,ix&~y].mean(1);drates=np.array([p[:,j].mean(1) for j in dr]);brates=np.array([p[:,j].mean(1) for j in bg])
            for j,c in enumerate(CAL):rows.append(dict(spec=spec,cal=c,PD=float(pd_[j]),PFA=float(fa[j]),macro_PD=float(drates[:,j].mean()),worst_PD=float(drates[:,j].min()),worst_PFA=float(brates[:,j].max()),n_support=float(np.mean(counts))))
        return rows

def run(X,y,g,f,specs=SPECS,verbose=True):
    eng=Engine(X,y,g,f,specs);folds=tuple(sorted(set(f)));dec={n:np.zeros(len(y),bool) for n,*_ in POLICIES};margin={n:np.zeros(len(y)) for n in dec};sel=[];searchlog=[]
    for held in folds:
        allowed=tuple(v for v in folds if v!=held);te=f==held;tr=~te;rows=eng.search(allowed)
        for q in rows:searchlog.append(dict(outer_fold=int(held),**describe(q),**{k:v for k,v in q.items() if k not in ('spec','cal')}))
        fits={}
        for n,k,b,r in POLICIES:
            q,pok,gok=select(rows,k,b,r);spec,c=q['spec'],q['cal']
            if spec not in fits:
                m=base.fit(X[tr],y[tr],g[tr],spec);fits[spec]=(base.score(m,X[tr]),base.score(m,X[te]),len(m[0].support_))
            s,h,ns=fits[spec];t=calibrate(s,y[tr],g[tr],c);dec[n][te]=h>t;margin[n][te]=h-t
            sel.append(dict(model=n,outer_fold=int(held),**describe(q),inner_PD=q['PD'],inner_PFA=q['PFA'],inner_worst_PFA=q['worst_PFA'],inner_pooled_feasible=pok,inner_worst_feasible=gok,n_support=ns,threshold=t,**metrics(y[te],dec[n][te],g[te])))
        if verbose:print(f'Nested outer fold {held}/{len(folds)} complete',flush=True)
    rows=eng.search(folds);models={};full=[]
    fits={}
    for n,k,b,r in POLICIES:
        q,pok,gok=select(rows,k,b,r);spec,c=q['spec'],q['cal']
        if spec not in fits:
            m=base.fit(X,y,g,spec);p=base.portable(m,spec,0.);s=base.portable_score(p,X);np.testing.assert_allclose(s,base.score(m,X),atol=1e-8,rtol=1e-8);fits[spec]=(p,s)
        p,s=fits[spec];t=calibrate(s,y,g,c);p=dict(p,threshold=t,calibration_limit=c[0],train_group_cap=c[1],selection_policy=n,selection_cv_PD=q['PD'],selection_cv_PFA=q['PFA'],selection_cv_worst_PFA=q['worst_PFA'],selection_pooled_feasible=pok,selection_worst_feasible=gok);models[n]=p
        full.append(dict(model=n,**describe(q),n_support=p['n_support'],**metrics(y,s>t,g)))
    return dec,margin,pd.DataFrame(sel),pd.DataFrame(searchlog),pd.DataFrame([dict(**describe(q),**{k:v for k,v in q.items() if k not in ('spec','cal')}) for q in rows]),models,pd.DataFrame(full)

def selftest():
    base.selftest();rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),24);y=np.tile(np.repeat([False,True],12),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),6))+1.8*y[:,None]
    v=np.arange(len(y),dtype=float);t=calibrate(v,y,g,(.05,.10));req((v[~y]>t).mean()<=.05 and all((v[g==k]>t).mean()<=.10 for k in np.unique(g[~y])),'Calibration cap')
    s=list(base.BASE.values());eng=Engine(X,y,g,f,s);h,t,n=eng.get((2,3,4,5),1,s[0]);X2=X.copy();X2[f==1]+=100;_,t2,n2=Engine(X2,y,g,f,s).get((2,3,4,5),1,s[0]);np.testing.assert_array_equal(t,t2);req(n==n2,'Held-out leakage')
    dec,_,sel,_,_,models,_=run(X,y,g,f,s,False);req(len(dec)==len(POLICIES) and len(sel)==5*len(POLICIES),'Nested shape');req(all(np.isfinite(base.portable_score(p,X)).all() for p in json.loads(json.dumps(models,allow_nan=False)).values()),'Portable inference')
    print('Operating optimization checks (group caps, holdout isolation, nested search, serialization): PASS')

def plots(met,cv,groups,out,show):
    import matplotlib.pyplot as plt
    def save(fig,n):fig.tight_layout();fig.savefig(out/n,dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(14,6))
    for a,key,target in [(ax[0],'PFA',5),(ax[1],'worst_PFA',10)]:
        for r in met.itertuples():
            a.scatter(100*getattr(r,key),100*r.PD);a.annotate(r.model,(100*getattr(r,key),100*r.PD),xytext=(4,4),textcoords='offset points',fontsize=8)
        a.axvline(target,ls='--',color='k');a.set(xlabel=key+' [%]',ylabel='PD [%]',title='Nested development');a.grid(alpha=.2);a.margins(x=.18)
    save(fig,'01_operating_points.png')
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for a,k in zip(ax,('linear','rbf')):
        q=cv[cv.kernel==k];p=a.scatter(100*q.PFA,100*q.PD,c=100*q.worst_PFA,s=15,alpha=.5,cmap='viridis');a.axvline(5,ls='--',color='k');a.set(xlabel='PFA [%]',ylabel='PD [%]',title=k+' (selection-biased CV)');fig.colorbar(p,ax=a,label='Worst PFA [%]')
    save(fig,'02_search.png')
    names=['Logistic Original6','Linear_baseline','RBF_nested','linear_pool4','rbf_pool4','rbf_robust4','rbf_tradeoff4']
    fig,ax=plt.subplots(2,1,figsize=(14,8))
    for a,lab in zip(ax,('drone','background')):
        q=groups[(groups.label==lab)&groups.model.isin(names)].pivot(index='group',columns='model',values='rate')[names];q.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in q.index];(q*100).plot.bar(ax=a,rot=0);a.set(ylabel='Rate [%]',title=lab);a.legend(fontsize=8,ncol=3)
        if lab=='background':a.axhline(5,ls='--',color='k');a.axhline(10,ls=':',color='k')
    save(fig,'03_group_rates.png')
    fig,ax=plt.subplots(1,2,figsize=(13,6));q=met.set_index('model').loc[[n for n,*_ in POLICIES]];q[['recovered_FN','lost_TP']].plot.barh(ax=ax[0]);q[['removed_FP','new_FP']].plot.barh(ax=ax[1]);fig.suptitle('Paired changes vs prior RBF_nested');save(fig,'04_paired_changes.png')
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();selftest()
    if args.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename it before intentional rerun');start=time.perf_counter();d,X,refs,hashes=base.load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int)
    p=PREV/'outer_decisions.csv';hashes[p]=base.digest(p);o=base.audit.aligned(d,pd.read_csv(p));expected={'Linear_baseline':(3116,35),'Linear_nested':(3106,35),'RBF_baseline':(3136,59),'RBF_nested':(3126,36)}
    for n,counts in expected.items():
        a=base.audit.binary(o[n]);req((int((a&y).sum()),int((a&~y).sum()))==counts,'Previous decision count mismatch: '+n);refs[n]=a
    print(f'Prior SVM decisions verified. {len(SPECS)} fits x {len(CAL)} calibrations per search.',flush=True)
    dec,margin,sel,inner,cv,models,full=run(X,y,g,f);allp={**refs,**dec};ref=refs['RBF_nested'];rows=[];groups=[]
    for n,p in allp.items():
        rows.append(dict(model=n,**metrics(y,p,g),recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum()),removed_FP=int((~y&ref&~p).sum())))
        for k in sorted(set(g)):
            ix=g==k;groups.append(dict(model=n,group=k,label=d.label[ix].iloc[0],clips=int(ix.sum()),rate=float(p[ix].mean())))
    met=pd.DataFrame(rows);met['pooled_feasible']=met.PFA<=.05+1e-12;met['worst_feasible']=met.worst_PFA<=.10+1e-12;groups=pd.DataFrame(groups)
    req(all(base.digest(p)==v for p,v in hashes.items()),'Input changed');OUT.mkdir(parents=True,exist_ok=False)
    for n,t in [('metrics',met),('outer_selections',sel),('inner_search',inner),('training_cv_search',cv),('full_training_metrics',full),('group_rates',groups)]:t.to_csv(OUT/(n+'.csv'),index=False)
    d[base.audit.KEYS].assign(**allp).to_csv(OUT/'outer_decisions.csv',index=False);d[base.audit.KEYS].assign(**margin).to_csv(OUT/'outer_margins.csv',index=False)
    (OUT/'provisional_models.json').write_text(json.dumps(dict(models=models,sklearn_version=base.sklearn.__version__,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in hashes.items()},validation_access=False,test_access=False),indent=2,allow_nan=False),encoding='utf-8')
    print('\nNESTED TRAINING DEVELOPMENT (exploratory)\n'+met.round(4).to_string(index=False));print('\nINNER SELECTION FEASIBILITY (fold counts out of five)\n'+sel.groupby('model')[['inner_pooled_feasible','inner_worst_feasible']].sum().to_string());print('\nOUTER SELECTED SETTINGS\n'+sel[['model','outer_fold','C','gamma','weighting','scaler','limit','train_group_cap','inner_PD','inner_PFA','inner_worst_PFA','PD','PFA','worst_PFA']].round(4).to_string(index=False));print('\nPROVISIONAL FULL-TRAINING FITS (not independent)\n'+full.round(4).to_string(index=False));print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f} s. No validation/test audio or features read. Input hashes unchanged.');plots(met,cv,groups,OUT,not args.no_show)

if __name__=='__main__':main()
