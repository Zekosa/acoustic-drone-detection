"""Training-only random forest benchmark on the exact Original6 representation.
Run from repo root: python train_random_forest_fusion.py [--no-show]
Requires train_svm_fusion.py and its existing training inputs, plus scikit-learn.
No validation/test audio or features read. No existing results overwritten.
"""
import train_svm_fusion as base
import argparse, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import sklearn

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_random_forest_fusion'
req=base.req
metrics=base.audit.metrics
SEED=42
# trees, max_depth, min_samples_leaf, max_features, weighting
SPECS=[(64,d,l,m,w) for d,l,m,w in itertools.product((3,6,None),(2,12),('sqrt',1.0),('balanced','group_balanced'))]
BASE={'Tree_baseline':(1,6,2,1.0,'balanced'),'RF_baseline':(64,None,2,'sqrt','balanced')}
CAL=((.02,None),(.03,None),(.04,None),(.05,None),(.03,.10),(.04,.10))
POLICIES={'RF_pool4':('pooled',False),'RF_robust4':('robust',False),'RF_shallow4':('robust',True)}

def describe(s,c):
    n,d,l,m,w=s
    return dict(n_trees=n,max_depth=d,min_leaf=l,max_features=m,weighting=w,calibration_limit=c[0],train_group_cap=c[1])

def fit(X,y,g,s):
    n,d,l,m,w=s
    kw=dict(max_depth=d,min_samples_leaf=l,max_features=m,random_state=SEED,criterion='gini')
    est=DecisionTreeClassifier(**kw) if n==1 else RandomForestClassifier(n_estimators=n,bootstrap=True,n_jobs=1,**kw)
    est.fit(X,y.astype(int),sample_weight=base.weights(y,g,w))
    req(np.array_equal(est.classes_,[0,1]),'Class order')
    return est

def score(est,X):return est.predict_proba(X)[:,1]
def trees(est):return est.estimators_ if hasattr(est,'estimators_') else [est]
def complexity(est):
    ts=trees(est)
    return dict(nodes=sum(t.tree_.node_count for t in ts),mean_depth=float(np.mean([t.tree_.max_depth for t in ts])),max_path_bound=sum(t.tree_.max_depth for t in ts))

def calibrate(s,y,g,c):
    l,b=c;t=base.threshold(s,y,l)
    if b is not None:t=max([t]+[base.threshold(s[g==k],y[g==k],b) for k in np.unique(g[~y])])
    req((s[~y]>t).sum()<=np.floor(l*(~y).sum()+1e-10),'Pooled threshold cap')
    if b is not None:
        req(all((s[g==k]>t).sum()<=np.floor(b*(g==k).sum()+1e-10) for k in np.unique(g[~y])),'Group threshold cap')
    return float(t)

def portable(est,s,t):
    forest=[]
    for e in trees(est):
        a=e.tree_;v=a.value[:,0,:];prob=v[:,1]/v.sum(1)
        forest.append(dict(left=a.children_left.tolist(),right=a.children_right.tolist(),feature=a.feature.tolist(),threshold=a.threshold.tolist(),p=prob.tolist()))
    return dict(features=base.FEATURES,settings=describe(s,(None,None)),threshold=t,input_dtype='float32',trees=forest)

def portable_score(model,X):
    X=np.asarray(X,dtype=np.float32);out=np.zeros(len(X));i=np.arange(len(X))
    for t in model['trees']:
        left,right,feature,cut,p=(np.asarray(t[k]) for k in ('left','right','feature','threshold','p'))
        node=np.zeros(len(X),int)
        while True:
            active=left[node]>=0
            if not active.any():break
            ix=i[active];j=node[active]
            # float64 cut comparison, with input converted to sklearn's float32
            node[active]=np.where(X[ix,feature[j]].astype(float)<=cut[j],left[j],right[j])
        out+=p[node]
    return out/len(model['trees'])

def choose(rows,policy):
    mode,shallow=policy
    pool=[r for r in rows if not shallow or r['spec'][1]==3]
    def key(r):
        ok=r['PFA']<=.04+1e-12;w=r['worst_PFA']<=.10+1e-12
        return (ok,0 if ok else -r['PFA'],w if mode=='robust' else True,
                -r['worst_PFA'] if mode=='robust' and not w else 0,
                r['PD'],r['macro_PD'],-r['PFA'],-r['nodes'])
    return max(pool,key=key)

class Engine:
    def __init__(self,X,y,g,f,specs):self.X=X;self.y=y;self.g=g;self.f=f;self.specs=specs;self.cache={}
    def get(self,allowed,s):
        # Same fit set can be reused for several inner held-out folds.
        # Predict only excluded training-fold clips; no excluded data used in fit/calibration.
        key=(allowed,s)
        if key not in self.cache:
            tr=np.isin(self.f,allowed);m=fit(self.X[tr],self.y[tr],self.g[tr],s);v=score(m,self.X[tr]);ts=np.array([calibrate(v,self.y[tr],self.g[tr],c) for c in CAL]);h=np.full(len(self.y),np.nan);h[~tr]=score(m,self.X[~tr]);self.cache[key]=(h,ts,complexity(m)['nodes'])
        return self.cache[key]
    def search(self,allowed):
        f,y,g=self.f,self.y,self.g;ix=np.isin(f,allowed);rows=[]
        for s in self.specs:
            p=np.zeros((len(CAL),len(y)),bool);nodes=[]
            for held in allowed:
                h,t,n=self.get(tuple(k for k in allowed if k!=held),s);p[:,f==held]=h[f==held][None,:]>t[:,None];nodes.append(n)
            for j,c in enumerate(CAL):rows.append(dict(spec=s,cal=c,nodes=float(np.mean(nodes)),**metrics(y[ix],p[j,ix],g[ix])))
        return rows

def row(q):return dict(**describe(q['spec'],q['cal']),**{k:v for k,v in q.items() if k not in ('spec','cal')})

def run(X,y,g,f,specs=SPECS,verbose=True):
    req(X.shape==(len(y),6) and np.isfinite(X).all(),'Six finite features required')
    req(all(len(set(f[g==k]))==1 and len(set(y[g==k]))==1 for k in set(g)),'Group overlap')
    eng=Engine(X,y,g,f,specs);folds=tuple(sorted(set(f)));dec={n:np.zeros(len(y),bool) for n in (*BASE,*POLICIES)};marg={n:np.zeros(len(y)) for n in dec};sel=[];cv=[];importance=[]
    for held in folds:
        allowed=tuple(k for k in folds if k!=held);tr=f!=held;te=~tr;rows=eng.search(allowed);cv.extend(dict(outer_fold=int(held),**row(q)) for q in rows)
        choices={n:(s,(.04,None),None) for n,s in BASE.items()}
        for n,policy in POLICIES.items():
            q=choose(rows,policy);choices[n]=(q['spec'],q['cal'],q)
        for n,(s,c,q) in choices.items():
            est=fit(X[tr],y[tr],g[tr],s);t=calibrate(score(est,X[tr]),y[tr],g[tr],c);v=score(est,X[te]);marg[n][te]=v-t;dec[n][te]=v>t
            met=metrics(y[te],dec[n][te],g[te]);sel.append(dict(model=n,outer_fold=int(held),**describe(s,c),threshold=t,inner_PD=None if q is None else q['PD'],inner_PFA=None if q is None else q['PFA'],inner_worst_PFA=None if q is None else q['worst_PFA'],**complexity(est),**met))
            if n in POLICIES:
                # Diagnostic permutation, held-out fold only; do not use to select model.
                rng=np.random.default_rng(SEED+int(held));H=X[te];N=len(H)
                for j,name in enumerate(base.SHORT):
                    for rep in range(3):
                        xp=H.copy();xp[:,j]=H[rng.permutation(N),j];p=score(est,xp)>t
                        importance.append(dict(model=n,outer_fold=int(held),feature=name,repeat=rep,impurity_importance=float(est.feature_importances_[j]),delta_TP=int((p&y[te]).sum())-met['TP'],delta_FP=int((p&~y[te]).sum())-met['FP']))
        if verbose:print(f'Nested outer fold {held}/{len(folds)} complete',flush=True)
    rows=eng.search(folds);models={};full=[]
    for n,policy in POLICIES.items():
        q=choose(rows,policy);s,c=q['spec'],q['cal'];est=fit(X,y,g,s);p=portable(est,s,0.);v=portable_score(p,X);np.testing.assert_allclose(v,score(est,X),rtol=0,atol=1e-12);t=calibrate(v,y,g,c);p.update(threshold=t,settings=describe(s,c),selection_policy=n,selection_cv_PD=q['PD'],selection_cv_PFA=q['PFA'],selection_cv_worst_PFA=q['worst_PFA']);models[n]=p;full.append(dict(model=n,**describe(s,c),**complexity(est),**metrics(y,v>t,g)))
    return dec,marg,pd.DataFrame(sel),pd.DataFrame(cv),pd.DataFrame([row(q) for q in rows]),models,pd.DataFrame(full),pd.DataFrame(importance)

def selftest():
    rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),24);y=np.tile(np.repeat([False,True],12),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),6))+2*y[:,None];tr=f!=1;s=(8,3,2,'sqrt','balanced')
    m=fit(X[tr],y[tr],g[tr],s);p=portable(m,s,0.);np.testing.assert_allclose(portable_score(json.loads(json.dumps(p)),X),score(m,X),atol=1e-12,rtol=0)
    req(calibrate(np.array([.8,.8,.2,.9]),np.array([False,False,True,True]),np.array(['a','a','b','b']),(.5,None))==.8,'Strict ties')
    e=Engine(X,y,g,f,[s]);h,t,n=e.get((2,3,4,5),s);X2=X.copy();X2[~tr]+=100;_,t2,n2=Engine(X2,y,g,f,[s]).get((2,3,4,5),s);np.testing.assert_array_equal(t,t2);req(n==n2,'Holdout isolation')
    dec,marg,sel,_,_,models,_,_=run(X,y,g,f,[s,(8,6,2,1.0,'group_balanced')],False);req(len(sel)==25 and all(np.array_equal(dec[k],marg[k]>0) for k in dec),'Nested decisions');json.dumps(models,allow_nan=False)
    print('RF checks (portable inference, threshold ties, holdout isolation, nested smoke): PASS')

def load():
    d,X,refs,hashes=base.load();y=d.label.eq('drone').to_numpy()
    sources=[('ml_svm_operating_optimization',{'linear_pool3':(3099,19),'rbf_pool4':(3118,28)}),('ml_svm_feature_optimization',{'linear_6':(3103,19),'rbf_5':(3108,25)})]
    for folder,names in sources:
        p=ROOT/'results'/folder/'outer_decisions.csv';hashes[p]=base.digest(p);o=base.audit.aligned(d,pd.read_csv(p))
        for name,expected in names.items():
            a=base.audit.binary(o[name]);got=(int((a&y).sum()),int((a&~y).sum()));req(got==expected,f'{name} parity: {got} != {expected}');refs[name]=a
    return d,X,refs,hashes

def plots(met,search,groups,sel,imp,out,show):
    import matplotlib.pyplot as plt
    def save(fig,name):fig.tight_layout();fig.savefig(out/name,dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(13,6));names=met.model.tolist()
    for a,col,cap in zip(ax,['PFA','worst_PFA'],[5,10]):
        for i,r in enumerate(met.itertuples(),1):
            x=100*getattr(r,col);a.scatter(x,100*r.PD,label=f'{i}: {r.model}');a.annotate(str(i),(x,100*r.PD),xytext=(4,4+4*(i%3)),textcoords='offset points')
        a.axvline(cap,ls='--',color='k');a.set(xlabel=col+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8,loc='lower right');fig.suptitle('Nested training development (exploratory)');save(fig,'01_operating_points.png')
    fig,ax=plt.subplots(1,2,figsize=(12,5));q=search.copy();q['depth_label']=q.max_depth.fillna(-1).map(lambda d:'unlimited' if d<0 else str(int(d)))
    for k,z in q.groupby('depth_label'):ax[0].scatter(z.PFA*100,z.PD*100,label=k,alpha=.55,s=18)
    ax[0].axvline(5,ls='--',color='k');ax[0].set(xlabel='PFA [%]',ylabel='PD [%]',title='Training CV search (selection-biased)');ax[0].legend(title='Max depth');sel.groupby('model').nodes.mean().plot.bar(ax=ax[1],rot=25);ax[1].set(ylabel='Mean total nodes',title='Forest size across folds');save(fig,'02_search_complexity.png')
    fig,ax=plt.subplots(2,1,figsize=(13,7));names=['DSP Recovery4','Logistic Original6','rbf_pool4','RF_pool4','RF_robust4','RF_shallow4']
    for a,lab in zip(ax,['drone','background']):
        q=groups[(groups.label==lab)&groups.model.isin(names)].pivot(index='group',columns='model',values='rate')[names];q.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in q.index];(q*100).plot.bar(ax=a,rot=0);a.set(ylabel='Rate [%]',title=lab);a.legend(fontsize=8)
        if lab=='background':a.axhline(5,ls='--',color='k');a.axhline(10,ls=':',color='k')
    save(fig,'03_group_rates.png')
    fig,ax=plt.subplots(1,2,figsize=(11,5));q=met.set_index('model').loc[list(BASE)+list(POLICIES)];q[['recovered_FN','lost_TP']].plot.barh(ax=ax[0]);q[['removed_FP','new_FP']].plot.barh(ax=ax[1]);fig.suptitle('Paired changes vs earlier SVM RBF Pool4');save(fig,'04_paired.png')
    fig,ax=plt.subplots(1,2,figsize=(13,5));q=imp.groupby(['model','feature','repeat'])[['delta_TP','delta_FP']].sum().groupby(['model','feature']).mean().reset_index()
    for a,col,title in zip(ax,['delta_TP','delta_FP'],['Change in detected drones','Change in false alarms']):q.pivot(index='feature',columns='model',values=col).plot.barh(ax=a);a.axvline(0,color='k');a.set(xlabel='Clips (mean over permutations)',title=title)
    fig.suptitle('Held-out permutation diagnostic — frozen thresholds');save(fig,'05_permutation.png')
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();selftest()
    if args.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename it before intentional rerun');start=time.perf_counter();d,X,refs,hashes=load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int)
    print(f'Six-feature parity and training group audit: PASS. {len(SPECS)} forest settings x {len(CAL)} thresholds.',flush=True)
    dec,marg,sel,cv,search,models,full,imp=run(X,y,g,f);allp={**refs,**dec};ref=refs['rbf_pool4'];rows=[];groups=[]
    for n,p in allp.items():
        rows.append(dict(model=n,**metrics(y,p,g),recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum()),removed_FP=int((~y&ref&~p).sum())))
        for k in sorted(set(g)):ix=g==k;groups.append(dict(model=n,group=k,label=d.label[ix].iloc[0],clips=int(ix.sum()),rate=float(p[ix].mean())))
    met=pd.DataFrame(rows);met['pooled_ok']=met.PFA<=.05+1e-12;met['worst_ok']=met.worst_PFA<=.10+1e-12;groups=pd.DataFrame(groups);req(all(base.digest(p)==v for p,v in hashes.items()),'Input changed');OUT.mkdir(parents=True,exist_ok=False)
    for name,t in [('metrics',met),('outer_selections',sel),('inner_search',cv),('training_cv_search',search),('full_training_metrics',full),('group_rates',groups),('permutation_diagnostic',imp)]:t.to_csv(OUT/(name+'.csv'),index=False)
    d[base.audit.KEYS].assign(**allp).to_csv(OUT/'outer_decisions.csv',index=False);d[base.audit.KEYS].assign(**marg).to_csv(OUT/'outer_margins.csv',index=False)
    (OUT/'provisional_models.json').write_text(json.dumps(dict(models=models,sklearn_version=sklearn.__version__,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in hashes.items()},test_access=False,validation_access=False),indent=2,allow_nan=False),encoding='utf-8')
    print('\nNESTED TRAINING DEVELOPMENT (exploratory)\n'+met[['model','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','pooled_ok','worst_ok']].round(4).to_string(index=False));print('\nPAIRED VS RBF POOL4\n'+met[['model','recovered_FN','lost_TP','new_FP','removed_FP']].to_string(index=False));print('\nPROVISIONAL FULL FITS (not independent)\n'+full[['model','n_trees','max_depth','min_leaf','nodes','PD','PFA','worst_PD','worst_PFA']].round(4).to_string(index=False));print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f} s. No validation/test audio or features read. Input hashes unchanged.');plots(met,search,groups,sel,imp,OUT,not args.no_show)

if __name__=='__main__':main()
