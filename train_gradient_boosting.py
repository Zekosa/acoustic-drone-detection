"""Gradient boosting extension: group-held-out training only, exact Original6.
No test or validation features/audio. Run at repo root after RF optimization.
Calibration ensemble: each component fits on separate folds from its calibration
fold. Lower median of raw logit margins gives a strict majority decision.
Fit calibration control uses identical fitted components. All policy selection nested.
"""
import train_svm_fusion as base
import train_random_forest_fusion as rf
import argparse, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.special import expit
import joblib

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_gradient_boosting'
req=base.req
metrics=rf.metrics
# depth, number of rounds, learning rate, weights
SPECS=list(itertools.product((1,2,3),(50,150),(.05,.15),('balanced',)))+[(2,150,.05,'group_balanced'),(3,150,.05,'group_balanced')]
CAL=[(source,lim,cap) for source in ('fit','group') for lim,cap in ((.02,None),(.03,None),(.04,None),(.05,None),(.04,.10))]
ANCHOR=(2,150,.05,'balanced')
STAGES=(10,25,50,100,150)
POLICIES={'GB_fit_pool':('fit',False),'GB_group_pool':('group',False),'GB_group_robust':('group',True)}

def fit(X,y,g,s):
    d,n,lr,w=s
    e=GradientBoostingClassifier(loss='log_loss',n_estimators=n,learning_rate=lr,max_depth=d,min_samples_leaf=8,random_state=42)
    e.fit(X,y.astype(int),sample_weight=base.weights(y,g,w))
    req(np.array_equal(e.classes_,[0,1]),'Class order')
    return e

def raw(e,X):return e.decision_function(X).reshape(-1)
def nodes(e):return sum(t.tree_.node_count for t in e.estimators_.ravel())
def lower_median(a):return np.sort(a,axis=0)[(len(a)-1)//2]
def describe(s,c):return dict(depth=s[0],rounds=s[1],learning_rate=s[2],weighting=s[3],source=c[0],limit=c[1],group_cap=c[2])
def loss(y,s,w):return float(np.average(np.logaddexp(0,s)-y*s,weights=w))

def audit_groups(y,g,f):
    req(set(np.unique(f))==set(range(1,6)),'Expected five existing outer folds')
    req(all(len(set(f[g==k]))==1 and len(set(y[g==k]))==1 for k in set(g)),'Group overlap or inconsistent label')
    req(all(len(set(y[f==k]))==2 for k in set(f)),'Each fold needs both classes')

class Engine:
    def __init__(self,X,y,g,f,S,C):self.X=X;self.y=y;self.g=g;self.f=f;self.S=S;self.C=C;self.cache={}
    def component(self,fit_folds,s):
        key=(tuple(fit_folds),s)
        if key not in self.cache:
            tr=np.isin(self.f,fit_folds);e=fit(self.X[tr],self.y[tr],self.g[tr],s)
            # Prediction on excluded folds is used only by the caller for calibration/evaluation.
            v=raw(e,self.X);req(np.isfinite(v).all(),'Invalid scores');self.cache[key]=(v,nodes(e))
        return self.cache[key]
    def evaluate(self,allowed,held,s):
        req(held not in allowed and len(allowed)>=2,'Bad split');te=self.f==held;out=[];nt=[];matched=[]
        for k in allowed:
            fit_folds=tuple(j for j in allowed if j!=k);tr=np.isin(self.f,fit_folds);ca=self.f==k
            req(not (tr&ca).any() and not (tr&te).any() and not (ca&te).any(),'Leakage')
            v,n=self.component(fit_folds,s);nt.append(n);cuts=[]
            for source,lim,cap in self.C:
                ix=tr if source=='fit' else ca;cuts.append(rf.calibrate(v[ix],self.y[ix],self.g[ix],(lim,cap)))
            out.append(v[te][None,:]-np.array(cuts)[:,None]);matched.append(cuts)
        return lower_median(np.stack(out)),sum(nt),np.asarray(matched)
    def search(self,allowed):
        ix=np.isin(self.f,allowed);rows=[]
        for s in self.S:
            pred=np.zeros((len(self.C),len(self.y)),bool);counts=[]
            for k in allowed:
                a=tuple(j for j in allowed if j!=k);mar,n,_=self.evaluate(a,k,s);pred[:,self.f==k]=mar>0;counts.append(n)
            for j,c in enumerate(self.C):rows.append(dict(spec=s,cal=c,nodes=float(np.mean(counts)),**metrics(self.y[ix],pred[j,ix],self.g[ix])))
        return rows

def choose(rows,source,robust):
    pool=[r for r in rows if r['cal'][0]==source]
    def key(r):
        a=r['PFA']<=.04+1e-12;b=r['worst_PFA']<=.10+1e-12
        return (a,0 if a else -r['PFA'],b if robust else True,(-r['worst_PFA'] if robust and not b else 0),r['PD'],r['macro_PD'],-r['PFA'],-r['nodes'])
    return max(pool,key=key)

def run(X,y,g,f,S=SPECS,C=CAL,verbose=True):
    audit_groups(y,g,f);req(np.isfinite(X).all(),'Invalid features');eng=Engine(X,y,g,f,S,C);folds=tuple(sorted(set(f)));fixed={'GB_fixed_fit':(S[0],('fit',.04,None)),'GB_fixed_group':(S[0],('group',.04,None))};names=[*POLICIES,*fixed];dec={n:np.zeros(len(y),bool) for n in names};margin={n:np.zeros(len(y)) for n in names};sel=[];search=[];curves=[];matched=[]
    for held in folds:
        allowed=tuple(j for j in folds if j!=held);te=f==held;tr=~te;rows=eng.search(allowed)
        search.extend(dict(outer_fold=int(held),**describe(q['spec'],q['cal']),**{k:v for k,v in q.items() if k not in ('spec','cal')}) for q in rows)
        choices={n:(q['spec'],q['cal']) for n,p in POLICIES.items() for q in [choose(rows,*p)]};choices.update(fixed)
        for n,(s,c) in choices.items():
            v,nn,ts=eng.evaluate(allowed,held,s);j=C.index(c);h=v[j];dec[n][te]=h>0;margin[n][te]=h
            sel.append(dict(model=n,outer_fold=int(held),**describe(s,c),component_count=len(allowed),nodes=nn,thresholds=json.dumps(ts[:,j].tolist()),auc=roc_auc_score(y[te],h),pauc=roc_auc_score(y[te],h,max_fpr=.05),**metrics(y[te],h>0,g[te])))
            if n in POLICIES:
                for src in ('fit','group'):
                    j2=C.index((src,c[1],c[2]));matched.append(dict(model=n,source=src,outer_fold=int(held),**metrics(y[te],v[j2]>0,g[te])))
        # Single full outer-fit model: stage diagnostic only, never used in selection.
        e=fit(X[tr],y[tr],g[tr],ANCHOR);wtr=base.weights(y[tr],g[tr],'balanced');wte=base.weights(y[te],g[te],'balanced')
        for i,(a,b) in enumerate(zip(e.staged_decision_function(X[tr]),e.staged_decision_function(X[te])),1):
            if i in STAGES:
                a=a.ravel();b=b.ravel();t=rf.calibrate(a,y[tr],g[tr],(.04,None));curves.append(dict(outer_fold=int(held),rounds=i,fit_loss=loss(y[tr],a,wtr),held_loss=loss(y[te],b,wte),auc=roc_auc_score(y[te],b),pauc=roc_auc_score(y[te],b,max_fpr=.05),**metrics(y[te],b>t,g[te])))
        if verbose:print(f'Nested outer fold {held}/5 complete',flush=True)
    # Provisional deployment ensemble, built from all development folds without test/validation access.
    rows=eng.search(folds);models={};full=[]
    for name,p in POLICIES.items():
        q=choose(rows,*p);s,c=q['spec'],q['cal'];components=[]
        for k in folds:
            tr=f!=k;ca=f==k;e=fit(X[tr],y[tr],g[tr],s);ix=tr if c[0]=='fit' else ca;t=rf.calibrate(raw(e,X[ix]),y[ix],g[ix],c[1:]);components.append((e,t))
        models[name]=dict(features=base.FEATURES,settings=describe(s,c),components=components)
        full.append(dict(model=name,**describe(s,c),components=len(components),nodes=sum(nodes(e) for e,_ in components),selection_CV_PD=q['PD'],selection_CV_PFA=q['PFA'],selection_CV_worst_PFA=q['worst_PFA']))
    return dec,margin,pd.DataFrame(sel),pd.DataFrame(search),pd.DataFrame(curves),pd.DataFrame(matched),models,pd.DataFrame(full)

def predict(model,X):return lower_median(np.stack([raw(e,X)-t for e,t in model['components']]))

def load():
    d,X,refs,hashes=rf.load();y=d.label.eq('drone').to_numpy()
    for folder,expected in [('ml_random_forest_fusion',{'RF_pool4':(3006,30)}),('ml_random_forest_optimization',{'RF_oob_pool':(3076,29)})]:
        p=ROOT/'results'/folder/'outer_decisions.csv';hashes[p]=base.digest(p);o=base.audit.aligned(d,pd.read_csv(p))
        for n,c in expected.items():
            a=base.audit.binary(o[n]);req((int((a&y).sum()),int((a&~y).sum()))==c,f'{n} count parity');refs[n]=a
    req(len(y)==3844 and y.sum()==3144 and X.shape==(3844,6),'Training shape/count parity');return d,X,refs,hashes

def summarize(dec,refs,y,g):
    rows=[];groups=[];r=refs['rbf_pool4']
    for n,p in {**refs,**dec}.items():
        rows.append(dict(model=n,**metrics(y,p,g),recovered_FN=int((y&~r&p).sum()),lost_TP=int((y&r&~p).sum()),new_FP=int((~y&~r&p).sum()),removed_FP=int((~y&r&~p).sum())))
        groups.extend(dict(model=n,group=k,label='drone' if y[g==k][0] else 'background',rate=float(p[g==k].mean())) for k in np.unique(g))
    m=pd.DataFrame(rows);m['pooled_ok']=m.PFA<=.05+1e-12;m['worst_ok']=m.worst_PFA<=.10+1e-12;return m,pd.DataFrame(groups)

def aggregate(df,by):
    z=df.groupby(by)[['TP','FN','FP','TN']].sum();z['PD']=z.TP/(z.TP+z.FN);z['PFA']=z.FP/(z.FP+z.TN);return z

def plots(m,groups,sel,curve,matched,show,out):
    import matplotlib.pyplot as plt
    def save(fig,n):fig.tight_layout();fig.savefig(out/n,dpi=150)
    names=['DSP Recovery4','Logistic Original6','linear_6','rbf_5','rbf_pool4','RF_oob_pool',*POLICIES,'GB_fixed_fit','GB_fixed_group'];q=m.set_index('model').loc[names];fig,ax=plt.subplots(1,2,figsize=(13,5))
    for a,col,cap in zip(ax,['PFA','worst_PFA'],[5,10]):
        for i,(n,r) in enumerate(q.iterrows(),1):a.scatter(100*r[col],100*r.PD,label=f'{i}: {n}');a.annotate(str(i),(100*r[col],100*r.PD),xytext=(4,4+4*(i%3)),textcoords='offset points')
        a.axvline(cap,color='k',ls='--');a.set(xlabel=col+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('Nested training development — exploratory');save(fig,'01_operating_points.png')
    z=curve.groupby('rounds')[['fit_loss','held_loss','auc','pauc']].mean();a=aggregate(curve,'rounds');fig,ax=plt.subplots(1,3,figsize=(13,4));z[['fit_loss','held_loss']].plot(ax=ax[0],marker='o');ax[0].set(ylabel='Balanced log loss',title='Loss vs rounds');z[['auc','pauc']].plot(ax=ax[1],marker='o');ax[1].set(title='Group-held-out ranking');(a[['PD','PFA']]*100).plot(ax=ax[2],marker='o');ax[2].axhline(5,color='k',ls='--');ax[2].set(title='Fit-calibrated operating rates',ylabel='Rate [%]');fig.suptitle('Fixed single-ensemble stage diagnostic — no selection');save(fig,'02_learning_curves.png')
    z=aggregate(matched,['model','source']);fig,ax=plt.subplots(1,2,figsize=(11,4));
    for a,col in zip(ax,['PD','PFA']):(z[col].unstack()*100).plot.bar(ax=a,rot=20);a.set(ylabel=col+' [%]')
    ax[1].axhline(5,color='k',ls='--');fig.suptitle('Same component trees and budget — different calibration sets');save(fig,'03_matched_calibration.png')
    fig,ax=plt.subplots(2,1,figsize=(13,7));ns=['Logistic Original6','rbf_pool4','RF_oob_pool',*POLICIES]
    for a,lab in zip(ax,['drone','background']):
        z=groups[(groups.label==lab)&groups.model.isin(ns)].pivot(index='group',columns='model',values='rate')[ns];z.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in z.index];(z*100).plot.bar(ax=a,rot=0);a.set(ylabel='Rate [%]',title=lab);a.legend(fontsize=8)
        if lab=='background':a.axhline(5,color='k',ls='--');a.axhline(10,color='k',ls=':')
    save(fig,'04_groups.png');fig,ax=plt.subplots(1,2,figsize=(12,4));q.loc[list(POLICIES),['recovered_FN','lost_TP']].plot.barh(ax=ax[0]);q.loc[list(POLICIES),['removed_FP','new_FP']].plot.barh(ax=ax[1]);fig.suptitle('Paired changes vs RBF Pool4');save(fig,'05_paired.png')
    if show:plt.show()
    else:plt.close('all')

def selftest():
    rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),40);y=np.tile(np.repeat([False,True],20),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),6))+y[:,None];S=[(1,10,.1,'balanced'),(2,15,.1,'balanced')];C=CAL
    e=fit(X,y,g,S[0]);np.testing.assert_allclose(expit(raw(e,X)),e.predict_proba(X)[:,1]);np.testing.assert_array_equal(lower_median([[1,-1,1],[1,1,-1],[-1,-1,1],[-1,-1,1]])>0,[False,False,True])
    eng=Engine(X,y,g,f,S,C);a,_,t=eng.evaluate((2,3,4,5),1,S[0]);X2=X.copy();X2[f==1]+=100;_,_,t2=Engine(X2,y,g,f,S,C).evaluate((2,3,4,5),1,S[0]);np.testing.assert_array_equal(t,t2)
    d,m,s,_,curve,match,models,full=run(X,y,g,f,S,C,False);req(all(np.array_equal(d[n],m[n]>0) for n in d),'Decision mismatch');req(len(s)==5*len(d) and len(curve)==25 and len(match)==30,'Nested output counts');req(all(np.isfinite(predict(v,X)).all() for v in models.values()),'Inference');print('Gradient boosting checks (sigmoid, ties, group isolation, nested run, inference): PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--no-show',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning');start=time.perf_counter();d,X,refs,hashes=load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);print(f'Exact six-feature training parity: PASS. {len(SPECS)} settings x {len(CAL)} calibration choices.',flush=True)
    dec,margin,sel,search,curve,matched,models,full=run(X,y,g,f);m,groups=summarize(dec,refs,y,g);req(all(base.digest(p)==v for p,v in hashes.items()),'Input changed');OUT.mkdir(parents=True,exist_ok=False)
    for n,z in [('metrics',m),('group_rates',groups),('outer_selections',sel),('inner_search',search),('learning_curves',curve),('matched_calibration',matched),('provisional_settings',full)]:z.to_csv(OUT/(n+'.csv'),index=False)
    d[base.audit.KEYS].assign(**dec).to_csv(OUT/'outer_decisions.csv',index=False);d[base.audit.KEYS].assign(**margin).to_csv(OUT/'outer_margins.csv',index=False)
    for n,v in models.items():
        p=OUT/(n+'.joblib');joblib.dump(v,p);np.testing.assert_array_equal(predict(v,X),predict(joblib.load(p),X))
    (OUT/'provenance.json').write_text(json.dumps(dict(sklearn_version=base.sklearn.__version__,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in hashes.items()},script_sha256=base.digest(Path(__file__)),test_access=False,validation_access=False,decision='lower median of component logit margins > 0; strict majority'),indent=2),encoding='utf-8')
    fields=['model','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','pooled_ok','worst_ok'];print('\nNESTED TRAINING DEVELOPMENT (exploratory)\n'+m[fields].round(4).to_string(index=False));print('\nMATCHED CALIBRATION\n'+aggregate(matched,['model','source'])[['PD','PFA','FN','FP']].round(4).to_string());print('\nLEARNING CURVE (mean fold metrics)\n'+curve.groupby('rounds')[['fit_loss','held_loss','auc','pauc']].mean().round(4).to_string());print('\nPAIRED VS RBF POOL4\n'+m[m.model.str.startswith('GB_')][['model','recovered_FN','lost_TP','new_FP','removed_FP']].to_string(index=False));print('\nPROVISIONAL SETTINGS (selection CV only)\n'+full.round(4).to_string(index=False));print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f} s. No validation/test audio or features read.');plots(m,groups,sel,curve,matched,not a.no_show,OUT)

if __name__=='__main__':main()
