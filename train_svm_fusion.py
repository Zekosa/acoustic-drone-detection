"""Training-only SVM benchmark, fixed six-feature representation.
Run from repository root: python train_svm_fusion.py [--no-show]
Requires scikit-learn and existing DSP/logistic training archives.
No validation/test data or WAVs read. All selection is group-held-out training.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.svm import SVC
import sklearn
import compare_dsp_ml_residuals as audit

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_svm_fusion'
FEATURES=list(audit.FEATURES)+['flatness 80-1000 N1024 O75 raw median']
SHORT=['Mid persistence','Harmonic','High median PSD','Mid relative','Wave ACF','Low flatness']
LIMITS=(.025,.04,.05)
SPECS=[(k,c,g,w,s) for k,c,w,s in itertools.product(('linear','rbf'),(.1,1.,10.),('balanced','group_balanced'),('standard','robust')) for g in ((0.,) if k=='linear' else (.03,.15,.75))]
BASE={'Linear_baseline':('linear',1.,0.,'balanced','standard'),'RBF_baseline':('rbf',1.,.15,'balanced','standard')}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def weights(y,g,kind):
    w=np.zeros(len(y))
    for c in (False,True):
        mask=y==c
        if kind=='balanced': w[mask]=len(y)/2/mask.sum()
        else:
            groups=np.unique(g[mask])
            for k in groups:
                ix=mask&(g==k);w[ix]=len(y)/2/len(groups)/ix.sum()
    return w

def fit(X,y,g,spec):
    kernel,C,gamma,weighting,scaler=spec
    center=X.mean(0) if scaler=='standard' else np.median(X,0)
    sd=X.std(0); scale=sd if scaler=='standard' else np.quantile(X,.75,axis=0)-np.quantile(X,.25,axis=0)
    scale=np.where(scale>1e-12,scale,sd);scale=np.where(scale>1e-12,scale,1.)
    Z=(X-center)/scale; w=weights(y,g,weighting)
    est=SVC(C=C,kernel=kernel,gamma=gamma if kernel=='rbf' else 'scale',tol=1e-5,cache_size=200)
    est.fit(Z,y.astype(int),sample_weight=w)
    req(est.fit_status_==0 and np.array_equal(est.classes_,[0,1]),'SVM fit failed')
    return est,center,scale

def score(m,X):
    est,center,scale=m
    return est.decision_function((X-center)/scale)

def threshold(s,y,lim):
    bg=np.sort(s[~y])[::-1];k=int(np.floor(lim*len(bg)+1e-10));return float(bg[k])

def portable(m,spec,t):
    e,center,scale=m;k,c,g,w,s=spec
    r=dict(features=FEATURES,center=center.tolist(),scale=scale.tolist(),kernel=k,C=c,gamma=g,weighting=w,scaler=s,threshold=t,bias=float(e.intercept_[0]),n_support=int(len(e.support_)),support_by_class=e.n_support_.tolist())
    if k=='linear':r['weights']=e.coef_[0].tolist()
    else:r.update(support_vectors=e.support_vectors_.tolist(),dual_coef=e.dual_coef_[0].tolist())
    return r

def portable_score(m,X):
    z=(X-np.array(m['center']))/np.array(m['scale'])
    if m['kernel']=='linear':return z@np.array(m['weights'])+m['bias']
    sv=np.array(m['support_vectors']);a=np.array(m['dual_coef'])
    return np.concatenate([np.exp(-m['gamma']*cdist(z[i:i+256],sv,'sqeuclidean'))@a+m['bias'] for i in range(0,len(z),256)])

def describe(spec,lim):
    k,c,g,w,s=spec;return dict(kernel=k,C=c,gamma=g,weighting=w,scaler=s,limit=lim)

def pick(rows,kernel):
    r=[r for r in rows if r['spec'][0]==kernel];feasible=[q for q in r if q['PFA']<=.05+1e-12]
    return max(feasible,key=lambda q:(q['PD'],q['macro_PD'],-q['PFA'],-q['n_support'])) if feasible else min(r,key=lambda q:(q['PFA'],-q['PD'],-q['macro_PD']))

class Engine:
    def __init__(self,X,y,g,f,specs=SPECS): self.X=X;self.y=y;self.g=g;self.f=f;self.specs=specs;self.cache={}
    def get(self,train,held,spec):
        key=(tuple(train),held,spec)
        if key not in self.cache:
            tr=np.isin(self.f,train);te=self.f==held
            req(not (tr&te).any(),'Fold overlap')
            m=fit(self.X[tr],self.y[tr],self.g[tr],spec);s=score(m,self.X[tr]);h=score(m,self.X[te]);n=len(m[0].support_)
            self.cache[key]=(h,[threshold(s,self.y[tr],l) for l in LIMITS],n)
        return self.cache[key]
    def search(self,allowed):
        y=self.y;f=self.f;g=self.g;ix=np.isin(f,allowed);rows=[]
        for spec in self.specs:
            pred=np.zeros((len(LIMITS),len(y)),bool);counts=[]
            for held in allowed:
                train=tuple(k for k in allowed if k!=held);h,t,n=self.get(train,held,spec);pred[:,f==held]=h[None,:]>np.array(t)[:,None];counts.append(n)
            for j,l in enumerate(LIMITS):rows.append(dict(spec=spec,limit=l,n_support=float(np.mean(counts)),**audit.metrics(y[ix],pred[j,ix],g[ix])))
        return rows

def run(X,y,g,f,specs=SPECS,verbose=True):
    eng=Engine(X,y,g,f,specs);folds=tuple(sorted(set(f)));dec={n:np.zeros(len(y),bool) for n in (*BASE,'Linear_nested','RBF_nested')};margin={n:np.zeros(len(y)) for n in dec};sel=[];inner=[]
    for held in folds:
        allowed=tuple(v for v in folds if v!=held);te=f==held;tr=~te;rows=eng.search(allowed)
        for r in rows:inner.append(dict(outer_fold=int(held),**describe(r['spec'],r['limit']),**{k:v for k,v in r.items() if k not in ('spec','limit')}))
        choices={n:(s,.04,None) for n,s in BASE.items()}
        for k,n in [('linear','Linear_nested'),('rbf','RBF_nested')]:
            q=pick(rows,k);choices[n]=(q['spec'],q['limit'],q)
        for n,(s,l,q) in choices.items():
            m=fit(X[tr],y[tr],g[tr],s);raw=score(m,X[tr]);t=threshold(raw,y[tr],l);h=score(m,X[te]);dec[n][te]=h>t;margin[n][te]=h-t
            req((raw[~y[tr]]>t).sum()<=np.floor(l*(~y[tr]).sum()+1e-10),'Threshold cap')
            sel.append(dict(model=n,outer_fold=int(held),**describe(s,l),inner_PD=None if q is None else q['PD'],inner_PFA=None if q is None else q['PFA'],inner_feasible=None if q is None else q['PFA']<=.05+1e-12,n_support=len(m[0].support_),support_fraction=len(m[0].support_)/tr.sum(),**audit.metrics(y[te],dec[n][te],g[te])))
        if verbose:print(f'Nested outer fold {held}/{len(folds)} complete',flush=True)
    search=eng.search(folds);models={};full=[]
    for k,n in [('linear','Linear_nested'),('rbf','RBF_nested')]:
        q=pick(search,k);s=q['spec'];l=q['limit'];m=fit(X,y,g,s);v=score(m,X);t=threshold(v,y,l);r=portable(m,s,t)
        p=portable_score(r,X);np.testing.assert_allclose(p,v,rtol=1e-8,atol=1e-8);req(np.array_equal(p>t,v>t) or np.max(np.abs(p[(p>t)!=(v>t)]-t))<1e-8,'Portable decision mismatch away from threshold')
        # Portable inference becomes authoritative for later evaluation; tiny boundary ties are recorded.
        r['portable_training_disagreements']=int(((p>t)!=(v>t)).sum());r['threshold']=threshold(p,y,l);r['calibration_limit']=l;r['selection_cv_PD']=q['PD'];r['selection_cv_PFA']=q['PFA'];models[n]=r
        full.append(dict(model=n,**describe(s,l),n_support=r['n_support'],**audit.metrics(y,p>r['threshold'],g)))
    return dec,margin,pd.DataFrame(sel),pd.DataFrame(inner),pd.DataFrame([dict(**describe(q['spec'],q['limit']),**{k:v for k,v in q.items() if k not in ('spec','limit')}) for q in search]),models,pd.DataFrame(full)

def selftest():
    rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),24);y=np.tile(np.repeat([False,True],12),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),6))+1.8*y[:,None]
    for w in ('balanced','group_balanced'):
        a=weights(y,g,w);np.testing.assert_allclose([a[y].sum(),a[~y].sum()],[len(y)/2]*2)
    req(threshold(np.array([3.,3.,1.,0.]),np.array([False,False,True,True]),.5)==3.,'Threshold ties')
    tr=f!=1
    for s in BASE.values():
        m=fit(X[tr],y[tr],g[tr],s);v=score(m,X[tr]);t=threshold(v,y[tr],.04);p=portable(m,s,t)
        np.testing.assert_allclose(portable_score(json.loads(json.dumps(p)),X),score(m,X),atol=1e-8,rtol=1e-8)
        req(np.mean((score(m,X[~tr])>t)==y[~tr])>.7,'Synthetic separation')
    eng=Engine(X,y,g,f,list(BASE.values()));h,t,n=eng.get((2,3,4,5),1,BASE['Linear_baseline']);X2=X.copy();X2[~tr]+=100;_,t2,n2=Engine(X2,y,g,f).get((2,3,4,5),1,BASE['Linear_baseline']);req(t==t2 and n==n2,'Held-out leakage')
    dec,_,_,_,_,_,_=run(X,y,g,f,list(BASE.values()),False);req(all(len(p)==len(y) for p in dec.values()),'Nested result shape')
    print('SVM numerical checks (weights, ties, portable score, holdout isolation, nested smoke): PASS')

def load():
    d,pred,A,_,paths,h=audit.load(ROOT);src=ROOT/'results/ml_flatness_optimization';arc=src/'flatness_scores.npz';prov=src/'audio_provenance.json';outer=src/'outer_decisions.csv';manifest=ROOT/'data/manifest.csv';hashes={paths[k]:v for k,v in h.items()};hashes.update({p:digest(p) for p in (arc,prov,outer,manifest)})
    meta=pd.read_csv(manifest);audit.aligned(d,meta[meta.partition.eq('train')],audit.KEYS[:3]);req(not set(d.group)&set(meta.loc[~meta.partition.eq('train'),'group']),'Group separation')
    with np.load(arc,allow_pickle=False) as z:
        fn=z['filename'].tolist();names=z['feature'].tolist();F=z['scores'];sig=str(z['signature'].item())
    p=json.loads(prov.read_text(encoding='utf-8'));req(sig==hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest(),'Flatness provenance signature');req(fn==d.filename.tolist()==p['filename'] and names==p['features'] and len(set(names))==len(names),'Flatness alignment');req(p['manifest']==digest(manifest),'Manifest hash mismatch');req(F.shape==(len(d),len(names)),'Flatness shape')
    X=np.column_stack([A,F[:,names.index(FEATURES[-1])]]);req(np.isfinite(X).all(),'Invalid features')
    o=audit.aligned(d,pd.read_csv(outer));pred['Logistic Original6']=audit.binary(o.Original6);y=d.label.eq('drone').to_numpy();q=pred['Logistic Original6'];req((int((q&y).sum()),int((q&~y).sum()))==(3086,30),'Original6 count parity')
    return d,X,{k:pred[k] for k in ('DSP Recovery4','ML baseline','Logistic Original6')},hashes

def plots(met,search,groups,sel,out,show):
    import matplotlib.pyplot as plt
    def save(fig,n):fig.tight_layout();fig.savefig(out/n,dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for k,q in search.groupby('kernel'):ax[0].scatter(100*q.PFA,100*q.PD,label=k,alpha=.55,s=18)
    for r in met.itertuples():ax[1].scatter(100*r.PFA,100*r.PD,label=r.model);ax[1].annotate(r.model,(100*r.PFA,100*r.PD),xytext=(4,4),textcoords='offset points',fontsize=8)
    for a,title in zip(ax,['Training CV search (selection-biased)','Nested outer development']):a.axvline(5,ls='--',color='k');a.set(xlabel='PFA [%]',ylabel='PD [%]',title=title);a.grid(alpha=.2)
    ax[0].legend();save(fig,'01_operating_points.png')
    fig,ax=plt.subplots(2,1,figsize=(13,7));names=['DSP Recovery4','Logistic Original6','Linear_nested','RBF_nested']
    for a,lab in zip(ax,['drone','background']):
        q=groups[(groups.label==lab)&groups.model.isin(names)].pivot(index='group',columns='model',values='rate')[names];q.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in q.index];(q*100).plot.bar(ax=a,rot=0);a.set(ylabel='Rate [%]',title=lab);a.legend(fontsize=8)
        if lab=='background':a.axhline(5,ls='--',color='k')
    save(fig,'02_group_rates.png')
    fig,ax=plt.subplots(figsize=(10,5));q=sel.pivot(index='outer_fold',columns='model',values='support_fraction');(q*100).plot.bar(ax=ax,rot=0);ax.set(ylabel='Support vectors / fit clips [%]',title='Support-vector burden by outer fold');save(fig,'03_support_vectors.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));q=met.set_index('model').loc[['Linear_baseline','RBF_baseline','Linear_nested','RBF_nested']];q[['recovered_FN','lost_TP']].plot.barh(ax=ax[0]);q[['removed_FP','new_FP']].plot.barh(ax=ax[1]);fig.suptitle('Paired changes relative to Logistic Original6');save(fig,'04_paired_changes.png')
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();selftest()
    if args.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename it before intentional rerun');start=time.perf_counter();d,X,refs,hashes=load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int)
    print(f'Six-feature parity and training group audit: PASS. {len(SPECS)} fits x {len(LIMITS)} thresholds per search.',flush=True)
    dec,margin,sel,inner,search,models,full=run(X,y,g,f);allp={**refs,**dec};ref=refs['Logistic Original6'];rows=[];groups=[]
    for n,p in allp.items():
        rows.append(dict(model=n,**audit.metrics(y,p,g),recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum()),removed_FP=int((~y&ref&~p).sum())))
        for k in sorted(set(g)):ix=g==k;groups.append(dict(model=n,group=k,label=d.label[ix].iloc[0],clips=int(ix.sum()),rate=float(p[ix].mean())))
    met=pd.DataFrame(rows);met['feasible']=met.PFA<=.05+1e-12;groups=pd.DataFrame(groups);req(all(digest(p)==v for p,v in hashes.items()),'Input changed');OUT.mkdir(parents=True,exist_ok=False)
    for n,t in [('metrics',met),('outer_selections',sel),('inner_search',inner),('training_cv_search',search),('full_training_metrics',full),('group_rates',groups)]:t.to_csv(OUT/(n+'.csv'),index=False)
    d[audit.KEYS].assign(**allp).to_csv(OUT/'outer_decisions.csv',index=False);d[audit.KEYS].assign(**margin).to_csv(OUT/'outer_margins.csv',index=False)
    (OUT/'provisional_models.json').write_text(json.dumps(dict(models=models,sklearn_version=sklearn.__version__,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in hashes.items()},test_access=False,validation_access=False),indent=2,allow_nan=False),encoding='utf-8')
    print('\nNESTED TRAINING DEVELOPMENT (exploratory)\n'+met.round(4).to_string(index=False));print('\nOUTER SELECTED SETTINGS\n'+sel[['model','outer_fold','kernel','C','gamma','weighting','scaler','limit','inner_PD','inner_PFA','n_support','support_fraction','PD','PFA']].round(4).to_string(index=False));print('\nPROVISIONAL FULL-TRAINING FITS (not independent)\n'+full.round(4).to_string(index=False));print('\nGROUP RATES\n'+groups.pivot(index='group',columns='model',values='rate').round(4).to_string());print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f} s. No validation/test audio or features read. Input hashes unchanged.');plots(met,search,groups,sel,OUT,not args.no_show)

if __name__=='__main__':main()
