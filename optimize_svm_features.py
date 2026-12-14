"""SVM representation study: nested, training only. Run from repository root.
Requires train_svm_fusion.py, optimize_svm_operating_points.py and
optimize_expanded_feature_bank.py (and their existing training dependencies).
"""
import train_svm_fusion as base
import optimize_svm_operating_points as op
import optimize_expanded_feature_bank as bank
import argparse, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_svm_feature_optimization'
req=base.req
CAL=((.015,None),(.025,None),(.035,None),(.04,None),(.025,.10),(.035,.10))
# Deliberately bounded grid: common kernel settings for compact and expanded representations.
KS={'linear': [('linear',1.,0.,'balanced','standard'),('linear',3.,0.,'balanced','standard')],
    'rbf':[('rbf',1.,.01,'balanced','standard'),('rbf',30.,.03,'group_balanced','standard')]}
# Exact subset enumeration with one setting per kernel, plus both settings on full/expanded.
def specs():
    out=[]
    for k,settings in KS.items():
        for n in (2,3,4,5):
            for cols in itertools.combinations(range(6),n):out.append(('subset',cols,settings[0]))
        for s in settings:
            out.append(('fixed',tuple(range(6)),s))
            for mode,n in itertools.product(('hinge','marginal'),(7,8,10)):
                out.append((mode,n,s))
    return out

def count(spec):return len(spec[1]) if isinstance(spec[1],tuple) else spec[1]
def rank(X,y,g,mode,k,maximum=10):
    # Training-only weighted rank screen. Hinge residual targets cases with insufficient margin.
    a=base.weights(y,g,'group_balanced');a/=a.sum()
    mu=np.average(X,axis=0,weights=a);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=a));valid=sd>1e-12
    Z=np.clip((X-mu)/np.where(valid,sd,1.),-6,6);Z-=np.average(Z,axis=0,weights=a)
    Z*=np.sqrt(a)[:,None];norm=np.linalg.norm(Z,axis=0);valid &= norm>1e-12;Z/=np.where(valid,norm,1.)
    target=2*y.astype(float)-1
    if mode=='hinge':
        m=base.fit(X[:,:6],y,g,KS[k][0]);target=target*np.maximum(0,1-target*base.score(m,X[:,:6]))
    target=(target-np.average(target,weights=a))*np.sqrt(a)
    relevance=np.abs(Z.T@target)/max(np.linalg.norm(target),1e-12)
    chosen=list(range(6));redundancy=np.max(np.abs(Z.T@Z[:,chosen]),axis=1)
    while len(chosen)<maximum:
        v=relevance*(1-.5*redundancy);v[~valid|(redundancy>=.98)]=-np.inf;v[chosen]=-np.inf
        j=int(np.argmax(v));req(np.isfinite(v[j]),'Insufficient distinct bank features');chosen.append(j);redundancy=np.maximum(redundancy,np.abs(Z.T@Z[:,j]))
    return tuple(chosen)

def cols_for(X,y,g,s,ranks,allowed):
    mode,what,h=s
    if isinstance(what,tuple):return what
    key=(allowed,mode,h[0] if mode=='hinge' else 'both')
    if key not in ranks:ranks[key]=rank(X,y,g,mode,h[0])
    return ranks[key][:what]

def info(s,c):
    return dict(mode=s[0],n_features=count(s),subset=','.join(map(str,s[1])) if isinstance(s[1],tuple) else '',**base.describe(s[2],c[0]),train_group_cap=c[1])

class Engine:
    def __init__(self,X,y,g,f,S):self.X=X;self.y=y;self.g=g;self.f=f;self.S=S;self.ranks={};self.cache={}
    def fit(self,allowed,s):
        tr=np.isin(self.f,allowed);X,y,g=self.X[tr],self.y[tr],self.g[tr];cols=cols_for(X,y,g,s,self.ranks,allowed);m=base.fit(X[:,cols],y,g,s[2]);v=base.score(m,X[:,cols]);ts=np.array([op.calibrate(v,y,g,c) for c in CAL]);return m,cols,ts
    def get(self,allowed,held,s):
        key=(allowed,held,s)
        if key not in self.cache:
            req(held not in allowed,'Fold overlap');m,cols,ts=self.fit(allowed,s);v=base.score(m,self.X[self.f==held][:,cols]);self.cache[key]=(v,ts,len(m[0].support_))
        return self.cache[key]
    def search(self,allowed):
        f,y,g=self.f,self.y,self.g;ix=np.isin(f,allowed);rows=[];dr=[np.flatnonzero(g==k) for k in np.unique(g[ix&y])];bg=[np.flatnonzero(g==k) for k in np.unique(g[ix&~y])]
        for s in self.S:
            pred=np.zeros((len(CAL),len(y)),bool);ns=[]
            for held in allowed:
                v,t,n=self.get(tuple(k for k in allowed if k!=held),held,s);pred[:,f==held]=v[None,:]>t[:,None];ns.append(n)
            pd_=pred[:,ix&y].mean(1);fa=pred[:,ix&~y].mean(1);d=np.array([pred[:,j].mean(1) for j in dr]);b=np.array([pred[:,j].mean(1) for j in bg])
            for j,c in enumerate(CAL):rows.append(dict(spec=s,cal=c,PD=float(pd_[j]),PFA=float(fa[j]),macro_PD=float(d[:,j].mean()),worst_PD=float(d[:,j].min()),worst_PFA=float(b[:,j].max()),n_support=float(np.mean(ns))))
        return rows

def policies():
    return {f'{k}_{tag}':(k,n,r) for k in KS for tag,n,r in [(str(n),n,'robust') for n in (2,3,4,5,6,7,8,10)]+[('any',None,'robust'),('any_pool',None,'pooled')]}

def choose(rows,policy):
    k,n,rule=policy;pool=[r for r in rows if r['spec'][2][0]==k and (n is None or count(r['spec'])==n)]
    def order(r):
        p=r['PFA']<=.04+1e-12;w=r['worst_PFA']<=.10+1e-12
        return (p,0 if p else -r['PFA'],w if rule=='robust' else True,(-r['worst_PFA'] if rule=='robust' and not w else 0),r['PD'],r['macro_PD'],-r['PFA'],-count(r['spec']),-r['n_support'])
    return max(pool,key=order)

def run(X,y,g,f,keys,S=None,P=None,verbose=True):
    S=specs() if S is None else S;P=policies() if P is None else P;eng=Engine(X,y,g,f,S);folds=tuple(sorted(set(f)));dec={n:np.zeros(len(y),bool) for n in P};margin={n:np.zeros(len(y)) for n in P};sel=[];features=[];cvlog=[]
    req(all(len(set(f[g==k]))==1 and len(set(y[g==k]))==1 for k in set(g)),'Group leakage')
    def choose_and_fit(rows,allowed,held=None):
        fitted={};models={};full=[]
        for n,policy in P.items():
            q=choose(rows,policy);s,c=q['spec'],q['cal'];j=CAL.index(c)
            if s not in fitted:fitted[s]=eng.fit(allowed,s)
            m,cols,ts=fitted[s];t=float(ts[j]);common=dict(model=n,**info(s,c),inner_PD=q['PD'],inner_PFA=q['PFA'],inner_worst_PFA=q['worst_PFA'],n_support=len(m[0].support_))
            if held is not None:
                te=f==held;v=base.score(m,X[te][:,cols]);dec[n][te]=v>t;margin[n][te]=v-t;sel.append(dict(outer_fold=int(held),**common,threshold=t,**{('outer_'+k):v for k,v in base.audit.metrics(y[te],dec[n][te],g[te]).items()}))
                features.extend(dict(model=n,outer_fold=int(held),position=i+1,family=keys[col][0],feature=keys[col][1]) for i,col in enumerate(cols))
            else:
                p=base.portable(m,s[2],t);p['features']=[list(keys[col]) for col in cols];p['feature_indices']=list(cols);v=base.portable_score(p,X[:,cols]);np.testing.assert_allclose(v,base.score(m,X[:,cols]),atol=1e-8,rtol=1e-8);p['threshold']=op.calibrate(v,y,g,c);p.update(calibration_limit=c[0],train_group_cap=c[1],selection_policy=n);models[n]=p;full.append(dict(**common,**base.audit.metrics(y,v>p['threshold'],g)))
        return models,full
    for held in folds:
        allowed=tuple(k for k in folds if k!=held);rows=eng.search(allowed);cvlog.extend(dict(outer_fold=int(held),**info(q['spec'],q['cal']),**{k:v for k,v in q.items() if k not in ('spec','cal')}) for q in rows);choose_and_fit(rows,allowed,held)
        if verbose:print(f'Nested outer fold {held}/{len(folds)} complete',flush=True)
    rows=eng.search(folds);models,full=choose_and_fit(rows,folds)
    return dec,margin,pd.DataFrame(sel),pd.DataFrame(features),pd.DataFrame(cvlog),models,pd.DataFrame(full)

def summarize(dec,refs,y,g):
    prior=refs['rbf_pool4'];rows=[];groups=[]
    for n,p in {**refs,**dec}.items():
        rows.append(dict(model=n,**base.audit.metrics(y,p,g),recovered_FN=int((y&~prior&p).sum()),lost_TP=int((y&prior&~p).sum()),new_FP=int((~y&~prior&p).sum()),removed_FP=int((~y&prior&~p).sum())))
        groups.extend(dict(model=n,group=k,label='drone' if y[g==k][0] else 'background',rate=float(p[g==k].mean())) for k in np.unique(g))
    met=pd.DataFrame(rows);met['pooled_feasible']=met.PFA<=.05+1e-12;met['worst_feasible']=met.worst_PFA<=.10+1e-12;return met,pd.DataFrame(groups)

def plots(met,groups,features,out,show):
    import matplotlib.pyplot as plt
    # Numbered labels and separate table, no overlapping long names.
    focus=['linear_pool3','rbf_robust4','rbf_pool4','linear_6','rbf_6','linear_any','rbf_any','linear_any_pool','rbf_any_pool'];q=met.set_index('model').loc[focus];fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,key,target in zip(axs,('PFA','worst_PFA'),(5,10)):
        for i,(name,r) in enumerate(q.iterrows(),1):ax.scatter(r[key]*100,r.PD*100,label=f'{i}: {name}');ax.annotate(str(i),(r[key]*100,r.PD*100),xytext=(4,4),textcoords='offset points')
        ax.axvline(target,color='k',ls='--');ax.set(xlabel=key+' [%]',ylabel='PD [%]');ax.grid(alpha=.2)
    axs[1].legend(fontsize=8,loc='lower right');fig.savefig(out/'01_operating_points.png',dpi=150)
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained');ns=[2,3,4,5,6,7,8,10]
    for k in KS:
        q=met.set_index('model').loc[[f'{k}_{n}' for n in ns]]
        for ax,metric in zip(axs.flat,('PD','PFA','worst_PD','worst_PFA')):ax.plot(ns,100*q[metric],'o-',label=k);ax.set(xlabel='Feature count',ylabel=metric+' [%]');ax.set_xticks(ns);ax.grid(alpha=.2)
    axs[0,1].axhline(5,color='k',ls='--');axs[1,1].axhline(10,color='k',ls='--');axs[0,0].legend();fig.savefig(out/'02_feature_count.png',dpi=150)
    fig,axs=plt.subplots(2,1,figsize=(14,8),layout='constrained');names=['rbf_pool4','linear_pool3','rbf_robust4','linear_any','rbf_any']
    for ax,lab in zip(axs,('drone','background')):
        q=groups[(groups.label==lab)&groups.model.isin(names)].pivot(index='group',columns='model',values='rate')[names];q.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in q.index];(q*100).plot.bar(ax=ax,rot=0);ax.set(ylabel='Rate [%]',title=lab);ax.legend(fontsize=8)
        if lab=='background':ax.axhline(5,ls='--',color='k');ax.axhline(10,ls=':',color='k')
    fig.savefig(out/'03_groups.png',dpi=150)
    fig,axs=plt.subplots(1,2,figsize=(12,6),layout='constrained');q=met.set_index('model').loc[[f'{k}_{tag}' for k in KS for tag in ('5','6','7','8','10','any')]];q[['recovered_FN','lost_TP']].plot.barh(ax=axs[0]);q[['removed_FP','new_FP']].plot.barh(ax=axs[1]);fig.suptitle('Paired changes vs earlier RBF Pool4');fig.savefig(out/'04_paired.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def selftest():
    rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),24);y=np.tile(np.repeat([False,True],12),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),15));X[:,0]+=2*y;X[:,6]+=3*y;keys=[('synthetic',str(j)) for j in range(X.shape[1])];s=('hinge',7,KS['linear'][0]);S=[('fixed',tuple(range(6)),KS['linear'][0]),s,('marginal',7,KS['rbf'][0])];P={'linear_6':('linear',6,'robust'),'linear_7':('linear',7,'robust'),'rbf_7':('rbf',7,'robust')}
    e=Engine(X,y,g,f,S);a=e.fit((2,3,4,5),s);X2=X.copy();X2[f==1]+=100;b=Engine(X2,y,g,f,S).fit((2,3,4,5),s);req(a[1]==b[1],'Feature selection leakage');np.testing.assert_array_equal(a[2],b[2]);req(6 in rank(X,y,g,'marginal','linear',7),'Known informative feature missing');dec,marg,sel,feat,cv,models,full=run(X,y,g,f,keys,S,P,False);req(len(sel)==15 and all(np.array_equal(dec[k],marg[k]>0) for k in dec),'Decision alignment');req(all(len(p['features'])==len(p['scale']) for p in models.values()),'Serialization feature mismatch');json.dumps(models,allow_nan=False);print('SVM feature checks (screening, holdout isolation, nested decisions, portable inference): PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();selftest()
    if args.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning');start=time.perf_counter();d,X6,refs,hashes=base.load();d2,A,keys,anc,y,g,f,_,paths,h=bank.load(ROOT);base.audit.aligned(d,d2);req(d.filename.tolist()==d2.filename.tolist(),'Bank row order mismatch');np.testing.assert_array_equal(A[:,anc],X6[:,:5]);hashes.update({paths[k]:v for k,v in h.items()});sixkey=('shape',base.FEATURES[-1]);oldkey=('shape','flatness 80-1000');req(oldkey in keys,'Original flatness missing in bank');np.testing.assert_allclose(A[:,keys.index(oldkey)],X6[:,5],rtol=0,atol=1e-8)
    extra=[j for j in range(len(keys)) if j not in anc and keys[j]!=oldkey and keys[j]!=sixkey];X=np.column_stack([X6,A[:,extra]]);keys=[*bank.ANCHORS,sixkey]+[keys[j] for j in extra];req(len(keys)==len(set(keys)),'Duplicate feature keys')
    p=ROOT/'results/ml_svm_operating_optimization/outer_decisions.csv';hashes[p]=base.digest(p);prior=base.audit.aligned(d,pd.read_csv(p));expected={'linear_pool3':(3099,19),'rbf_robust4':(3103,23),'rbf_pool4':(3118,28)}
    for n,v in expected.items():
        a=base.audit.binary(prior[n]);req((int((a&y).sum()),int((a&~y).sum()))==v,'Prior SVM mismatch '+n);refs[n]=a
    print(f'{X.shape[1]} aligned raw columns; {len(specs())} fits x {len(CAL)} thresholds per search.',flush=True)
    dec,margin,sel,features,cv,models,full=run(X,y,g,f,keys);met,groups=summarize(dec,refs,y,g);freq=features.groupby(['model','family','feature']).outer_fold.nunique().rename('folds_selected').reset_index().sort_values(['model','folds_selected'],ascending=[True,False]);st=[]
    for n,z in features.groupby('model'):
        sets=[set(zip(q.family,q.feature)) for _,q in z.groupby('outer_fold')];st.append(dict(model=n,mean_jaccard=float(np.mean([len(a&b)/len(a|b) for a,b in itertools.combinations(sets,2)]))))
    stable=pd.DataFrame(st);req(all(base.digest(p)==v for p,v in hashes.items()),'Input changed');OUT.mkdir(parents=True,exist_ok=False)
    for name,t in [('metrics',met),('outer_selections',sel),('selected_features',features),('feature_frequency',freq),('feature_stability',stable),('inner_search',cv),('group_rates',groups),('full_training_metrics',full)]:t.to_csv(OUT/(name+'.csv'),index=False)
    d[base.audit.KEYS].assign(**dec).to_csv(OUT/'outer_decisions.csv',index=False);d[base.audit.KEYS].assign(**margin).to_csv(OUT/'outer_margins.csv',index=False)
    (OUT/'provisional_models.json').write_text(json.dumps(dict(models=models,sklearn_version=base.sklearn.__version__,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in hashes.items()},validation_access=False,test_access=False),indent=2,allow_nan=False),encoding='utf-8')
    print('\nNESTED TRAINING DEVELOPMENT (exploratory)\n'+met.round(4).to_string(index=False));print('\nFEATURE STABILITY\n'+stable.round(4).to_string(index=False));print('\nFEATURE FREQUENCY — compact and primary candidates\n'+freq[freq.model.isin([f'{k}_{t}' for k in KS for t in ('2','3','any','any_pool')])].to_string(index=False));print('\nPROVISIONAL FULL-TRAINING FITS\n'+full.round(4).to_string(index=False));print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f} s. No validation/test audio or features read. Input hashes unchanged.');plots(met,groups,features,OUT,not args.no_show)

if __name__=='__main__':main()
