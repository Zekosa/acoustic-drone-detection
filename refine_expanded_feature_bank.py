"""Phase 6.1j. Training-only feature refinement. Requires optimize_expanded_feature_bank.py.
Run from project root: python refine_expanded_feature_bank.py [--no-show]
No audio, validation/test, or historical decisions are used to fit any model.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import argparse, itertools, json, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib.pyplot as plt
import optimize_expanded_feature_bank as prev
import compare_dsp_ml_residuals as audit
ROOT=Path(__file__).resolve().parent
COUNTS=(6,8,10,12,15,20)
MODES=('anchor','family','iterative')
PENALTIES=(0.,.5,1.)
LAMBDAS=(.001,.01,.1)
LIMITS=(.02,.03,.04,.05)
# Fixed group-balanced training and robust scaling; isolate representation and penalty.
SPECS=[('fixed',5,l,a) for l,a in itertools.product(LAMBDAS,PENALTIES)]+[(m,n,l,a) for m,n,l,a in itertools.product(MODES,COUNTS,LAMBDAS,PENALTIES)]
POLICIES={'Fixed5':('fixed',.04,'pooled'),'Anchor4':('anchor',.04,'pooled'),'Family4':('family',.04,'pooled'),'Iterative4':('iterative',.04,'pooled'),'Any4':('any',.04,'pooled'),'Any5':('any',.05,'pooled'),'Robust5':('any',.05,'robust'),'Robust4':('any',.04,'robust')}
POLICIES.update({f'Size{n}_4':(n,.04,'pooled') for n in COUNTS})
POLICIES.update({'L2_4':('l2',.04,'pooled'),'Elastic4':('elastic',.04,'pooled'),'L1_4':('l1',.04,'pooled')})

def req(ok,msg):
    if not ok: raise ValueError(msg)

def fit(X,y,g,cols,lam,alpha):
    if alpha==0:
        m=prev.fit(X,y,g,cols,lam,'group_balanced','robust');m['alpha']=0.;return m
    R=X[:,cols];mu=np.median(R,axis=0);sd=R.std(0);scale=np.percentile(R,75,axis=0)-np.percentile(R,25,axis=0)
    scale=np.where(scale>1e-12,scale,sd);scale=np.where(scale>1e-12,scale,1.)
    Z=(R-mu)/scale;a=prev.weights(y,g,'group_balanced');p=len(cols);l1=lam*alpha;l2=lam*(1-alpha)
    # Split w=u-v, u,v>=0. Smooth convex equivalent of nonsmooth elastic net.
    def loss(t):
        u,v=t[:p],t[p:2*p];w=u-v;z=Z@w+t[-1];r=a*(expit(z)-y)
        grad=Z.T@r+l2*w
        return float(np.sum(a*np.logaddexp(0,np.where(y,-z,z)))+l1*(u+v).sum()+.5*l2*(w@w)),np.r_[grad+l1,-grad+l1,r.sum()]
    bounds=[(0,None)]*(2*p)+[(None,None)]
    start=np.zeros(2*p+1)
    opt=minimize(loss,start,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=3000,gtol=1e-9,ftol=1e-14,maxls=60))
    def kkt(t):
        w=t[:p]-t[p:2*p];z=Z@w+t[-1];r=a*(expit(z)-y);grad=Z.T@r+l2*w
        err=np.where(np.abs(w)>1e-8,np.abs(grad+l1*np.sign(w)),np.maximum(np.abs(grad)-l1,0))
        return max(float(err.max()),abs(float(r.sum())))
    if kkt(opt.x)>2e-5:
        opt=minimize(loss,opt.x,jac=True,bounds=bounds,method='SLSQP',options=dict(maxiter=2000,ftol=1e-13))
    req(np.isfinite(opt.x).all() and kkt(opt.x)<=2e-5,f'Elastic-net KKT failed ({kkt(opt.x):.3g}): {opt.message}')
    w=opt.x[:p]-opt.x[p:2*p];return dict(cols=list(map(int,cols)),center=mu.tolist(),scale=scale.tolist(),weights=w.tolist(),bias=float(opt.x[-1]),alpha=float(alpha),kkt=float(kkt(opt.x)))

def normalized(X,y,g):
    a=prev.weights(y,g,'group_balanced');mu=np.average(X,axis=0,weights=a);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=a));valid=sd>1e-12
    Z=np.clip((X-mu)/np.where(valid,sd,1.),-6,6);Z-=np.average(Z,axis=0,weights=a)
    norm=np.sqrt(np.sum(a[:,None]*Z**2,axis=0));valid &= norm>1e-12
    Z*=np.sqrt(a)[:,None]/np.where(valid,norm,1.)
    return Z,a,valid

def rank_new(X,y,g,anchors,keys,mode,n):
    if mode=='anchor': return prev.rank_features(X,y,g,anchors,'anchored_residual',n)
    Z,a,valid=normalized(X,y,g);chosen=list(anchors);families=np.array([k[0] for k in keys]);redundancy=np.zeros(X.shape[1])
    for j in chosen: redundancy=np.maximum(redundancy,np.abs(Z.T@Z[:,j]))
    def relevance():
        m=prev.fit(X,y,g,chosen,.01,'group_balanced','standard');r=y-expit(prev.score(X,m));r=(r-np.average(r,weights=a))*np.sqrt(a);r/=max(np.linalg.norm(r),1e-12)
        return np.abs(Z.T@r)
    rel=relevance()
    while len(chosen)<n:
        v=rel*(1-.5*redundancy)
        if mode=='family':
            # Penalize repeated *additional* family selections, not the original anchors.
            counts={k:int(np.sum(families[chosen[len(anchors):]]==k)) for k in set(families)}
            v/=np.array([np.sqrt(1+counts[k]) for k in families])
        v[~valid | (redundancy>=.98)]=-np.inf;v[chosen]=-np.inf
        j=int(np.argmax(v));req(np.isfinite(v[j]),'Insufficient nonredundant features');chosen.append(j);redundancy=np.maximum(redundancy,np.abs(Z.T@Z[:,j]))
        # Recompute residual after every two additions, on fitting rows only.
        if mode=='iterative' and (len(chosen)-len(anchors))%2==0 and len(chosen)<n:rel=relevance()
    return chosen

class Engine:
    def __init__(self,X,y,g,f,anchors,keys):self.X=X;self.y=y;self.g=g;self.f=f;self.anchors=anchors;self.keys=keys;self.ranks={};self.cache={}
    def model(self,allowed,k):
        allowed=tuple(allowed);key=(allowed,k);mask=np.isin(self.f,allowed);mode,n,l,a=SPECS[k]
        if key not in self.cache:
            if mode=='fixed':cols=self.anchors
            else:
                rk=(allowed,mode)
                if rk not in self.ranks:self.ranks[rk]=rank_new(self.X[mask],self.y[mask],self.g[mask],self.anchors,self.keys,mode,max(s[1] for s in SPECS if s[0]==mode))
                cols=self.ranks[rk][:n]
            m=fit(self.X[mask],self.y[mask],self.g[mask],cols,l,a);s=prev.score(self.X[mask],m);m['thresholds']=[prev.threshold(s,self.y[mask],q) for q in LIMITS];self.cache[key]=m
        return self.cache[key]

def search(e,allowed):
    ix=np.flatnonzero(np.isin(e.f,allowed));Y=e.y[ix];G=e.g[ix];P=np.zeros((len(SPECS),len(LIMITS),len(ix)),bool)
    for held in allowed:
        sub=tuple(v for v in allowed if v!=held);te=e.f==held;loc=e.f[ix]==held
        req(not set(e.g[te])&set(e.g[np.isin(e.f,sub)]),'Group leakage')
        for k in range(len(SPECS)):
            m=e.model(sub,k);s=prev.score(e.X[te],m);P[k][:,loc]=s[None,:]>np.array(m['thresholds'])[:,None]
    rows=[]
    for k,j in itertools.product(range(len(SPECS)),range(len(LIMITS))):
        mode,n,l,a=SPECS[k];rows.append(dict(k=k,j=j,mode=mode,n=n,lambda_=l,alpha=a,limit=LIMITS[j],**audit.metrics(Y,P[k,j],G)))
    return rows

def choose(rows,policy):
    mode,budget,obj=POLICIES[policy]
    def eligible(r):
        if isinstance(mode,int):return r['n']==mode
        if mode=='any':return True
        if mode in ('l2','elastic','l1'):return r['alpha']=={'l2':0.,'elastic':.5,'l1':1.}[mode]
        return r['mode']==mode
    def rank(r):
        ok=r['PFA']<=budget+1e-12
        lead=(ok,0 if ok else -r['PFA'])
        if obj=='robust':lead+=(r['worst_PFA']<=.10+1e-12,-max(0.,r['worst_PFA']-.10),min(r['PD'],r['macro_PD']),r['worst_PD'])
        return lead+(r['PD'],r['macro_PD'],r['worst_PD'],-r['PFA'],-r['n'],-r['k'],-r['j'])
    return max((r for r in rows if eligible(r)),key=rank)

def load_old(d,X,keys,y,g,refs,root,paths,hashes):
    p=root/'results/ml_expanded_feature_bank';old={}
    for name in ('outer_decisions.csv','outer_margins.csv','outer_models.json','selected_features.csv'):
        q=p/name;paths['previous_'+name]=q;hashes['previous_'+name]=audit.digest(q)
    decisions=audit.aligned(d,pd.read_csv(p/'outer_decisions.csv'));margins=audit.aligned(d,pd.read_csv(p/'outer_margins.csv'));models=json.loads((p/'outer_models.json').read_text(encoding='utf-8'));sel=pd.read_csv(p/'selected_features.csv')
    for name,expected in {'Expanded5':(3032,27),'Size10_4':(3032,28),'Expanded4':(2960,25),'Size20_4':(2842,33),'Size40_4':(2877,28)}.items():
        v=audit.binary(decisions[name]);s=margins[name].to_numpy(float);m=audit.metrics(y,v,g);req((m['TP'],m['FP'])==expected and np.array_equal(s>0,v),f'Previous parity: {name}')
        for held in sorted(d.outer_fold.unique()):
            te=d.outer_fold.to_numpy()==held;mod=models[f'{name}/{held}'];req([list(keys[j]) for j in mod['cols']]==mod['features'],'Previous catalog mismatch');pred=prev.score(X[te],mod)-mod['threshold'];np.testing.assert_allclose(pred,s[te],rtol=1e-8,atol=1e-8);req(np.array_equal(pred>0,v[te]),'Previous score parity')
        old[name]=v
    print('Previous expanded decisions, metrics, and model-score reconstruction: PASS')
    return old,sel[sel.policy.isin(['Expanded5','Size10_4','Expanded4'])].copy()

def run(d,X,keys,anchors,y,g,f,refs,old,oldsel,out,show=False,full=True):
    out.mkdir(parents=True,exist_ok=True);folds=tuple(sorted(set(f)));req(len(folds)==5,'Need five folds');req(all(len(set(f[g==k]))==1 and len(set(y[g==k]))==1 for k in set(g)),'Invalid groups')
    e=Engine(X,y,g,f,anchors,keys);dec={k:np.zeros(len(y),bool) for k in POLICIES};margin={k:np.zeros(len(y)) for k in POLICIES};sels=[];inner=[];features=[];models={}
    for held in folds:
        allowed=tuple(v for v in folds if v!=held);te=f==held;rows=search(e,allowed);inner.extend(dict(outer_fold=int(held),**r) for r in rows)
        for name in POLICIES:
            r=choose(rows,name);m=e.model(allowed,r['k']);t=m['thresholds'][r['j']];s=prev.score(X[te],m);dec[name][te]=s>t;margin[name][te]=s-t
            sels.append(dict(outer_fold=int(held),policy=name,**r,held_PD=float(dec[name][te&y].mean()),held_PFA=float(dec[name][te&~y].mean()),inner_feasible=r['PFA']<=POLICIES[name][1]+1e-12))
            models[f'{name}/{held}']=dict(**m,threshold=t,features=[list(keys[j]) for j in m['cols']])
            for i,j in enumerate(m['cols']):features.append(dict(outer_fold=int(held),policy=name,position=i+1,family=keys[j][0],feature=keys[j][1],coefficient=m['weights'][i]))
        print(f'Outer fold {held}/5 complete',flush=True)
    # Old binary decisions used ONLY below, for descriptive reporting.
    allmiss=y&~np.column_stack(list(refs.values())).any(1);shared=y&~refs['DSP Recovery4']&~refs['ML fixed'];base=refs['ML baseline'];prior=old['Expanded5']
    if len(y)==3844:req(int(allmiss.sum())==79 and int(shared.sum())==111,'Historical cohort mismatch')
    bank={**{k:refs[k] for k in ('ML baseline','DSP Recovery4','DSP Both5 exploratory','ML fixed')},**old,**dec}
    def row(name,p):return dict(model=name,**audit.metrics(y,p,g),recovered_all79=int((p&allmiss).sum()),recovered_shared111=int((p&shared).sum()),recovered_Expanded5_FN=int((p&y&~prior).sum()),lost_Expanded5_TP=int((~p&y&prior).sum()),new_Expanded5_FP=int((p&~y&~prior).sum()),removed_Expanded5_FP=int((~p&~y&prior).sum()))
    met=pd.DataFrame([row(k,p) for k,p in bank.items()]);met['pooled_ok']=met.PFA<=.05+1e-12;met['worst_bg_ok']=met.worst_PFA<=.1+1e-12
    gr=pd.DataFrame([dict(group=k,label=d.label[g==k].iloc[0],clips=int((g==k).sum()),model=n,rate=float(p[g==k].mean())) for k in sorted(set(g)) for n,p in bank.items()]);sel=pd.concat([oldsel,pd.DataFrame(features)],ignore_index=True);sel['active']=sel.coefficient.abs()>1e-8
    freq=sel.groupby(['policy','family','feature']).agg(folds_selected=('outer_fold','nunique'),active_folds=('active','sum'),mean_coefficient=('coefficient','mean')).reset_index().sort_values(['policy','folds_selected','active_folds'],ascending=[True,False,False]);stab=[]
    for name,s in sel.groupby('policy'):
        sets=[set(zip(q.family,q.feature)) for _,q in s.groupby('outer_fold')];active=[set(zip(q[q.active].family,q[q.active].feature)) for _,q in s.groupby('outer_fold')];j=lambda a,b:len(a&b)/len(a|b) if a|b else 1.
        stab.append(dict(policy=name,mean_selected=s.groupby('outer_fold').size().mean(),mean_active=s.groupby('outer_fold').active.sum().mean(),mean_jaccard=np.mean([j(a,b) for a,b in itertools.combinations(sets,2)]),mean_active_jaccard=np.mean([j(a,b) for a,b in itertools.combinations(active,2)])))
    st=pd.DataFrame(stab);union=[]
    for name,p in {'historical12':np.column_stack(list(refs.values())).any(1),'historical12_plus_old':np.column_stack(list(refs.values())+list(old.values())).any(1),'all':np.column_stack(list(refs.values())+list(old.values())+list(dec.values())).any(1)}.items():union.append(dict(bank=name,**audit.metrics(y,p,g)))
    for name,df in [('metrics',met),('outer_selections',pd.DataFrame(sels)),('inner_search',pd.DataFrame(inner)),('selected_features',sel),('feature_frequency',freq),('selection_stability',st),('group_rates',gr),('diagnostic_unions',pd.DataFrame(union)),('outer_decisions',pd.concat([d[audit.KEYS].reset_index(drop=True),pd.DataFrame(dec)],axis=1)),('outer_margins',pd.concat([d[audit.KEYS].reset_index(drop=True),pd.DataFrame(margin)],axis=1))]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'outer_models.json').write_text(json.dumps(models,indent=2),encoding='utf-8')
    if full:
        rows=search(e,folds);fm={};fr=[]
        for name in POLICIES:
            r=choose(rows,name);m=e.model(folds,r['k']);t=m['thresholds'][r['j']];fm[name]=dict(**m,threshold=t,features=[list(keys[j]) for j in m['cols']],selection=r);fr.append(dict(policy=name,**r))
        (out/'provisional_full_models.json').write_text(json.dumps(fm,indent=2),encoding='utf-8');pd.DataFrame(fr).to_csv(out/'provisional_full_selections.csv',index=False)
    print('\nNESTED DEVELOPMENT\n'+met.to_string(index=False,float_format=lambda x:f'{x:.4f}'));print('\nFEATURE STABILITY\n'+st.to_string(index=False,float_format=lambda x:f'{x:.3f}'));print('\nPREVIOUS BEST FEATURES\n'+freq[freq.policy.isin(['Expanded5','Size10_4'])].to_string(index=False));print('\nDIAGNOSTIC OR UNION (not a calibrated detector)\n'+pd.DataFrame(union).to_string(index=False))
    focus=['DSP Both5 exploratory','ML fixed','Expanded5','Size10_4','Any5','Robust5','Family4','Iterative4'];figs=[]
    fig,ax=plt.subplots(figsize=(13,7),layout='constrained');
    for _,r in met.iterrows():ax.scatter(100*r.PFA,100*r.PD);ax.annotate(r.model,(100*r.PFA,100*r.PD),xytext=(4,3),textcoords='offset points',fontsize=8)
    ax.axvline(5,ls='--',c='k');ax.set(xlabel='Pooled PFA [%]',ylabel='PD [%]',title='Nested development — feature refinement');figs.append(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained');z=met.set_index('model').loc[[f'Size{n}_4' for n in COUNTS]]
    for k in ('PD','macro_PD','worst_PD'):axs[0].plot(COUNTS,100*z[k],'o-',label=k)
    for k in ('PFA','worst_PFA'):axs[1].plot(COUNTS,100*z[k],'o-',label=k)
    axs[1].axhline(5,ls='--',c='k');axs[1].axhline(10,ls=':',c='k');
    for ax in axs:ax.legend();ax.set(xlabel='Selected raw feature count',ylabel='Rate [%]')
    figs.append(fig)
    fig,axs=plt.subplots(2,1,figsize=(15,9),layout='constrained');
    for ax,l in zip(axs,['drone','background']):
        z=gr[gr.label.eq(l)&gr.model.isin(focus)].pivot(index='group',columns='model',values='rate').reindex(columns=focus)*100;z.index=[v.replace('drone_interval_','D').replace('background_block_','B') for v in z.index];z.plot.bar(ax=ax);ax.set(ylabel='PD [%]' if l=='drone' else 'PFA [%]');
        if l=='background':ax.axhline(5,ls='--',c='k');ax.axhline(10,ls=':',c='k')
    figs.append(fig)
    fig,axs=plt.subplots(1,2,figsize=(15,7),layout='constrained');z=st.set_index('policy');z[['mean_selected','mean_active']].plot.barh(ax=axs[0]);z[['mean_jaccard','mean_active_jaccard']].plot.barh(ax=axs[1]);axs[1].set_xlim(0,1);axs[0].set_title('Raw selected vs nonzero coefficients');axs[1].set_title('Mean pairwise fold Jaccard');figs.append(fig)
    fig,axs=plt.subplots(1,2,figsize=(14,7),layout='constrained');z=met.set_index('model').loc[focus];z[['recovered_Expanded5_FN','lost_Expanded5_TP']].plot.barh(ax=axs[0]);z[['removed_Expanded5_FP','new_Expanded5_FP']].plot.barh(ax=axs[1]);fig.suptitle('Paired changes relative to prior Expanded5');figs.append(fig)
    fig,ax=plt.subplots(figsize=(13,6),layout='constrained');met.set_index('model')[['recovered_all79','recovered_shared111']].plot.bar(ax=ax);ax.set(ylabel='Recovered clips',title='Historical failure cohorts — descriptive only');figs.append(fig)
    for i,fig in enumerate(figs,1):fig.savefig(out/f'{i:02d}_figure.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')
    return dec,met

def selftest():
    global SPECS,COUNTS,POLICIES
    import tempfile
    rng=np.random.default_rng(42);g=np.repeat([f'g{i}' for i in range(20)],15);f=np.repeat(np.tile(np.arange(1,6),4),15);y=np.repeat(np.arange(20)<10,15);X=rng.normal(size=(len(y),35));X[:,0]+=2*y;X[:,5]+=3*y;anchors=list(range(5));keys=[(f'family{j%5}',str(j)) for j in range(X.shape[1])];tr=f!=1
    for a in PENALTIES:
        m=fit(X[tr],y[tr],g[tr],list(range(10)),.01,a);req(np.isfinite(prev.score(X,m)).all(),'Nonfinite test score');np.testing.assert_allclose(prev.score(X,m),prev.score(X,json.loads(json.dumps(m))),atol=0,rtol=0)
    for mode in MODES:req(5 in rank_new(X[tr],y[tr],g[tr],anchors,keys,mode,8),'Complementary feature missing')
    orig=(SPECS,COUNTS,POLICIES);COUNTS=(6,8);SPECS=[('fixed',5,.01,0.)]+[(m,n,.01,a) for m,n,a in itertools.product(MODES,COUNTS,(0.,.5,1.))];POLICIES={k:v for k,v in POLICIES.items() if not k.startswith('Size') or k in ('Size6_4','Size8_4')}
    try:
        e=Engine(X,y,g,f,anchors,keys);X2=X.copy();X2[~tr]+=100;e2=Engine(X2,y,g,f,anchors,keys)
        for k in range(len(SPECS)):req(e.model((2,3,4,5),k)==e2.model((2,3,4,5),k),'Held-out isolation failed')
        d=pd.DataFrame(dict(filename=[str(i) for i in range(len(y))],label=np.where(y,'drone','background'),group=g,outer_fold=f));refs={k:X[:,0]>1 for k in ('DSP Recovery4','DSP Both5 exploratory','ML fixed','ML baseline')};old={k:X[:,0]>1 for k in ('Expanded5','Size10_4','Expanded4','Size20_4','Size40_4')};oldsel=pd.DataFrame([dict(outer_fold=i,policy=k,position=1,family=keys[0][0],feature=keys[0][1],coefficient=1.) for i in range(1,6) for k in ('Expanded5','Size10_4','Expanded4')])
        with tempfile.TemporaryDirectory() as tmp:
            run(d,X,keys,anchors,y,g,f,refs,old,oldsel,Path(tmp));req(len(list(Path(tmp).glob('*_figure.png')))==6,'Missing plots');req((Path(tmp)/'provisional_full_models.json').exists(),'Missing full fit')
    finally:SPECS,COUNTS,POLICIES=orig
    print('Synthetic checks (elastic-net KKT, complementary ranking, held-out isolation, serialization, nested pipeline, six plots): PASS')

def main():
    p=argparse.ArgumentParser();p.add_argument('--no-show',action='store_true');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:selftest();return
    start=time.perf_counter();d,X,keys,anchors,y,g,f,refs,paths,hashes=prev.load(ROOT);old,sel=load_old(d,X,keys,y,g,refs,ROOT,paths,hashes)
    print(f'{len(keys)} raw features; {len(SPECS)} fits x {len(LIMITS)} thresholds = {len(SPECS)*len(LIMITS)} candidates; {len(POLICIES)} policies',flush=True);out=ROOT/'results/ml_refined_feature_bank'
    run(d,X,keys,anchors,y,g,f,refs,old,sel,out,not args.no_show);req(all(audit.digest(paths[k])==v for k,v in hashes.items()),'Input changed');(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2));print(f'Input hashes unchanged. Saved to {out}; elapsed {time.perf_counter()-start:.2f} s. No validation/test/audio access.')
if __name__=='__main__':main()
