"""Phase 6.1i: nested training-only selection of expanded DSP features.
Run from project root: python optimize_expanded_feature_bank.py [--no-show]
Requires compare_dsp_ml_residuals.py and existing raw training archives.
No audio or validation/test features are accessed. No old decisions enter fitting.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import argparse, itertools, json, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib.pyplot as plt
import compare_dsp_ml_residuals as audit

ROOT=Path(__file__).resolve().parent
ARCHIVES={
 'band':('frequency_band_optimization/band_scores.npz','candidate'),
 'shape':('spectral_shape/shape_scores.npz','feature'),
 'dynamics':('spectral_dynamics/dynamics_scores.npz','feature'),
 'temporal':('temporal_optimization/temporal_scores.npz','feature'),
 'harmonic':('harmonic_optimization/harmonic_scores.npz','feature'),
 'acf':('autocorrelation_optimization/autocorrelation_scores.npz','feature')}
ORIGINAL=['rms_dbfs','target_db','ratio_db','temporal_mean_db','temporal_median_db','temporal_max_db','transient_db','persistence','variability_db','harmonic_score','autocorr_strength','periodicity_persistence','frequency_stability','reference_db']
# Explicit family allowlist; never automatically treat arbitrary CSV columns as features.
PREP=[f'{b}_{s}_{q}' for b in ('mid','high') for s in ('absolute','relative_full','relative_above500') for q in ('all','quiet50','quiet75')]
ANCHORS=[('temporal',audit.FEATURES[0]),('harmonic',audit.FEATURES[1]),('temporal',audit.FEATURES[2]),('prep',audit.FEATURES[3]),('acf',audit.FEATURES[4])]
SPECS=[('fixed5',5,.01,'balanced','standard')]
SPECS+=list(itertools.product(('fixed5',),(5,),(.001,.01,.1),('balanced','group_balanced'),('standard','robust')))
SPECS+=list(itertools.product(('marginal','anchored_residual'),(5,10,20,40),(.001,.01,.1),('balanced','group_balanced'),('standard','robust')))
SPECS=list(dict.fromkeys(SPECS)); LIMITS=(.02,.03,.04,.05)
POLICIES={'Baseline':('baseline',.04),'Optimized5':('fixed5',.04),'Marginal4':('marginal',.04),'Anchored4':('anchored_residual',.04),'Expanded3':('expanded',.03),'Expanded4':('expanded',.04),'Expanded5':('expanded',.05)}
POLICIES.update({f'Size{n}_4':(n,.04) for n in (5,10,20,40)})

def req(ok,msg):
    if not ok: raise ValueError(msg)

def load(root):
    d,pred,old,_,paths,hashes=audit.load(root)
    y=d.label.eq('drone').to_numpy(); f=d.outer_fold.to_numpy(); g=d.group.to_numpy()
    blocks=[]; keys=[]
    for fam,(rel,key) in ARCHIVES.items():
        p=root/'results'/rel; paths['bank_'+fam]=p;hashes['bank_'+fam]=audit.digest(p)
        with np.load(p,allow_pickle=False) as a:
            names=list(a[key].astype(str)); ids=[audit.base(v) for v in a['filename'].astype(str)]; x=a['scores']
        want=[audit.base(v) for v in d.filename];req(len(ids)==len(want)==len(set(ids))==len(set(want)) and set(ids)==set(want),f'{fam}: ID mismatch')
        req(len(names)==len(set(names)),f'{fam}: duplicate names')
        if x.shape==(len(ids),len(names)): pass
        elif x.shape==(len(names),len(ids)): x=x.T
        else: raise ValueError(f'{fam}: shape mismatch {x.shape}')
        ix={v:i for i,v in enumerate(ids)};blocks.append(x[[ix[v] for v in want]].astype(float));keys.extend((fam,n) for n in names)
    for fam,p,cols,align in [('original',paths['train'],ORIGINAL,audit.KEYS[:3]),('prep',paths['prep'],PREP,audit.KEYS)]:
        df=audit.aligned(d,pd.read_csv(p),align);req(set(cols)<=set(df),f'Missing {fam} columns: {set(cols)-set(df)}');blocks.append(df[cols].to_numpy(float));keys.extend((fam,n) for n in cols)
    X=np.column_stack(blocks);req(np.isfinite(X).all(),'Nonfinite feature archive; investigate rather than impute silently');req(len(keys)==len(set(keys)),'Duplicate feature keys')
    anchors=[keys.index(k) for k in ANCHORS];np.testing.assert_allclose(X[:,anchors],old,rtol=0,atol=0)
    print('Expanded archive alignment and five-feature parity: PASS')
    return d,X,keys,anchors,y,g,f,pred,paths,hashes

def weights(y,g,kind):
    if kind=='balanced':return np.where(y,.5/y.sum(),.5/(~y).sum())
    a=np.zeros(len(y));
    for c in (False,True):
        groups=np.unique(g[y==c]);
        for k in groups:
            ix=g==k;a[ix]=.5/(len(groups)*ix.sum())
    return a

def fit(X,y,g,cols,lam,w,sc):
    R=X[:,cols];mu=R.mean(0) if sc=='standard' else np.median(R,0);sd=R.std(0)
    scale=sd if sc=='standard' else np.percentile(R,75,axis=0)-np.percentile(R,25,axis=0)
    scale=np.where(scale>1e-12,scale,sd);scale=np.where(scale>1e-12,scale,1.)
    Z=(R-mu)/scale;a=weights(y,g,w)
    def loss(t):
        z=Z@t[:-1]+t[-1];r=a*(expit(z)-y)
        return float(np.sum(a*np.logaddexp(0,np.where(y,-z,z)))+.5*lam*(t[:-1]@t[:-1])),np.r_[Z.T@r+lam*t[:-1],r.sum()]
    opt=minimize(loss,np.zeros(len(cols)+1),jac=True,method='L-BFGS-B',options=dict(maxiter=2000,gtol=1e-10,ftol=1e-13,maxls=50))
    if not opt.success:
        opt=minimize(loss,opt.x,jac=True,method='BFGS',options={'maxiter':2000,'gtol':1e-8})
    req(np.isfinite(opt.x).all() and (opt.success or np.max(np.abs(opt.jac))<1e-7),f'Fit failed: {opt.message}')
    return dict(cols=list(map(int,cols)),center=mu.tolist(),scale=scale.tolist(),weights=opt.x[:-1].tolist(),bias=float(opt.x[-1]))

def score(X,m):return ((X[:,m['cols']]-m['center'])/m['scale'])@np.array(m['weights'])+m['bias']

def threshold(s,y,lim):
    bg=np.sort(s[~y])[::-1];return float(bg[int(np.floor(lim*len(bg)+1e-10))])

def rank_features(X,y,g,anchors,mode,n):
    """Only fitting rows accepted. Weighted, clipped correlation + redundancy filter.
    Residual is from an apparent fitting-only anchor fit; never historical OOF decisions.
    """
    a=weights(y,g,'group_balanced');mu=np.average(X,axis=0,weights=a);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=a));valid=sd>1e-12
    Z=np.clip((X-mu)/np.where(valid,sd,1.),-6,6);Z-=np.average(Z,axis=0,weights=a)
    norm=np.sqrt(np.sum(a[:,None]*Z**2,axis=0));valid &= norm>1e-12
    Z*=np.sqrt(a)[:,None]/np.where(valid,norm,1.)
    target=y.astype(float)
    chosen=[]
    if mode=='anchored_residual':
        chosen=list(anchors);m=fit(X,y,g,anchors,.01,'group_balanced','standard');target=target-expit(score(X,m))
    target=(target-np.average(target,weights=a))*np.sqrt(a);target/=max(np.linalg.norm(target),1e-12)
    relevance=np.abs(Z.T@target);relevance[~valid]=-np.inf
    redundancy=np.zeros(X.shape[1]);
    for j in chosen: redundancy=np.maximum(redundancy,np.abs(Z.T@Z[:,j]))
    for j in chosen: relevance[j]=-np.inf
    # Greedy: suppress near duplicates then softly penalize remaining correlation.
    while len(chosen)<n:
        v=relevance*(1-.5*redundancy);v[redundancy>=.98]=-np.inf
        j=int(np.argmax(v));req(np.isfinite(v[j]),'Too few nonredundant features for requested budget')
        chosen.append(j);relevance[j]=-np.inf;redundancy=np.maximum(redundancy,np.abs(Z.T@Z[:,j]))
    return chosen

class Engine:
    def __init__(self,X,y,g,f,anchors):self.X=X;self.y=y;self.g=g;self.f=f;self.anchors=anchors;self.cache={};self.ranks={}
    def model(self,allowed,k):
        allowed=tuple(allowed);key=(allowed,k);mask=np.isin(self.f,allowed);mode,n,lam,w,sc=SPECS[k]
        if key not in self.cache:
            if mode=='fixed5':cols=self.anchors
            else:
                rk=(allowed,mode)
                if rk not in self.ranks:self.ranks[rk]=rank_features(self.X[mask],self.y[mask],self.g[mask],self.anchors,mode,max(s[1] for s in SPECS if s[0]==mode))
                cols=self.ranks[rk][:n]
            m=fit(self.X[mask],self.y[mask],self.g[mask],cols,lam,w,sc);s=score(self.X[mask],m);m['thresholds']=[threshold(s,self.y[mask],l) for l in LIMITS];self.cache[key]=m
        return self.cache[key]

def search(e,allowed):
    idx=np.flatnonzero(np.isin(e.f,allowed));Y=e.y[idx];G=e.g[idx];P=np.zeros((len(SPECS),len(LIMITS),len(idx)),bool)
    for held in allowed:
        sub=tuple(v for v in allowed if v!=held);te=e.f==held;loc=e.f[idx]==held
        req(not set(e.g[te])&set(e.g[np.isin(e.f,sub)]),'Group leakage')
        for k in range(len(SPECS)):
            m=e.model(sub,k);s=score(e.X[te],m);P[k][:,loc]=s[None,:]>np.array(m['thresholds'])[:,None]
    rows=[]
    for k,j in itertools.product(range(len(SPECS)),range(len(LIMITS))):
        mode,n,lam,w,sc=SPECS[k];rows.append(dict(k=k,j=j,mode=mode,n=n,lambda_l2=lam,weighting=w,scaler=sc,limit=LIMITS[j],**audit.metrics(Y,P[k,j],G)))
    return rows

def choose(rows,name):
    mode,budget=POLICIES[name]
    if mode=='baseline':return next(r for r in rows if r['k']==0 and r['limit']==.04)
    def eligible(r):return (r['mode']!='fixed5' and r['n']==mode) if isinstance(mode,int) else (r['mode']!='fixed5' if mode=='expanded' else r['mode']==mode)
    def rank(r):
        ok=r['PFA']<=budget+1e-12
        return (ok,0 if ok else -r['PFA'],r['PD'],r['macro_PD'],r['worst_PD'],-r['PFA'],-r['n'],-r['k'],-r['j'])
    return max((r for r in rows if eligible(r)),key=rank)

def run(d,X,keys,anchors,y,g,f,refs,out,show=False):
    out.mkdir(parents=True,exist_ok=True);folds=tuple(sorted(set(f)));req(len(folds)==5,'Need five folds');req(all(len(set(f[g==k]))==1 and len(set(y[g==k]))==1 for k in set(g)),'Invalid groups')
    e=Engine(X,y,g,f,anchors);names=list(POLICIES);dec={k:np.zeros(len(y),bool) for k in names};margin={k:np.zeros(len(y)) for k in names};selections=[];selected=[];inner=[];models={}
    for held in folds:
        allowed=tuple(v for v in folds if v!=held);te=f==held;rows=search(e,allowed);inner.extend(dict(outer_fold=int(held),**r) for r in rows)
        for name in names:
            r=choose(rows,name);m=e.model(allowed,r['k']);t=m['thresholds'][r['j']];s=score(X[te],m);dec[name][te]=s>t;margin[name][te]=s-t
            selections.append(dict(outer_fold=int(held),policy=name,**r,inner_feasible=r['PFA']<=POLICIES[name][1]+1e-12))
            models[f'{name}/{held}']=dict(**m,threshold=t,features=[list(keys[j]) for j in m['cols']])
            for i,j in enumerate(m['cols']):selected.append(dict(outer_fold=int(held),policy=name,position=i+1,family=keys[j][0],feature=keys[j][1],coefficient=m['weights'][i]))
        print(f'Outer fold {held}/5 complete',flush=True)
    allmiss=y&~np.column_stack(list(refs.values())).any(1);shared=y&~refs['DSP Recovery4']&~refs['ML fixed'];base=refs['ML baseline']
    if len(y)==3844: req(int(allmiss.sum())==79 and int(shared.sum())==111,'Historical cohort mismatch');req(np.array_equal(dec['Baseline'],base),'Baseline decision parity failed')
    def row(name,p):return dict(model=name,**audit.metrics(y,p,g),recovered_all79=int((p&allmiss).sum()),recovered_shared111=int((p&shared).sum()),recovered_baseline_FN=int((p&y&~base).sum()),lost_baseline_TP=int((~p&y&base).sum()))
    met=pd.DataFrame([row(k,refs[k]) for k in ('DSP Recovery4','DSP Both5 exploratory','ML fixed','ML baseline')]+[row(k,p) for k,p in dec.items()]);met['feasible']=met.PFA<=.05+1e-12
    gr=pd.DataFrame([dict(group=k,label=d.label[g==k].iloc[0],model=n,rate=float(p[g==k].mean())) for k in np.unique(g) for n,p in {**{k:refs[k] for k in ('DSP Recovery4','ML fixed')},**dec}.items()]);sel=pd.DataFrame(selected);freq=sel.groupby(['policy','family','feature']).size().rename('folds_selected').reset_index().sort_values(['policy','folds_selected'],ascending=[True,False]);families=sel.groupby(['policy','family']).size().unstack(fill_value=0)/5
    for name,df in [('metrics',met),('outer_selections',pd.DataFrame(selections)),('selected_features',sel),('feature_frequency',freq),('inner_search',pd.DataFrame(inner)),('group_rates',gr),('family_counts',families.reset_index()),('outer_decisions',pd.concat([d[audit.KEYS].reset_index(drop=True),pd.DataFrame(dec)],axis=1)),('outer_margins',pd.concat([d[audit.KEYS].reset_index(drop=True),pd.DataFrame(margin)],axis=1)),('cohort_recovery',pd.concat([d[audit.KEYS].reset_index(drop=True),pd.DataFrame(dict(all79=allmiss,shared111=shared)),pd.DataFrame(dec)],axis=1).loc[allmiss|shared])]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'outer_models.json').write_text(json.dumps(models,indent=2),encoding='utf-8')
    print('\nNESTED TRAINING DEVELOPMENT\n'+met.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nMEAN FEATURE FAMILY COUNTS PER FOLD\n'+families.to_string());print('\nPRIMARY Expanded4 selected features\n'+sel[sel.policy=='Expanded4'].to_string(index=False))
    figs=[]
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained');
    for _,r in met.iterrows():ax.scatter(100*r.PFA,100*r.PD);ax.annotate(r.model,(100*r.PFA,100*r.PD),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.axvline(5,ls='--',c='k');ax.set(xlabel='Pooled PFA [%]',ylabel='PD [%]',title='Nested development operating points');figs.append(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained');m=met.set_index('model').loc[[f'Size{n}_4' for n in (5,10,20,40)]];axs[0].plot([5,10,20,40],100*m.PD,'o-',label='Pooled');axs[0].plot([5,10,20,40],100*m.macro_PD,'o-',label='Macro');axs[0].legend();axs[0].set(xlabel='Selected feature count',ylabel='PD [%]');axs[1].plot([5,10,20,40],100*m.PFA,'o-');axs[1].axhline(5,ls='--',c='k');axs[1].set(xlabel='Selected feature count',ylabel='PFA [%]');figs.append(fig)
    fig,ax=plt.subplots(figsize=(13,6),layout='constrained');families.plot.bar(stacked=True,ax=ax);ax.set(ylabel='Mean selected columns per fold',title='Selected feature families');figs.append(fig)
    fig,axs=plt.subplots(2,1,figsize=(15,8),layout='constrained');focus=['DSP Recovery4','ML fixed','Optimized5','Marginal4','Anchored4','Expanded4'];
    for ax,l in zip(axs,['drone','background']):
        z=gr[gr.label.eq(l)&gr.model.isin(focus)].pivot(index='group',columns='model',values='rate').reindex(columns=focus)*100;z.index=[v.replace('drone_interval_','D').replace('background_block_','B') for v in z.index];z.plot.bar(ax=ax);ax.set(ylabel='PD [%]' if l=='drone' else 'PFA [%]');
        if l=='background':ax.axhline(5,ls='--',c='k')
    figs.append(fig)
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained');met.set_index('model')[['recovered_all79','recovered_shared111']].plot.bar(ax=ax);ax.set(ylabel='Recovered clips',title='Historical error cohorts — descriptive only');figs.append(fig)
    for i,fig in enumerate(figs,1):fig.savefig(out/f'{i:02d}_figure.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')
    return dec

def selftest():
    global SPECS
    rng=np.random.default_rng(42);g=np.repeat([f'g{i}' for i in range(20)],20);f=np.repeat(np.tile(np.arange(1,6),4),20);y=np.repeat(np.arange(20)<10,20);X=rng.normal(size=(len(y),60));X[:,0]+=2*y;X[:,5]+=3*y;anchors=list(range(5));keys=[('synthetic',str(j)) for j in range(X.shape[1])]
    tr=f!=1; e=Engine(X,y,g,f,anchors); m=e.model((2,3,4,5),12);X2=X.copy();X2[~tr]+=100; e2=Engine(X2,y,g,f,anchors);assert m==e2.model((2,3,4,5),12)
    assert 5 in rank_features(X[tr],y[tr],g[tr],anchors,'anchored_residual',10);assert threshold(np.array([1.,1.,0.,2.]),np.array([False,False,False,True]),.33)==1
    import tempfile
    d=pd.DataFrame(dict(filename=[str(i) for i in range(len(y))],label=np.where(y,'drone','background'),group=g,outer_fold=f));refs={k:X[:,0]>1 for k in ('DSP Recovery4','DSP Both5 exploratory','ML fixed','ML baseline')}
    orig=SPECS;SPECS=[orig[0]]+[(mode,n,.01,'balanced','standard') for mode in ('marginal','anchored_residual') for n in (5,10,20,40)]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run(d,X,keys,anchors,y,g,f,refs,Path(tmp));assert len(list(Path(tmp).glob('*_figure.png')))==5
    finally:SPECS=orig
    print('Synthetic checks (residual screening, strict ties, held-out isolation, nested pipeline, plots): PASS')

def main():
    p=argparse.ArgumentParser();p.add_argument('--no-show',action='store_true');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:selftest();return
    start=time.perf_counter();d,X,keys,anchors,y,g,f,refs,paths,hashes=load(ROOT);out=ROOT/'results/ml_expanded_feature_bank';out.mkdir(parents=True,exist_ok=True)
    catalog=pd.DataFrame(keys,columns=['family','feature']);catalog.to_csv(out/'feature_catalog.csv',index=False);print(f'{X.shape[1]} raw columns; {len(SPECS)} fit settings x {len(LIMITS)} thresholds = {len(SPECS)*len(LIMITS)} candidates');print(catalog.groupby('family').size().to_string())
    run(d,X,keys,anchors,y,g,f,refs,out,not args.no_show);req(all(audit.digest(paths[k])==v for k,v in hashes.items()),'Input changed');(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2));print(f'Input hashes unchanged. Saved to {out}; elapsed {time.perf_counter()-start:.2f} s. No validation/test/audio access.')
if __name__=='__main__':main()
