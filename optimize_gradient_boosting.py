"""Final bounded GB extension, group-held-out TRAINING ONLY. Run at repo root.
Requires train_gradient_boosting.py, optimize_expanded_feature_bank.py,
optimize_svm_features.py and prior training outputs. No validation/test reads.
"""
import argparse, itertools, json, math, time
from pathlib import Path
import train_gradient_boosting as gb
import train_svm_fusion as base
import train_random_forest_fusion as rf
import optimize_expanded_feature_bank as bank
import optimize_svm_features as sf
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_gradient_boosting_optimization'
req=base.req
# depth, rounds, learning rate, min leaf, subsample, weights, representation
ANCHOR=(2,150,.15,8,1.,'balanced','six')
SPECS=list(dict.fromkeys([ANCHOR,
 (2,150,.05,8,1.,'group_balanced','six'),(2,150,.05,8,1.,'balanced','six'),
 (2,300,.05,8,1.,'balanced','six'),(2,300,.05,8,1.,'group_balanced','six'),
 (3,150,.05,8,1.,'balanced','six'),(3,300,.05,16,1.,'balanced','six'),
 (1,300,.1,8,1.,'balanced','six'),(2,150,.15,24,1.,'balanced','six'),
 (2,300,.05,24,1.,'balanced','six'),(2,300,.05,8,.75,'balanced','six'),
 (2,300,.05,16,.75,'group_balanced','six')]+[
 ANCHOR[:-1]+(r,) for r in ('periodic2','spectral4','drop_flatness','drop_acf','expanded10','expanded14')]+[
 (2,300,.05,16,.75,'balanced',r) for r in ('expanded10','expanded14')]))
# All thresholds use an entirely excluded calibration fold for each component.
# Majority is strict (> half), unanimity requires every component positive.
CAL=[(lim,cap,vote) for lim,cap in ((.01,None),(.02,None),(.03,None),(.04,None),(.05,None),(.02,.06),(.03,.08),(.04,.10)) for vote in ('majority','all')]
CONTROL_CAL=(.04,None,'majority')
POLICIES={'GB_final_pool':('pool',None),'GB_final_robust':('robust',None),'GB_final_six':('robust','six'),'GB_final_expanded':('robust','expanded')}

def info(s,c):
    return dict(zip(('depth','rounds','learning_rate','min_leaf','subsample','weighting','representation','limit','group_cap','vote'),(*s,*c)))

def combine(a,vote):
    a=np.sort(np.asarray(a),axis=0);n=len(a)
    return a[0] if vote=='all' else a[(n-1)//2]

def fit(X,y,g,s):
    d,n,lr,leaf,sub,w,_=s
    e=GradientBoostingClassifier(loss='log_loss',n_estimators=n,learning_rate=lr,max_depth=d,min_samples_leaf=leaf,subsample=sub,random_state=42)
    e.fit(X,y.astype(int),sample_weight=base.weights(y,g,w));req(np.array_equal(e.classes_,[0,1]),'Class order')
    return e

class Engine:
    def __init__(self,X,y,g,f,S,C):
        self.X,self.y,self.g,self.f,self.S,self.C=X,y,g,f,S,C
        self.cache={};self.ranks={}
    def columns(self,allowed,r):
        fixed={'six':(0,1,2,3,4,5),'periodic2':(1,4),'spectral4':(0,2,3,5),'drop_flatness':(0,1,2,3,4),'drop_acf':(0,1,2,3,5)}
        if r in fixed:return fixed[r]
        key=tuple(allowed);tr=np.isin(self.f,allowed)
        if key not in self.ranks:self.ranks[key]=sf.rank(self.X[tr],self.y[tr],self.g[tr],'marginal','linear',maximum=14)
        return self.ranks[key][:int(r.removeprefix('expanded'))]
    def component(self,allowed,s):
        key=(tuple(allowed),s)
        if key not in self.cache:
            tr=np.isin(self.f,allowed);cols=self.columns(allowed,s[-1]);e=fit(self.X[tr][:,cols],self.y[tr],self.g[tr],s)
            v=gb.raw(e,self.X[:,cols]);req(np.isfinite(v).all(),'Invalid scores');self.cache[key]=(v,gb.nodes(e),cols)
        return self.cache[key]
    def evaluate(self,allowed,held,s):
        req(held not in allowed and len(allowed)>=2,'Bad split');te=self.f==held;out=[];nt=[];details=[]
        for k in allowed:
            a=tuple(j for j in allowed if j!=k);tr=np.isin(self.f,a);ca=self.f==k
            req(not (tr&ca).any() and not (tr&te).any() and not (ca&te).any(),'Group leakage')
            v,n,cols=self.component(a,s);nt.append(n)
            t=np.array([rf.calibrate(v[ca],self.y[ca],self.g[ca],(l,b)) for l,b,_ in self.C]);out.append(v[te][None,:]-t[:,None]);details.append((k,cols,t))
        stack=np.stack(out);m=np.stack([combine(stack[:,i,:],c[2]) for i,c in enumerate(self.C)])
        return m,sum(nt),details
    def search(self,allowed):
        ix=np.isin(self.f,allowed);rows=[]
        for s in self.S:
            p=np.zeros((len(self.C),len(self.y)),bool);counts=[]
            for k in allowed:
                m,n,_=self.evaluate(tuple(j for j in allowed if j!=k),k,s);p[:,self.f==k]=m>0;counts.append(n)
            for i,c in enumerate(self.C):rows.append(dict(spec=s,cal=c,nodes=float(np.mean(counts)),**gb.metrics(self.y[ix],p[i,ix],self.g[ix])))
        return rows

def choose(rows,mode,rep):
    pool=[r for r in rows if rep is None or (r['spec'][-1].startswith('expanded') if rep=='expanded' else r['spec'][-1]==rep)]
    req(bool(pool),'No candidates')
    # Prefer safety margin in inner development: 4% pooled, 10% worst-group.
    # Robust policy prioritizes joint feasibility, then violations, then PD.
    def key(r):
        a=r['PFA']<=.04+1e-12;b=r['worst_PFA']<=.10+1e-12
        if mode=='pool':return (a,0 if a else -r['PFA'],r['PD'],r['macro_PD'],-r['PFA'],-r['nodes'])
        return (a and b,-max(0,r['PFA']-.04)-max(0,r['worst_PFA']-.10),r['PD'],r['macro_PD'],-r['PFA'],-r['nodes'])
    return max(pool,key=key)

def run(X,y,g,f,keys,S=SPECS,C=CAL,verbose=True):
    gb.audit_groups(y,g,f);req(np.isfinite(X).all(),'Nonfinite inputs');eng=Engine(X,y,g,f,S,C);folds=tuple(sorted(set(f)))
    fixed={f'Control_{s[-1]}':(s,CONTROL_CAL) for s in S if s[:-1]==ANCHOR[:-1] and CONTROL_CAL in C}
    for rounds in (150,300):
        s=(2,rounds,.05,8,1.,'balanced','six')
        if s in S and CONTROL_CAL in C:fixed[f'Stage_{rounds}']=(s,CONTROL_CAL)
    policies={n:p for n,p in POLICIES.items() if p[1]!='expanded' or any(s[-1].startswith('expanded') for s in S)}
    names=[*policies,*fixed];dec={n:np.zeros(len(y),bool) for n in names};margin={n:np.zeros(len(y)) for n in names};sel=[];features=[];paired=[];search=[];roc=[]
    for held in folds:
        a=tuple(k for k in folds if k!=held);te=f==held;rows=eng.search(a)
        search.extend(dict(outer_fold=int(held),**info(q['spec'],q['cal']),**{k:v for k,v in q.items() if k not in ('spec','cal')}) for q in rows)
        choices={n:(q['spec'],q['cal']) for n,p in policies.items() for q in [choose(rows,*p)]};choices.update(fixed)
        for n,(s,c) in choices.items():
            v,nn,details=eng.evaluate(a,held,s);i=C.index(c);h=v[i];dec[n][te]=h>0;margin[n][te]=h
            sel.append(dict(model=n,outer_fold=int(held),**info(s,c),nodes=nn,components=len(a),thresholds=json.dumps([float(t[i]) for _,_,t in details]),auc=roc_auc_score(y[te],h),pauc=roc_auc_score(y[te],h,max_fpr=.05),**gb.metrics(y[te],h>0,g[te])))
            for k,cols,t in details:
                features.extend(dict(model=n,outer_fold=int(held),calibration_fold=int(k),family=keys[j][0],feature=keys[j][1]) for j in cols)
            if n in policies:
                for vote in ('majority','all'):
                    j=C.index((c[0],c[1],vote));paired.append(dict(model=n,outer_fold=int(held),vote=vote,**gb.metrics(y[te],v[j]>0,g[te])))
            fa,pd_,_=roc_curve(y[te],h);grid=np.linspace(0,.1,101);roc.extend(dict(model=n,outer_fold=int(held),PFA=x,PD=max(pd_[fa<=x+1e-12],default=0)) for x in grid)
        if verbose:print(f'Nested outer fold {held}/5 complete',flush=True)
    return dec,margin,pd.DataFrame(sel),pd.DataFrame(features),pd.DataFrame(paired),pd.DataFrame(search),pd.DataFrame(roc)

def load():
    d,X6,refs,hashes=gb.load();d2,A,keys,anc,y,g,f,_,paths,h=bank.load(ROOT);base.audit.aligned(d,d2);req(d.filename.tolist()==d2.filename.tolist(),'Bank row order mismatch');np.testing.assert_array_equal(A[:,anc],X6[:,:5]);hashes.update({paths[k]:v for k,v in h.items()})
    old=('shape','flatness 80-1000');six=('shape',base.FEATURES[-1]);np.testing.assert_allclose(A[:,keys.index(old)],X6[:,5],rtol=0,atol=1e-8)
    extra=[j for j in range(len(keys)) if j not in anc and keys[j] not in (old,six)];X=np.column_stack([X6,A[:,extra]]);keys=[*bank.ANCHORS,six]+[keys[j] for j in extra];req(len(keys)==len(set(keys)),'Duplicate feature keys')
    p=ROOT/'results/ml_gradient_boosting/outer_decisions.csv';hashes[p]=base.digest(p);prior=base.audit.aligned(d,pd.read_csv(p))
    for n,expected in {'GB_fit_pool':(2925,29),'GB_group_pool':(3106,23),'GB_group_robust':(3081,20)}.items():
        a=base.audit.binary(prior[n]);req((int((a&y).sum()),int((a&~y).sum()))==expected,f'Prior GB mismatch {n}');refs[n]=a
    return d,X,keys,refs,hashes

def plots(m,groups,sel,paired,roc,show):
    import matplotlib.pyplot as plt
    def save(fig,name):fig.tight_layout();fig.savefig(OUT/name,dpi=150)
    focus=['linear_6','rbf_5','rbf_pool4','RF_oob_pool','GB_group_pool','GB_group_robust',*POLICIES];q=m.set_index('model').loc[focus]
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for a,col,cap in zip(ax,['PFA','worst_PFA'],[5,10]):
        for i,(n,r) in enumerate(q.iterrows(),1):a.scatter(100*r[col],100*r.PD,label=f'{i}: {n}');a.annotate(str(i),(100*r[col],100*r.PD),xytext=(4,4+4*(i%3)),textcoords='offset points')
        a.axvline(cap,color='k',ls='--');a.set(xlabel=col+' [%]',ylabel='PD [%]');a.grid(alpha=.2)
    ax[1].legend(fontsize=8);fig.suptitle('Final GB extension — nested development only');save(fig,'01_operating_points.png')
    ctrl=m[m.model.str.startswith('Control_')].set_index('model');fig,ax=plt.subplots(1,2,figsize=(12,4));(ctrl[['PD','worst_PD']]*100).plot.bar(ax=ax[0],rot=25);(ctrl[['PFA','worst_PFA']]*100).plot.bar(ax=ax[1],rot=25);ax[1].axhline(5,color='k',ls='--');ax[1].axhline(10,color='k',ls=':');fig.suptitle('Matched representation controls — same trees and calibration settings');save(fig,'02_representation.png')
    z=gb.aggregate(paired,['model','vote']);fig,ax=plt.subplots(1,2,figsize=(11,4));(z.PD.unstack()*100).plot.bar(ax=ax[0],rot=20);(z.PFA.unstack()*100).plot.bar(ax=ax[1],rot=20);ax[1].axhline(5,color='k',ls='--');fig.suptitle('Matched voting control — identical components and thresholds');save(fig,'03_voting.png')
    fig,ax=plt.subplots(2,1,figsize=(13,7));ns=['rbf_pool4','GB_group_pool',*POLICIES]
    for a,lab in zip(ax,['drone','background']):
        z=groups[(groups.label==lab)&groups.model.isin(ns)].pivot(index='group',columns='model',values='rate')[ns];z.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in z.index];(z*100).plot.bar(ax=a,rot=0);a.set(ylabel='Rate [%]',title=lab);a.legend(fontsize=8)
        if lab=='background':a.axhline(5,color='k',ls='--');a.axhline(10,color='k',ls=':')
    save(fig,'04_groups.png')
    fig,ax=plt.subplots(figsize=(8,5));z=roc[roc.model.isin(POLICIES)].groupby(['model','PFA']).PD.mean().unstack(0);z.index*=100;(z*100).plot(ax=ax);ax.axvline(5,color='k',ls='--');ax.set(xlabel='PFA [%]',ylabel='Mean fold PD [%]',title='Held-out ROC — descriptive only');save(fig,'05_roc.png')
    if show:plt.show()
    else:plt.close('all')

def selftest():
    rng=np.random.default_rng(42);f=np.repeat(np.arange(1,6),40);y=np.tile(np.repeat([False,True],20),5);g=np.array([f'{k}_{int(c)}' for k,c in zip(f,y)]);X=rng.normal(size=(len(y),16))+y[:,None];keys=[('toy',str(i)) for i in range(16)]
    S=[(1,8,.1,2,1.,'balanced','six'),(2,10,.1,2,.75,'balanced','expanded10')];C=CAL
    np.testing.assert_array_equal(combine([[1,-1,1],[1,1,-1],[-1,-1,1],[-1,-1,1]],'majority')>0,[False,False,True]);np.testing.assert_array_equal(combine([[1,0],[1,1]],'all')>0,[True,False])
    e=Engine(X,y,g,f,S,C);m,_,ds=e.evaluate((2,3,4,5),1,S[1]);X2=X.copy();X2[f==1]+=100;_,_,ds2=Engine(X2,y,g,f,S,C).evaluate((2,3,4,5),1,S[1]);
    for (k,c,t),(k2,c2,t2) in zip(ds,ds2):req(k==k2 and c==c2,'Selection leakage');np.testing.assert_array_equal(t,t2)
    d,m,s,ft,p,q,r=run(X,y,g,f,keys,S,C,False);req(len(s)==5*len(d) and len(p)==5*len(d)*2,'Output counts');req(all(np.array_equal(d[n],m[n]>0) for n in d),'Margin parity');print('GB extension checks (strict voting, feature/threshold isolation, nested run): PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--no-show',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning');start=time.perf_counter();d,X,keys,refs,hashes=load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);print(f'{X.shape[1]} aligned raw columns; {len(SPECS)} settings x {len(CAL)} group calibration/voting choices.',flush=True)
    dec,margin,sel,feat,paired,search,roc=run(X,y,g,f,keys);m,groups=gb.summarize(dec,refs,y,g);req(all(base.digest(p)==v for p,v in hashes.items()),'Input changed');OUT.mkdir(parents=True,exist_ok=False)
    for n,z in [('metrics',m),('group_rates',groups),('outer_selections',sel),('selected_features',feat),('matched_voting',paired),('inner_search',search),('roc',roc)]:z.to_csv(OUT/(n+'.csv'),index=False)
    d[base.audit.KEYS].assign(**dec).to_csv(OUT/'outer_decisions.csv',index=False);d[base.audit.KEYS].assign(**margin).to_csv(OUT/'outer_margins.csv',index=False)
    (OUT/'provenance.json').write_text(json.dumps(dict(sklearn_version=base.sklearn.__version__,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in hashes.items()},script_sha256=base.digest(Path(__file__)),validation_access=False,test_access=False,post_test_exploratory=True,full_deployment_fit=False),indent=2),encoding='utf-8')
    focus=['linear_6','rbf_5','rbf_pool4','RF_oob_pool','GB_group_pool','GB_group_robust',*POLICIES];fields=['model','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','pooled_ok','worst_ok'];print('\nNESTED DEVELOPMENT (exploratory)\n'+m[m.model.isin(focus)][fields].round(4).to_string(index=False));print('\nMATCHED REPRESENTATION\n'+m[m.model.str.startswith('Control_')][fields].round(4).to_string(index=False));print('\nMATCHED BOOSTING ROUNDS\n'+m[m.model.str.startswith('Stage_')][fields].round(4).to_string(index=False));print('\nMATCHED VOTING\n'+gb.aggregate(paired,['model','vote'])[['PD','PFA','FN','FP']].round(4).to_string());print('\nSELECTED SETTINGS\n'+sel[sel.model.isin(POLICIES)][['model','outer_fold','depth','rounds','learning_rate','min_leaf','subsample','weighting','representation','limit','group_cap','vote']].to_string(index=False));print('\nPAIRED VS RBF POOL4\n'+m[m.model.isin(POLICIES)][['model','recovered_FN','lost_TP','new_FP','removed_FP']].to_string(index=False));print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.2f} s. No validation/test audio or features read. No final fit.');plots(m,groups,sel,paired,roc,not a.no_show)

if __name__=='__main__':main()
