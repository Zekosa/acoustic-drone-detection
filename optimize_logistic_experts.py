"""Phase 6.1g: specialized logistic experts, nested training-only selection.
Run in project root: python optimize_logistic_experts.py [--no-show] [--self-test]
Requires previous optimize_monotonic_logistic.py and its dependencies.
No validation/test scores or audio. Learned gates are trained on local cross-fitted
expert scores, then experts are refitted on the fitting folds. Calibration uses
refitted fitting-background scores (same convention as previous experiments).
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, itertools, json, time, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
import optimize_monotonic_logistic as mono
base=mono.base; prev=mono.prev; gc=mono.gc; req=mono.req
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_logistic_experts'
PAIRS={'compact_global':((1,4),(0,1,2,3,4)),
       'acf_other4':((4,),(0,1,2,3)),
       'compact_spectral':((1,4),(0,2,3))}
SINGLES={'single2':(1,4),'single4':(1,2,3,4),'single5':tuple(range(5)), 'bounded_mono4':(1,2,3,4)}
RULES=[('mean',v) for v in (.25,.5,.75)]+[('max',0),('min',0)]
RULES += [(f'{kind}_{direction}',q) for kind in ('hard','soft') for direction in ('low','high') for q in (.25,.5,.75)]
RULES += [(f'learned_{inputs}',lam) for inputs in ('AH','all') for lam in (.01,.1)]
HP=list(itertools.product((.001,.01),('balanced','group_balanced'),('standard','robust')))
FITS=[(name,lam,w,sc,'single',0) for name in SINGLES for lam,w,sc in HP]
FITS += [(name,lam,w,sc,rule,param) for name in PAIRS for lam,w,sc in HP for rule,param in RULES]
CAL=tuple((r,l) for r in ('pooled','upper_quartile','max_group10') for l in (.02,.03,.04,.05))
CAL_IDX=[gc.CAL.index(c) for c in CAL]
BASE_SPEC=('single5',.01,'balanced','standard','single',0)
# selector: eligible family, inner pooled cap, optional worst group cap, objective
POLICIES={'Baseline':('baseline',.04,None,'PD'),
 'Single2':('single2',.04,None,'PD'),'Single4':('single4',.04,None,'PD'),
 'Single5':('single5',.04,None,'PD'),'Bounded_mono4':('bounded_mono4',.04,None,'PD'),
 'Fixed_fusion':('fixed',.04,None,'PD'),'Hard_routing':('hard',.04,None,'PD'),
 'Soft_routing':('soft',.04,None,'PD'),'Learned_gate':('learned',.04,None,'PD'),
 'Any_experts4':('experts',.04,None,'PD'),'Any_experts3':('experts',.03,None,'PD'),
 'Experts_robust4':('experts',.04,.10,'PD'),'Experts_macro4':('experts',.04,.10,'macro_PD')}
PRIMARY='Any_experts4'

def expert_fit(X,y,g,folds,allowed,cols,lam,w,sc,cache,bounded=False):
    key=(tuple(allowed),tuple(cols),lam,w,sc,bounded)
    if key not in cache:
        tr=np.isin(folds,allowed)
        if bounded: cache[key]=mono.fit(X[tr],y[tr],g[tr],(lam,w,sc,cols,'bounded_interaction','mono'))
        else: cache[key]=prev.fit(X[tr],y[tr],g[tr],(lam,w,sc,cols))
    return cache[key]

def expert_score(X,m):
    return mono.score(X,m) if 'family' in m else prev.score(X,m)

def expert_prob(X,m):
    return np.clip(expit(expert_score(X,m)),1e-10,1-1e-10)

def gate_loss(theta,Z,p1,p2,y,a,lam):
    h=expit(Z@theta[:-1]+theta[-1]); p=h*p1+(1-h)*p2
    loss=-np.sum(a*(y*np.log(p)+(~y)*np.log1p(-p)))+.5*lam*np.dot(theta[:-1],theta[:-1])
    d=a*(p-y)/(p*(1-p))*(p1-p2)*h*(1-h)
    return float(loss),np.r_[Z.T@d+lam*theta[:-1],d.sum()]

def gate_fit(X,y,g,p1,p2,cols,w,lam):
    R=X[:,cols]; center=R.mean(0); scale=R.std(0); scale=np.where(scale>1e-12,scale,1.)
    Z=(R-center)/scale; a=prev.weights(y,g,w)
    # Mixture loss is generally nonconvex. Three deterministic bias starts.
    opts=[]
    for bias in (0.,-2.,2.):
        init=np.zeros(len(cols)+1);init[-1]=bias
        opt=minimize(gate_loss,init,args=(Z,p1,p2,y,a,lam),jac=True,method='L-BFGS-B',bounds=[(None,None)]*len(cols)+[(-12.,12.)],options={'maxiter':1000,'gtol':1e-8,'ftol':1e-12})
        req(np.isfinite(opt.x).all() and np.isfinite(opt.fun) and opt.success,'Learned gate optimization failed')
        opts.append(opt)
    opt=min(opts,key=lambda o:o.fun)
    return dict(cols=list(cols),center=center.tolist(),scale=scale.tolist(),weights=opt.x[:-1].tolist(),bias=float(opt.x[-1]),lambda_gate=lam,objective=float(opt.fun))

def gate_weight(X,m):
    rule=m['rule'];param=m['parameter']
    if rule=='mean':return np.full(len(X),param)
    if rule.startswith(('hard','soft')):
        # Raw ACF is available at inference. Direction is selected only in inner CV.
        z=(X[:,4]-m['gate_cut'])/m['gate_scale'];h=(z>=0).astype(float) if rule.startswith('hard') else expit(4*z)
        return h if rule.endswith('high') else 1-h
    if rule.startswith('learned'):
        q=m['gate'];Z=(X[:,q['cols']]-np.asarray(q['center']))/np.asarray(q['scale']);return expit(Z@np.asarray(q['weights'])+q['bias'])
    raise ValueError(f'No gate for {rule}')

def score(X,m):
    if m['rule']=='single':return expert_score(X,m['experts'][0])
    p1,p2=[expert_prob(X,e) for e in m['experts']]
    if m['rule']=='max':return np.maximum(p1,p2)
    if m['rule']=='min':return np.minimum(p1,p2)
    h=gate_weight(X,m);return h*p1+(1-h)*p2

class Engine:
    def __init__(self,X,y,g,folds):self.X=X;self.y=y;self.g=g;self.f=folds;self.ec={};self.models={};self.oof={}
    def expert(self,allowed,cols,lam,w,sc,bounded=False):return expert_fit(self.X,self.y,self.g,self.f,allowed,cols,lam,w,sc,self.ec,bounded)
    def gate_oof(self,allowed,name,lam,w,sc):
        key=(allowed,name,lam,w,sc)
        if key not in self.oof:
            tr=np.isin(self.f,allowed);idx=np.flatnonzero(tr);p=np.full((len(idx),2),np.nan)
            for held in allowed:
                sub=tuple(f for f in allowed if f!=held);mask=self.f[idx]==held
                req(bool(sub) and not set(self.g[np.isin(self.f,sub)])&set(self.g[idx[mask]]),'Gate crossfit leakage')
                for j,cols in enumerate(PAIRS[name]):p[mask,j]=expert_prob(self.X[idx[mask]],self.expert(sub,cols,lam,w,sc))
            req(np.isfinite(p).all(),'Incomplete gate crossfit');self.oof[key]=p
        return self.oof[key]
    def model(self,allowed,k):
        allowed=tuple(allowed);key=(allowed,k)
        if key in self.models:return self.models[key]
        name,lam,w,sc,rule,param=FITS[k];tr=np.isin(self.f,allowed)
        cols=(SINGLES[name],) if name in SINGLES else PAIRS[name]
        m=dict(architecture=name,lambda_l2=lam,weighting=w,scaler=sc,rule=rule,parameter=param,experts=[self.expert(allowed,c,lam,w,sc,name=='bounded_mono4') for c in cols])
        if rule.startswith(('hard','soft')):
            A=self.X[tr,4];m.update(gate_cut=float(np.quantile(A,param)),gate_scale=float(max(np.std(A),1e-12)))
        if rule.startswith('learned'):
            p=self.gate_oof(allowed,name,lam,w,sc);c=(1,4) if rule.endswith('AH') else tuple(range(5))
            m['gate']=gate_fit(self.X[tr],self.y[tr],self.g[tr],p[:,0],p[:,1],c,w,param)
        self.models[key]=m;return m

def describe(k,j):
    name,lam,w,sc,rule,param=FITS[k];cal,lim=CAL[j];cols=(SINGLES[name],) if name in SINGLES else PAIRS[name]
    return dict(fit_index=k,cal_index=j,architecture=name,rule=rule,parameter=param,lambda_l2=lam,weighting=w,scaler=sc,raw_features=len(set(sum(cols,()))),calibration=cal,limit=lim)

def thresholds(s,y,g):return gc.thresholds(s,y,g)[CAL_IDX]

def search(e,allowed,verbose=False):
    X,y,g,f=e.X,e.y,e.g,e.f;groups=np.unique(g[np.isin(f,allowed)]);n=np.array([(g==v).sum() for v in groups]);drone=np.array([y[g==v][0] for v in groups]);F=len(FITS);C=len(CAL);counts=np.zeros((F,C,len(groups)),np.int32)
    for held in allowed:
        sub=tuple(v for v in allowed if v!=held);tr=np.isin(f,sub);te=f==held
        req(not set(g[tr])&set(g[te]),'Search group leakage')
        gl=[(i,g[te]==v) for i,v in enumerate(groups) if np.any(g[te]==v)]
        for k in range(F):
            m=e.model(sub,k);s=score(X[te],m);t=thresholds(score(X[tr],m),y[tr],g[tr])
            for i,ix in gl:
                ss=np.sort(s[ix]);counts[k,:,i]=len(ss)-np.searchsorted(ss,t,side='right')
        if verbose:print(f'  inner held fold {held}, fitting folds {sub}: complete',flush=True)
    tp=counts[:,:,drone].sum(2);fp=counts[:,:,~drone].sum(2);rates=counts/n[None,None,:];dp=rates[:,:,drone];bp=rates[:,:,~drone]
    pdv=tp/n[drone].sum();pfa=fp/n[~drone].sum();macro=dp.mean(2);worst=dp.min(2);maxbg=bp.max(2)
    return [dict(**describe(k,j),PD=float(pdv[k,j]),PFA=float(pfa[k,j]),macro_PD=float(macro[k,j]),worst_PD=float(worst[k,j]),worst_PFA=float(maxbg[k,j]),TP=int(tp[k,j]),FP=int(fp[k,j])) for k in range(F) for j in range(C)]

def feasible(r,name):
    _,budget,cap,_=POLICIES[name];return r['PFA']<=budget+1e-12 and (cap is None or r['worst_PFA']<=cap+1e-12)

def choose(rows,name):
    typ,budget,cap,obj=POLICIES[name]
    if typ=='baseline':return next(r for r in rows if FITS[r['fit_index']]==BASE_SPEC and CAL[r['cal_index']]==('pooled',.04))
    def eligible(r):
        if typ in SINGLES:return r['architecture']==typ
        if r['architecture'] not in PAIRS:return False
        return typ=='experts' or (typ=='fixed' and r['rule'] in ('mean','max','min')) or r['rule'].startswith(typ+'_')
    def key(r):
        a=max(0.,r['PFA']/budget-1);b=0. if cap is None else max(0.,r['worst_PFA']/cap-1)
        return (feasible(r,name),-max(a,b),-(a+b),r[obj],r['PD'],r['macro_PD'],r['worst_PD'],-r['PFA'],-r['worst_PFA'],-r['raw_features'],-r['fit_index'],-r['cal_index'])
    return max((r for r in rows if eligible(r)),key=key)

def calibrate(e,allowed,r):
    tr=np.isin(e.f,allowed);m=dict(e.model(allowed,r['fit_index']));s=score(e.X[tr],m);j=r['cal_index'];t=thresholds(s,e.y[tr],e.g[tr])[j];cal,lim=CAL[j];stats=gc.metrics(e.y[tr],s>t,e.g[tr]);req(stats['PFA']<=lim+1e-12,'Calibration mismatch')
    if cal=='max_group10':req(stats['worst_PFA']<=.10+1e-12,'Group cap failed')
    m.update(threshold=float(t),calibration=cal,calibration_limit=lim,decision='score > threshold',reference_model_sha256=base.MODEL_HASH);return m,stats

def pair_counts(y,ref,p):
    return dict(recovered_FN=int((~ref&p&y).sum()),lost_TP=int((ref&~p&y).sum()),new_FP=int((~ref&p&~y).sum()),removed_FP=int((ref&~p&~y).sum()))

def run(X,y,g,folds,d,out,show=False,verbose=True):
    af=tuple(sorted(set(folds)));req(len(af)==5,'Need five folds');req(all(len(set(folds[g==v]))==1 and len(set(y[g==v]))==1 for v in set(g)),'Invalid groups');req(all(y[folds==f].any() and (~y[folds==f]).any() for f in af),'Each fold needs both classes')
    e=Engine(X,y,g,folds);names=list(POLICIES);dec={k:np.zeros(len(y),bool) for k in names};margins={k:np.zeros(len(y)) for k in names};gate={k:np.full(len(y),np.nan) for k in names};selection=[];inner=[];foldmodels={k:{} for k in names};oracles=[]
    for held in af:
        allowed=tuple(f for f in af if f!=held);te=folds==held;rows=search(e,allowed,verbose);inner.extend(dict(outer_fold=int(held),**r) for r in rows)
        for name in names:
            r=choose(rows,name);m,cal=calibrate(e,allowed,r);s=score(X[te],m);p=s>m['threshold'];dec[name][te]=p;margins[name][te]=s-m['threshold'];foldmodels[name][str(int(held))]=m
            if m['rule'] not in ('single','max','min'):gate[name][te]=gate_weight(X[te],m)
            selection.append(dict(method=name,outer_fold=int(held),**describe(r['fit_index'],r['cal_index']),inner_PD=r['PD'],inner_PFA=r['PFA'],inner_worst_PFA=r['worst_PFA'],inner_feasible=feasible(r,name),fit_PFA=cal['PFA'],fit_worst_PFA=cal['worst_PFA'],**gc.metrics(y[te],p,g[te])))
            if name==PRIMARY:
                # Separate expert decisions with their own pooled 4% training calibration.
                tr=np.isin(folds,allowed);pe=[]
                for ex in m['experts']:
                    t=base.threshold(expert_score(X[tr],ex),y[tr],.04);pe.append(expert_score(X[te],ex)>t)
                for i,(a,b,yy) in enumerate(zip(pe[0],pe[1],y[te])):oracles.append(dict(filename=d.loc[np.flatnonzero(te)[i],'filename'],group=g[te][i],label='drone' if yy else 'background',expert1=bool(a),expert2=bool(b),either=bool(a or b),both=bool(a and b)))
        if verbose:print(f'Outer fold {held}/5 complete',flush=True)
    rows=search(e,af,verbose);models={};full=[]
    for name in names:
        r=choose(rows,name);m,cal=calibrate(e,af,r);models[name]=m;full.append(dict(method=name,**describe(r['fit_index'],r['cal_index']),CV_PD=r['PD'],CV_PFA=r['PFA'],CV_worst_PFA=r['worst_PFA'],CV_feasible=feasible(r,name),**cal))
    summary=pd.DataFrame([dict(method=k,**gc.metrics(y,p,g)) for k,p in dec.items()]);summary['pooled_feasible']=summary.PFA<=.05+1e-12;summary['robust_feasible']=summary.pooled_feasible&(summary.worst_PFA<=.10+1e-12)
    groups=pd.DataFrame([dict(group=v,label='drone' if y[g==v][0] else 'background',clips=int((g==v).sum()),**{k:float(p[g==v].mean()) for k,p in dec.items()}) for v in sorted(set(g))]);paired=pd.DataFrame([dict(reference=ref,method=k,**pair_counts(y,dec[ref],p)) for ref in ('Baseline','Single2','Single5','Bounded_mono4') for k,p in dec.items()]);selection=pd.DataFrame(selection);full=pd.DataFrame(full);oracles=pd.DataFrame(oracles)
    oracle_y=oracles.label.eq('drone').to_numpy();complement=pd.DataFrame([dict(rule=k,**gc.metrics(oracle_y,oracles[k].to_numpy(bool),oracles.group.to_numpy())) for k in ('expert1','expert2','either','both')])
    out.mkdir(parents=True,exist_ok=False)
    for name,df in [('nested_metrics',summary),('outer_selection',selection),('inner_search',pd.DataFrame(inner)),('full_training_cv_search',pd.DataFrame(rows)),('full_training_selected',full),('paired_changes',paired),('group_rates',groups),('primary_expert_decisions',oracles),('primary_expert_complementarity',complement)]:df.to_csv(out/f'{name}.csv',index=False)
    keys=d[['filename','label','group','outer_fold']];keys.assign(**dec).to_csv(out/'outer_decisions.csv',index=False);keys.assign(**margins).to_csv(out/'outer_margins.csv',index=False);keys.assign(**gate).to_csv(out/'outer_gate_weights.csv',index=False)
    for name,m in models.items():(out/f'{name}.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8')
    (out/'outer_models.json').write_text(json.dumps(foldmodels,indent=2,allow_nan=False),encoding='utf-8')
    cols=['method','PD','PFA','BA','macro_PD','worst_PD','worst_PFA','TP','FP','pooled_feasible','robust_feasible']
    print('\nNESTED TRAINING-DEVELOPMENT (not independent)\n',summary[cols].round(4).to_string(index=False));print('\nPAIRED CHANGES VS BASELINE\n',paired[paired.reference=='Baseline'].to_string(index=False));print('\nPRIMARY OUTER SETTINGS\n',selection[selection.method==PRIMARY].round(4).to_string(index=False));print('\nFULL-TRAINING FITS (apparent)\n',full.round(4).to_string(index=False));print('\nPRIMARY EXPERT COMPLEMENTARITY (individual pooled 4% thresholds; descriptive)\n',complement.round(4).to_string(index=False));print('\nGROUP RATES\n',groups.round(4).to_string(index=False))
    figures(summary,groups,paired,oracles,gate,y,g,out,show);return summary,models,dec

def figures(s,g,p,o,gate,y,groups,out,show):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(15,6))
    for a,col,cap in zip(ax,('PFA','worst_PFA'),(5,10)):
        for i,r in s.iterrows():a.scatter(r[col]*100,r.PD*100);a.annotate(r.method,(r[col]*100,r.PD*100),xytext=(4,3),textcoords='offset points',fontsize=8)
        a.axvline(cap,ls='--',color='black');a.set(xlabel=col+' [%]',ylabel='PD [%]');a.grid(alpha=.2);a.margins(.18)
    fig.suptitle('Specialized logistic fusion — nested development');fig.tight_layout();fig.savefig(out/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(14,9));names=['Baseline','Single2','Single5','Bounded_mono4','Fixed_fusion','Hard_routing','Soft_routing','Learned_gate','Any_experts4'];z=s.set_index('method');x=np.arange(len(names))
    for a,cols in zip(ax,[('PD','macro_PD','worst_PD'),('PFA','worst_PFA')]):
        for i,c in enumerate(cols):a.bar(x+(i-(len(cols)-1)/2)*.24,100*z.loc[names,c],width=.24,label=c)
        a.set_xticks(x,names,rotation=20);a.set_ylabel('Rate [%]');a.legend();a.grid(axis='y',alpha=.2)
    ax[1].axhline(5,ls='--',color='black');ax[1].axhline(10,ls=':',color='black');fig.tight_layout();fig.savefig(out/'02_metrics.png',dpi=150)
    names=['Baseline','Single2','Single5','Bounded_mono4','Any_experts4','Experts_robust4'];fig,ax=plt.subplots(2,1,figsize=(16,8))
    for a,label in zip(ax,['drone','background']):
        z=g[g.label==label];x=np.arange(len(z))
        for i,k in enumerate(names):a.bar(x+(i-2.5)*.13,100*z[k],width=.13,label=k)
        a.set_xticks(x,[v.replace('drone_interval_','D').replace('background_block_','B') for v in z.group],rotation=20);a.set_ylabel('PD [%]' if label=='drone' else 'PFA [%]');a.legend(ncol=3,fontsize=8)
        if label=='background':a.axhline(5,ls='--',color='black');a.axhline(10,ls=':',color='black')
    fig.tight_layout();fig.savefig(out/'03_groups.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(14,7));z=p[(p.reference=='Baseline')&(p.method!='Baseline')];x=np.arange(len(z))
    for a,cols in zip(ax,[('recovered_FN','lost_TP'),('removed_FP','new_FP')]):
        for i,c in enumerate(cols):a.barh(x+(i-.5)*.33,z[c],height=.33,label=c)
        a.set_yticks(x,z.method);a.invert_yaxis();a.legend();a.set_xlabel('Clips')
    fig.suptitle('Paired changes relative to baseline');fig.tight_layout();fig.savefig(out/'04_paired.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(13,5));labels=['Both positive','Expert 1 only','Expert 2 only','Neither positive']
    for a,label in zip(ax,['drone','background']):
        z=o[o.label==label];u=z.expert1.to_numpy(bool);v=z.expert2.to_numpy(bool);counts=[(u&v).sum(),(u&~v).sum(),(~u&v).sum(),(~u&~v).sum()];a.bar(labels,counts);a.tick_params(axis='x',rotation=20);a.set(title=label,xlabel='Individual expert decisions',ylabel='Clips')
    fig.suptitle('Primary selected expert pair — separate 4% pooled thresholds (descriptive)');fig.tight_layout();fig.savefig(out/'05_complementarity.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(15,6));names=['Hard_routing','Soft_routing','Learned_gate'];
    for a,label in zip(ax,['drone','background']):
        z=g[g.label==label];x=np.arange(len(z))
        for i,k in enumerate(names):a.bar(x+(i-1)*.25,[np.nanmean(gate[k][groups==v]) for v in z.group],width=.25,label=k)
        a.set_xticks(x,[v.replace('drone_interval_','D').replace('background_block_','B') for v in z.group],rotation=20);a.set_ylim(0,1);a.set_ylabel('Mean expert 1 weight');a.legend();a.set_title(label)
    fig.suptitle('Held-out gating behavior (expert identities may vary by fold)');fig.tight_layout();fig.savefig(out/'06_gate_weights.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def self_test():
    mono.self_test();rng=np.random.default_rng(42);n=120;f=np.repeat(np.arange(1,6),24);y=np.tile(np.repeat([False,True],12),5);g=np.array([f'{v}_{int(c)}' for v,c in zip(f,y)]);X=rng.normal(size=(n,5))+y[:,None];p1=np.clip(rng.random(n),.01,.99);p2=np.clip(rng.random(n),.01,.99);Z=X[:,:2];a=prev.weights(y,g,'balanced');theta=np.array([.2,-.4,.1]);loss,grad=gate_loss(theta,Z,p1,p2,y,a,.01);eye=np.eye(3)*1e-6;num=np.array([(gate_loss(theta+t,Z,p1,p2,y,a,.01)[0]-gate_loss(theta-t,Z,p1,p2,y,a,.01)[0])/2e-6 for t in eye]);req(np.allclose(grad,num,atol=1e-7),'Gate gradient mismatch')
    e=Engine(X,y,g,f);allowed=(1,2,3);T=X.copy();T[f>=4]+=1000;other=Engine(T,y,g,f)
    for rule,param in RULES:
        k=FITS.index(('compact_global',.01,'balanced','standard',rule,param));m=e.model(allowed,k);m2=other.model(allowed,k);req(m==m2,'Outer holdout affected gate');s=score(X,m);req(np.array_equal(s,score(X,json.loads(json.dumps(m)))),'Serialization mismatch');req(np.all((s>=0)&(s<=1)),'Mixture outside range');
        if rule not in ('max','min'):req(np.all((gate_weight(X,m)>=0)&(gate_weight(X,m)<=1)),'Gate range')
    # Known conditional complementarity: learn to select expert 1 in positive routing region.
    Q=np.zeros((200,5));Q[:,4]=np.tile([-1.,1.],100);Y=np.repeat([False,True],100);good=np.where(Y,.95,.05);bad=1-good;P=np.where(Q[:,4]>0,good,bad);R=1-P;M=gate_fit(Q,Y,np.where(Y,'d','b'),P,R,(4,),'balanced',.01);req(M['weights'][0]>1,'Gate did not learn synthetic routing')
    print('Expert tests (gate gradient, learned routing, range, serialization, holdout isolation): PASS')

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
    d,X=base.load_train(cfg,model,ev,audit,fusion);d=d.reset_index(drop=True);y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();folds=d.outer_fold.to_numpy(int)
    dsp=final.runtime_functions()['predict'](dict(zip(base.FEATURES,X.T)),model);req((int((dsp&y).sum()),int((dsp&~y).sum()))==(3019,31),'DSP training parity failed')
    print(f'Training parity: PASS. {len(FITS)} fit/architecture settings x {len(CAL)} thresholds = {len(FITS)*len(CAL)} candidates.',flush=True)
    summary,models,dec=run(X,y,g,folds,d,OUT,not a.no_show);r=summary[summary.method=='Baseline'].iloc[0];req((int(r.TP),int(r.FP))==(2978,35),'Baseline parity failed')
    ev.extraction.verify_hashes(cfg);req(base.digest(mp)==base.MODEL_HASH,'Reference changed')
    (OUT/'provenance.json').write_text(json.dumps(dict(training_only=True,validation_scores_accessed=False,test_scores_accessed=False,primary=PRIMARY,policies=POLICIES,calibrations=CAL,candidates=len(FITS)*len(CAL),model_hashes={k:base.digest(OUT/f'{k}.json') for k in models},reference_model_sha256=base.MODEL_HASH,note='Learned gates use cross-fitted expert scores within fitting folds; experts refit before threshold calibration. No source identity at inference. Repeated development folds, not independent. Full-training fits are candidates only.'),indent=2),encoding='utf-8')
    print('Baseline outer counts and frozen inputs: PASS');print('Saved:',OUT,'Elapsed:',round(time.perf_counter()-start,2),'s');print('No validation/test scores or audio read. Reference unchanged.')
if __name__=='__main__':main()
