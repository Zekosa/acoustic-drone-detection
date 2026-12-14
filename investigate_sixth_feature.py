"""Phase 6.1k: audit and compact representation refinement, training only.
Requires previous expanded/refined scripts and saved results. No audio or holdout reads.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, itertools, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import refine_expanded_feature_bank as r
import optimize_expanded_feature_bank as p
import compare_dsp_ml_residuals as a
ROOT=Path(__file__).resolve().parent
LIMITS=(.02,.03,.04,.05)
SPECS=[('fixed',5,l,al) for l,al in itertools.product((.001,.01,.1),(0.,.5,1.))]+[(m,n,l,al) for m,n,l,al in itertools.product(('anchor','family','iterative'),(6,7,8,9),(.001,.01,.1),(0.,.5,1.))]
POLICIES={f'Compact{n}':(n,.04,'pooled') for n in range(5,10)}
POLICIES.update({'CompactAny4':(None,.04,'pooled'),'CompactRobust4':(None,.04,'robust')})

def req(ok,msg):
    if not ok: raise ValueError(msg)

def load_saved(root,d,X,keys,y,g,f,paths,hashes):
    bank={}; models={}; sels={}; feature_rows=[]
    for tag,folder in [('old','ml_expanded_feature_bank'),('new','ml_refined_feature_bank')]:
        base=root/'results'/folder
        for fn in ('outer_decisions.csv','outer_margins.csv','outer_models.json','outer_selections.csv'):
            path=base/fn; key=tag+'/'+fn; paths[key]=path; hashes[key]=a.digest(path)
        ds=a.aligned(d,pd.read_csv(base/'outer_decisions.csv')); ms=a.aligned(d,pd.read_csv(base/'outer_margins.csv'))
        md=json.loads((base/'outer_models.json').read_text(encoding='utf-8')); sel=pd.read_csv(base/'outer_selections.csv')
        for name in [c for c in ds if c not in a.KEYS]:
            uid=tag+'/'+name; dec=a.binary(ds[name]); margin=ms[name].to_numpy(float)
            req(np.array_equal(dec,margin>0),uid+' margin mismatch'); bank[uid]=dec
            for fold in sorted(set(f)):
                te=f==fold; model=md[f'{name}/{fold}']; req([list(keys[j]) for j in model['cols']]==model['features'],uid+' feature mismatch')
                np.testing.assert_allclose(p.score(X[te],model)-model['threshold'],margin[te],rtol=1e-8,atol=1e-8)
                req(np.array_equal(p.score(X[te],model)>model['threshold'],dec[te]),uid+' decision mismatch')
                models[uid,int(fold)]=model
                q=sel[(sel.policy==name)&(sel.outer_fold==fold)];req(len(q)==1,uid+' selection mismatch');sels[uid,int(fold)]=q.iloc[0].to_dict()
                for j,w in zip(model['cols'],model['weights']):feature_rows.append(dict(model=uid,fold=fold,family=keys[j][0],feature=keys[j][1],coefficient=w,active=abs(w)>1e-8))
    expected={'old/Expanded5':(3032,27),'old/Size10_4':(3032,28),'old/Size20_4':(2842,33),'new/Size6_4':(3086,30),'new/Size10_4':(3052,31),'new/Size20_4':(2859,28),'new/L1_4':(3068,24),'new/Elastic4':(3062,26),'new/Iterative4':(3049,21)}
    for name,pair in expected.items():
        m=a.metrics(y,bank[name],g); req((m['TP'],m['FP'])==pair,name+' count mismatch')
    print('Namespaced saved models, scores and counts: PASS',flush=True)
    return bank,models,sels,pd.DataFrame(feature_rows)

class Engine:
    def __init__(self,X,y,g,f,keys,anchors):self.X=X;self.y=y;self.g=g;self.f=f;self.keys=keys;self.anchors=anchors;self.cache={};self.ranks={}
    def get(self,allowed,k):
        allowed=tuple(allowed);key=(allowed,k);mode,n,l,alpha=SPECS[k]; mask=np.isin(self.f,allowed)
        if key not in self.cache:
            if mode=='fixed':cols=self.anchors
            else:
                rk=(allowed,mode)
                if rk not in self.ranks:self.ranks[rk]=r.rank_new(self.X[mask],self.y[mask],self.g[mask],self.anchors,self.keys,mode,max(s[1] for s in SPECS if s[0]==mode))
                cols=self.ranks[rk][:n]
            m=r.fit(self.X[mask],self.y[mask],self.g[mask],cols,l,alpha); s=p.score(self.X[mask],m);m['thresholds']=[p.threshold(s,self.y[mask],q) for q in LIMITS];self.cache[key]=m
        return self.cache[key]
    def search(self,allowed):
        ix=np.flatnonzero(np.isin(self.f,allowed));Y=self.y[ix];G=self.g[ix];P=np.zeros((len(SPECS),len(LIMITS),len(ix)),bool)
        for held in allowed:
            sub=tuple(v for v in allowed if v!=held);te=self.f==held;loc=self.f[ix]==held
            req(not set(self.g[te])&set(self.g[np.isin(self.f,sub)]),'Group leakage')
            for k in range(len(SPECS)):
                m=self.get(sub,k);P[k][:,loc]=p.score(self.X[te],m)[None,:]>np.array(m['thresholds'])[:,None]
        return [dict(k=k,j=j,mode=mode,n=n,lambda_=l,alpha=alpha,limit=LIMITS[j],**a.metrics(Y,P[k,j],G)) for k,(mode,n,l,alpha) in enumerate(SPECS) for j in range(len(LIMITS))]

def choose(rows,policy):
    n,budget,obj=POLICIES[policy]
    def rank(q):
        ok=q['PFA']<=budget+1e-12; lead=(ok,0 if ok else -q['PFA'])
        if obj=='robust':lead+=(q['worst_PFA']<=.10+1e-12,-max(0,q['worst_PFA']-.10),min(q['PD'],q['macro_PD']),q['worst_PD'])
        return lead+(q['PD'],q['macro_PD'],q['worst_PD'],-q['PFA'],-q['n'],-q['k'],-q['j'])
    return max((q for q in rows if n is None or q['n']==n),key=rank)

def compact(d,X,keys,anchors,y,g,f,bank,models,sels):
    folds=tuple(sorted(set(f)));e=Engine(X,y,g,f,keys,anchors); names=list(POLICIES)+['Matched5_drop_sixth','Matched6_refit']; out={n:np.zeros(len(y),bool) for n in names}; margins={n:np.zeros(len(y)) for n in names};rows=[]; fitted={}; extras=[]
    for held in folds:
        allowed=tuple(v for v in folds if v!=held);tr=f!=held;te=~tr; search=e.search(allowed)
        old=models['new/Size6_4',held];sel=sels['new/Size6_4',held]; ex=set(old['cols'])-set(anchors);req(len(ex)==1 and set(anchors)<=set(old['cols']),'Expected anchored six-feature model');j=next(iter(ex));extras.append(j)
        for n in names:
            if n.startswith('Matched'):
                cols=anchors if n=='Matched5_drop_sixth' else old['cols'];m=r.fit(X[tr],y[tr],g[tr],cols,float(sel['lambda_']),float(sel['alpha']));t=p.threshold(p.score(X[tr],m),y[tr],float(sel['limit']));q=dict(mode='matched',n=len(cols),lambda_=sel['lambda_'],alpha=sel['alpha'],limit=sel['limit'])
            else:
                q=choose(search,n);m=e.get(allowed,q['k']);t=m['thresholds'][q['j']]
            s=p.score(X[te],m)-t;out[n][te]=s>0;margins[n][te]=s; fitted[f'{n}/{held}']=dict(**m,threshold=t,features=[list(keys[i]) for i in m['cols']]);rows.append(dict(model=n,fold=held,**q,held_PD=float(out[n][te&y].mean()),held_PFA=float(out[n][te&~y].mean())))
        req(np.array_equal(out['Matched6_refit'][te],bank['new/Size6_4'][te]),'Six-feature matched-refit parity failed')
        print(f'Compact search and matched ablation fold {held} complete',flush=True)
    return out,margins,pd.DataFrame(rows),fitted,extras

def paired(y,base,pred):
    return dict(recovered_FN=int((y&~base&pred).sum()),lost_TP=int((y&base&~pred).sum()),new_FP=int((~y&~base&pred).sum()),removed_FP=int((~y&base&~pred).sum()))

def report(d,X,keys,anchors,y,g,f,refs,bank,models,sels,features,out,show):
    out.mkdir(parents=True,exist_ok=True)
    # Rebuild the previous diagnostic union using precisely its original five old policies and all refined policies.
    oldnames=['old/'+n for n in ('Expanded5','Size10_4','Expanded4','Size20_4','Size40_4')]
    historical=np.column_stack(list(refs.values())).any(1); old_union=historical|np.column_stack([bank[n] for n in oldnames]).any(1)
    prior_union=old_union|np.column_stack([v for n,v in bank.items() if n.startswith('new/')]).any(1)
    if len(y)==3844: req(((y&~historical).sum(),(y&~old_union).sum(),(y&~prior_union).sum())==(79,8,3),'Historical union regression failed')
    residual=d.loc[y&~prior_union,a.KEYS].copy(); residual.to_csv(out/'previous_three_misses.csv',index=False)
    # Extract the actual sixth feature separately per fold; do not assume flatness.
    sixth=[]
    for fold in sorted(set(f)):
        m=models['new/Size6_4',fold];j=list(set(m['cols'])-set(anchors));req(len(j)==1 and len(m['cols'])==6,'Six-feature model not anchored');j=j[0];i=m['cols'].index(j)
        sixth.append(dict(fold=fold,family=keys[j][0],feature=keys[j][1],coefficient=m['weights'][i],center=m['center'][i],scale=m['scale'][i]))
    sixth=pd.DataFrame(sixth);print('\nEXACT SIXTH FEATURE BY FOLD\n'+sixth.to_string(index=False),flush=True);sixth.to_csv(out/'sixth_feature.csv',index=False)
    freq=features.groupby(['model','family','feature']).agg(folds_selected=('fold','nunique'),active_folds=('active','sum')).reset_index();req(freq.active_folds.le(5).all(),'Namespaced feature count exceeds folds');freq.to_csv(out/'corrected_feature_frequency.csv',index=False)
    stab=features.groupby(['model','fold']).agg(selected=('feature','size'),active=('active','sum')).reset_index();stab.to_csv(out/'corrected_feature_counts.csv',index=False)
    for tag in ('old','new'):
        for n in (10,20): req(stab.loc[stab.model==f'{tag}/Size{n}_4','selected'].eq(n).all(),'Feature count regression')
    stability=[]
    for name,q in features.groupby('model'):
        sets=[set(zip(v.family,v.feature)) for _,v in q.groupby('fold')];active=[set(zip(v[v.active].family,v[v.active].feature)) for _,v in q.groupby('fold')]
        jacc=lambda u,v:len(u&v)/len(u|v) if u|v else 1.
        stability.append(dict(model=name,mean_jaccard=np.mean([jacc(u,v) for u,v in itertools.combinations(sets,2)]),mean_active_jaccard=np.mean([jacc(u,v) for u,v in itertools.combinations(active,2)])))
    pd.DataFrame(stability).to_csv(out/'corrected_stability.csv',index=False)
    print('\nCORRECTED COLLISION COUNTS\n'+stab[stab.model.isin([f'{t}/Size{n}_4' for t in ('old','new') for n in (10,20)])].groupby('model')[['selected','active']].mean().to_string(),flush=True)
    new,margin,selection,fitted,extras=compact(d,X,keys,anchors,y,g,f,bank,models,sels)
    allbank={**refs,**bank,**new}; base=bank['new/Size6_4']; cohort=y&~historical
    met=pd.DataFrame([dict(model=n,**a.metrics(y,v,g),**paired(y,base,v),recovered79=int((v&cohort).sum()),recovered_previous3=int((v&y&~prior_union).sum())) for n,v in allbank.items()]);met.to_csv(out/'metrics.csv',index=False)
    selection.to_csv(out/'outer_selections.csv',index=False);(out/'outer_models.json').write_text(json.dumps(fitted,indent=2,default=lambda v:v.item()),encoding='utf-8')
    pd.concat([d[a.KEYS].reset_index(drop=True),pd.DataFrame(new)],axis=1).to_csv(out/'outer_decisions.csv',index=False);pd.concat([d[a.KEYS].reset_index(drop=True),pd.DataFrame(margin)],axis=1).to_csv(out/'outer_margins.csv',index=False)
    focus=['new/Size6_4','new/L1_4','new/Elastic4','new/Iterative4']+list(new)
    gr=pd.DataFrame([dict(model=n,group=k,label='drone' if y[g==k][0] else 'background',clips=int((g==k).sum()),rate=v[g==k].mean()) for n,v in allbank.items() for k in sorted(set(g))]);gr.to_csv(out/'group_rates.csv',index=False)
    pairs=[]
    for n,m in itertools.combinations(focus[:4],2):pairs.append(dict(first=n,second=m,**a.compare(y,allbank[n],allbank[m],g)))
    pd.DataFrame(pairs).to_csv(out/'candidate_complementarity.csv',index=False)
    after=prior_union|np.column_stack(list(new.values())).any(1);unions=pd.DataFrame([dict(bank=n,**a.metrics(y,v,g)) for n,v in [('historical12',historical),('prior_bank',prior_union),('plus_compact',after)]]);unions.to_csv(out/'diagnostic_union.csv',index=False)
    cases=d.loc[y&~prior_union,a.KEYS].copy();
    for j in sorted(set(anchors+extras)):cases['raw:'+':'.join(keys[j])]=X[y&~prior_union,j]
    for n in new:cases[n]=new[n][y&~prior_union]
    cases.to_csv(out/'residual_case_features.csv',index=False)
    # Descriptive distributions per actual feature, all training only. No selection from these plots.
    evidence=[]
    for j in sorted(set(extras)):
        for k in sorted(set(g)):
            v=X[g==k,j];evidence.append(dict(family=keys[j][0],feature=keys[j][1],group=k,label='drone' if y[g==k][0] else 'background',clips=len(v),p10=np.quantile(v,.1),median=np.median(v),p90=np.quantile(v,.9)))
    pd.DataFrame(evidence).to_csv(out/'sixth_group_distributions.csv',index=False)
    print('\nCOMPACT RESULTS AND MATCHED ABLATION\n'+met[met.model.isin(focus)].to_string(index=False,float_format=lambda x:f'{x:.4f}'));print('\nDIAGNOSTIC UNION\n'+unions.to_string(index=False));print('\nPREVIOUS UNIVERSAL MISSES\n'+cases.to_string(index=False));print('\nPAIR COMPLEMENTARITY (descriptive)\n'+pd.DataFrame(pairs)[['first','second','OR_PD','OR_PFA','AND_PD','AND_PFA','drone_both_wrong']].to_string(index=False))
    figs=[]; fig,axs=plt.subplots(len(set(extras)),2,squeeze=False,figsize=(12,4*len(set(extras))),layout='constrained')
    for ax,j in zip(axs,sorted(set(extras))):
        for label,mask in [('drone',y),('background',~y)]:
            z=np.sort(X[mask,j]);ax[0].step(z,np.arange(1,len(z)+1)/len(z),where='post',label=label)
        for label,mask in [('six-feature TP',y&base),('six-feature FN',y&~base),('six-feature TN',~y&~base),('six-feature FP',~y&base)]:
            z=np.sort(X[mask,j]);
            if len(z):ax[1].step(z,np.arange(1,len(z)+1)/len(z),where='post',label=label)
        for q in ax:q.set(xlabel=': '.join(keys[j]),ylabel='Empirical CDF');q.legend()
    fig.suptitle('Actual sixth feature — descriptive training distributions');figs.append(fig)
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    for _,q in met[met.model.isin(focus+['DSP Recovery4','old/Expanded5'])].iterrows():ax.scatter(100*q.PFA,100*q.PD);ax.annotate(q.model,(100*q.PFA,100*q.PD),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.axvline(5,ls='--',c='k');ax.set(xlabel='Pooled PFA [%]',ylabel='PD [%]',title='Compact nested development and matched ablation');figs.append(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained');z=met.set_index('model').loc[[f'Compact{n}' for n in range(5,10) if f'Compact{n}' in new]]
    for col in ('PD','macro_PD','worst_PD'):axs[0].plot(range(5,5+len(z)),100*z[col],'o-',label=col)
    for col in ('PFA','worst_PFA'):axs[1].plot(range(5,5+len(z)),100*z[col],'o-',label=col)
    axs[1].axhline(5,ls='--',c='k');axs[1].axhline(10,ls=':',c='k');
    for ax in axs:ax.legend();ax.set(xlabel='Raw feature count',ylabel='Rate [%]')
    figs.append(fig)
    fig,axs=plt.subplots(2,1,figsize=(14,9),layout='constrained');show_names=focus[:4]+['Matched5_drop_sixth','CompactAny4','CompactRobust4'];
    for ax,label in zip(axs,('drone','background')):
        z=gr[gr.label.eq(label)&gr.model.isin(show_names)].pivot(index='group',columns='model',values='rate').reindex(columns=show_names)*100;z.index=[v.replace('drone_interval_','D').replace('background_block_','B') for v in z.index];z.plot.bar(ax=ax);ax.set(ylabel='Rate [%]',title=label);
        if label=='background':ax.axhline(10,ls=':',c='k');ax.axhline(5,ls='--',c='k')
    figs.append(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,7),layout='constrained');z=met.set_index('model').loc[focus];z[['recovered_FN','lost_TP']].plot.barh(ax=axs[0]);z[['removed_FP','new_FP']].plot.barh(ax=axs[1]);fig.suptitle('Paired changes relative to saved six-feature detector');figs.append(fig)
    for i,fig in enumerate(figs,1):fig.savefig(out/f'{i:02d}_figure.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')
    return met

def selftest():
    global SPECS
    rng=np.random.default_rng(42);g=np.repeat([f'g{i}' for i in range(20)],15);f=np.repeat(np.tile(np.arange(1,6),4),15);y=np.repeat(np.arange(20)<10,15);X=rng.normal(size=(len(y),15));X[:,0]+=2*y;X[:,5]+=3*y;anchors=list(range(5));keys=[('fam'+str(j%3),str(j)) for j in range(15)];d=pd.DataFrame(dict(filename=[str(i) for i in range(len(y))],label=np.where(y,'drone','background'),group=g,outer_fold=f));models={};sels={};bank={};pred=np.zeros(len(y),bool)
    for fold in range(1,6):
        tr=f!=fold;cols=anchors+[5];m=r.fit(X[tr],y[tr],g[tr],cols,.01,.5);t=p.threshold(p.score(X[tr],m),y[tr],.04);models['new/Size6_4',fold]=dict(**m,threshold=t);sels['new/Size6_4',fold]=dict(lambda_=.01,alpha=.5,limit=.04);pred[~tr]=p.score(X[~tr],m)>t
    for n in ('Size6_4','L1_4','Elastic4','Iterative4'):bank['new/'+n]=pred.copy()
    features=pd.DataFrame([dict(model=f'{tag}/Size{n}_4',fold=fold,family='fam',feature=str(j),coefficient=1.,active=True) for tag in ('old','new') for n in (10,20) for fold in range(1,6) for j in range(n)])
    for n in ('Expanded5','Size10_4','Expanded4','Size20_4','Size40_4'):bank['old/'+n]=pred.copy()
    refs={'DSP Recovery4':pred.copy()};saved=SPECS;SPECS=[q for q in SPECS if q[2:]==(.01,.5) and q[0] in ('fixed','anchor')]
    try:
        e=Engine(X,y,g,f,keys,anchors);X2=X.copy();X2[f==1]+=100;e2=Engine(X2,y,g,f,keys,anchors)
        for k in range(len(SPECS)):req(e.get((2,3,4,5),k)==e2.get((2,3,4,5),k),'Held-out isolation failed')
        with tempfile.TemporaryDirectory() as tmp:
            report(d,X,keys,anchors,y,g,f,refs,bank,models,sels,features,Path(tmp),False);req(len(list(Path(tmp).glob('*_figure.png')))==5,'Plot count')
    finally:SPECS=saved
    print('Synthetic held-out isolation, matched refit, namespacing, union arithmetic and five plots: PASS')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--no-show',action='store_true');parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:selftest();return
    d,X,keys,anchors,y,g,f,refs,paths,hashes=p.load(ROOT);bank,models,sels,features=load_saved(ROOT,d,X,keys,y,g,f,paths,hashes);out=ROOT/'results/ml_sixth_feature'
    print(f'{len(SPECS)} fits x {len(LIMITS)} thresholds = {len(SPECS)*len(LIMITS)} candidates',flush=True)
    report(d,X,keys,anchors,y,g,f,refs,bank,models,sels,features,out,not args.no_show);req(all(a.digest(paths[k])==v for k,v in hashes.items()),'Input changed');(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2));print(f'Input hashes unchanged. Saved to {out}. No validation/test/audio read.')
if __name__=='__main__':main()
