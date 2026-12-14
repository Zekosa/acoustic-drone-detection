"""Freeze three saved SVMs; compare against frozen DSP and logistic on validation.
No fitting, threshold changes, or test feature/audio access. Run from repo root.
"""
import train_svm_fusion as base
import optimize_svm_operating_points as op
import finalize_logistic_validation as lv
import evaluate_frozen_dsp_validation as ev
import optimize_spectral_flatness_ml as fl
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_svm_validation'
LOG=ROOT/'results/ml_logistic_validation'
SOURCES={'linear_6':('ml_svm_feature_optimization',(3103,19)),
         'rbf_5':('ml_svm_feature_optimization',(3108,25)),
         'rbf_pool4':('ml_svm_operating_optimization',(3118,28))}
FEATURES=list(base.FEATURES)
FAMILIES=['temporal','harmonic','temporal','prep','acf','shape']
REQ=base.req
RULE='Among SVMs with pooled PFA <= 5% and every background-group PFA <= 10%, maximize pooled PD; ties: worst drone-group PD, lower FP, fewer features, linear before RBF, name. No eligible model means no SVM selected.'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def add(h,p):
    v=base.digest(p);REQ(p not in h or h[p]==v,f'Conflicting hash: {p}');h[p]=v

def verify(h):ev.verify(h)

def counts(y,p):return int((y&p).sum()),int((~y&p).sum())

def canonical(m):
    m=dict(m);names=[]
    for k in m['features']:
        if isinstance(k,list):
            REQ(len(k)==2 and k[1] in FEATURES and k[0]==FAMILIES[FEATURES.index(k[1])],f'Unknown feature key {k}');k=k[1]
        REQ(k in FEATURES,f'Unsupported feature {k}');names.append(k)
    REQ(len(names)==len(set(names)) and len(names)>0,'Bad feature mapping')
    m['features']=names;n=len(names)
    if 'feature_indices' in m:REQ(m['feature_indices']==[FEATURES.index(k) for k in names],'Feature index mismatch')
    for k in ('center','scale'):
        a=np.array(m[k],float);REQ(a.shape==(n,) and np.isfinite(a).all(),f'Bad {k}')
    REQ(min(m['scale'])>0 and np.isfinite([m['bias'],m['threshold']]).all(),'Invalid scaler or threshold')
    if m['kernel']=='linear':REQ(np.array(m['weights']).shape==(n,) and np.isfinite(m['weights']).all(),'Invalid weights')
    else:
        REQ(m['kernel']=='rbf' and np.isfinite(m['gamma']) and m['gamma']>0,'Invalid kernel')
        a=np.array(m['support_vectors']);b=np.array(m['dual_coef']);ns=m['n_support']
        REQ(a.shape==(ns,n) and b.shape==(ns,) and np.isfinite(a).all() and np.isfinite(b).all(),'Invalid support vectors')
    return m

def score(m,raw):
    X=np.column_stack([raw[k] for k in m['features']]);REQ(np.isfinite(X).all(),'Nonfinite input')
    s=base.portable_score(m,X);REQ(np.isfinite(s).all(),'Nonfinite score');return s

def summarize(y,g,dec,scores,models):
    rows=[]
    for n,p in dec.items():
        r=base.audit.metrics(y,p,g);m=models.get(n,{})
        rows.append(dict(model=n,features=len(m['features']) if m else (5 if n=='Recovery4' else 6),kernel=m.get('kernel','reference'),**r,AUC=ev.auc(y,scores[n]) if n in scores else np.nan,pooled_ok=r['PFA']<=.05+1e-12,worst_ok=r['worst_PFA']<=.10+1e-12))
    return pd.DataFrame(rows)

def select(met):
    q=met[met.model.isin(SOURCES)&met.pooled_ok&met.worst_ok].copy()
    if q.empty:return None
    q['kernel_order']=q.kernel.map({'linear':0,'rbf':1})
    return str(q.sort_values(['PD','worst_PD','FP','features','kernel_order','model'],ascending=[False,False,True,True,True,True]).iloc[0].model)

def paired(y,dec):
    return pd.DataFrame([dict(reference=b,model=n,recovered_FN=int((y&~dec[b]&p).sum()),lost_TP=int((y&dec[b]&~p).sum()),new_FP=int((~y&~dec[b]&p).sum()),removed_FP=int((~y&dec[b]&~p).sum())) for b in ('Recovery4','Original6') for n,p in dec.items() if n!=b])

def selftest():
    f=FEATURES[0];m=dict(features=[f],center=[1.],scale=[2.],kernel='linear',weights=[3.],bias=.5,threshold=.5)
    s=score(canonical(m),{f:np.array([1.,3.])});np.testing.assert_allclose(s,[.5,3.5]);np.testing.assert_array_equal(s>m['threshold'],[False,True])
    r=dict(m,kernel='rbf',gamma=.5,n_support=2,support_vectors=[[0.],[1.]],dual_coef=[-1.,1.]);s=score(canonical(r),{f:np.array([1.,3.])});np.testing.assert_allclose(s,[np.exp(-.5)-.5,1.5-np.exp(-.5)])
    q=pd.DataFrame([dict(model=n,kernel='rbf' if n.startswith('rbf') else 'linear',features=6,PD=p,worst_PD=.9,FP=4,pooled_ok=True,worst_ok=w) for n,p,w in [('linear_6',.98,True),('rbf_5',.99,True),('rbf_pool4',1.,False)]])
    REQ(select(q)=='rbf_5','Selection test failed');q['worst_ok']=False;REQ(select(q) is None,'Infeasible selection')
    lv.selftest();print('Portable SVM inference, strict ties, feasibility selection: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');args=ap.parse_args();selftest()
    if args.self_test:return
    start=time.perf_counter();REQ(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning')
    d,X,_,h=base.load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();REQ((len(d),int(y.sum()),int((~y).sum()))==(3844,3144,700),'Training counts')
    raw=dict(zip(FEATURES,X.T));models={};rows=[];sources={}
    for name,(folder,expected) in SOURCES.items():
        src=ROOT/'results'/folder;path=src/'provisional_models.json';add(h,path);bundle=read(path)
        REQ(bundle['validation_access'] is False and bundle['test_access'] is False,'SVM source is not training only')
        for k,v in bundle['inputs_sha256'].items():
            p=ROOT/k;REQ(p not in h or h[p]==v,f'Conflicting provenance {p}');h[p]=v
        for k in ('outer_decisions.csv','metrics.csv','full_training_metrics.csv'):add(h,src/k)
        o=base.audit.aligned(d,pd.read_csv(src/'outer_decisions.csv'));REQ(counts(y,base.audit.binary(o[name]))==expected,f'Nested decision parity: {name}')
        met=pd.read_csv(src/'metrics.csv').set_index('model');REQ((int(met.loc[name,'TP']),int(met.loc[name,'FP']))==expected,'Nested metrics parity')
        m=canonical(bundle['models'][name]);REQ(len(m['features'])==(5 if name=='rbf_5' else 6),'Unexpected feature count');REQ(m['kernel']==('linear' if name=='linear_6' else 'rbf'),'Kernel mismatch')
        s=score(m,raw);t=op.calibrate(s,y,g,(m['calibration_limit'],m['train_group_cap']));np.testing.assert_allclose(t,m['threshold'],rtol=0,atol=1e-8)
        p=s>m['threshold'];full=pd.read_csv(src/'full_training_metrics.csv').set_index('model');REQ(counts(y,p)==(int(full.loc[name,'TP']),int(full.loc[name,'FP'])),f'Full training parity: {name}')
        models[name]=m;rows.append(dict(model=name,**base.audit.metrics(y,p,g)));sources[name]=str(path.relative_to(ROOT))
    for p in (Path(__file__),Path(base.__file__),Path(op.__file__),Path(lv.__file__),Path(fl.__file__),Path(ev.__file__)):add(h,p)
    verify(h);print('Saved SVM provenance, nested decisions, full-training thresholds and counts: PASS')
    OUT.mkdir(parents=True,exist_ok=False);frozen=OUT/'frozen_svm_candidates.json';write(frozen,dict(models=models,sources=sources,inputs_sha256={str(p.relative_to(ROOT)):v for p,v in h.items()},selection_rule=RULE,test_access=False));fh=base.digest(frozen)
    print('FROZEN SVM SHA256:',fh,flush=True)
    print('\nAPPARENT TRAINING (not independent)\n'+pd.DataFrame(rows)[['model','PD','PFA','FN','FP','worst_PD','worst_PFA']].round(4).to_string(index=False))
    # First validation access: all candidates and the selection rule have been serialized.
    cfg,v,vr,prep,_,vh=ev.load_inputs();yv=v.label.eq('drone').to_numpy();gv=v.group.to_numpy();REQ((len(v),int(yv.sum()),int((~yv).sum()))==(823,673,150) and not set(g)&set(gv),'Validation split mismatch')
    _,old=ev.predict_all(cfg,vr,prep);dsp=old['Recovery4'];REQ(counts(yv,dsp)==(659,2),'DSP validation parity')
    for p in (LOG/'frozen_logistic_candidates.json',LOG/'selection.json',LOG/'validation_decisions.csv',LOG/'validation_flatness_scores.npz'):add(vh,p)
    selection=read(LOG/'selection.json');REQ(selection['logistic_candidate']=='Original6' and selection['config_sha256']==base.digest(LOG/'frozen_logistic_candidates.json'),'Logistic freeze mismatch')
    lm=read(LOG/'frozen_logistic_candidates.json')['models']['Original6'];saved=base.audit.aligned(v,pd.read_csv(LOG/'validation_decisions.csv'),ev.META)
    name=FEATURES[-1];REQ(fl.name(fl.ORIG)==name,'Flatness specification mismatch')
    with np.load(LOG/'validation_flatness_scores.npz',allow_pickle=False) as z:
        REQ(z['filename'].tolist()==v.filename.tolist(),'Validation flatness row mismatch');names=z['feature'].tolist();REQ(len(set(names))==len(names),'Duplicate flatness names');flat=z['scores'][:,names.index(name)].copy()
    # Independently recompute the single required flatness column with the verified extractor.
    checksums=ev.extraction.base.load_checksums();fresh=np.empty(len(v))
    for i,fn in enumerate(v.filename):
        fresh[i]=lv.extract_selected(ev.extraction.read_verified(fn,checksums),[fl.ORIG])[name]
        if (i+1)%200==0 or i+1==len(v):print(f'Validation flatness parity {i+1}/{len(v)}',flush=True)
    np.testing.assert_allclose(fresh,flat,rtol=0,atol=1e-8);vals={**vr,**prep,name:flat}
    ls=lv.score(vals,lm);lp=ls>lm['threshold'];np.testing.assert_allclose(ls,saved['Original6_logit'],rtol=1e-10,atol=1e-8);np.testing.assert_array_equal(lp,base.audit.binary(saved.Original6));np.testing.assert_array_equal(dsp,base.audit.binary(saved.Recovery4));REQ(counts(yv,lp)==(664,4),'Logistic validation counts')
    print('Validation extraction and DSP/logistic reference decisions: PASS')
    dec={'Recovery4':dsp,'Original6':lp};scores={'Original6':ls};models=read(frozen)['models']
    for n,m in models.items():scores[n]=score(m,vals);dec[n]=scores[n]>m['threshold']
    met=summarize(yv,gv,dec,scores,models);win=select(met);pairs=paired(yv,dec)
    groups=pd.DataFrame([dict(group=k,label=v.loc[gv==k,'label'].iloc[0],clips=int((gv==k).sum()),**{n:float(p[gv==k].mean()) for n,p in dec.items()}) for k in sorted(set(gv))])
    verify(h);verify(vh);REQ(base.digest(frozen)==fh,'Frozen config changed')
    met.to_csv(OUT/'validation_metrics.csv',index=False);pairs.to_csv(OUT/'paired_changes.csv',index=False);groups.to_csv(OUT/'validation_groups.csv',index=False)
    v[ev.META].assign(**dec,**{n+'_score':s for n,s in scores.items()}).to_csv(OUT/'validation_decisions.csv',index=False)
    write(OUT/'selection.json',dict(selected_svm=win,config_sha256=fh,rule=RULE,validation_inputs_sha256={str(p.relative_to(ROOT)):a for p,a in vh.items()},test_access=False,validation_role='model selection only'))
    print('\nVALIDATION (selection only)\n'+met[['model','features','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','pooled_ok','worst_ok']].round(4).to_string(index=False));print('\nPAIRED CHANGES\n'+pairs.to_string(index=False));print('\nGROUP RATES\n'+groups.round(4).to_string(index=False));print('\nSELECTED SVM:',win or 'None satisfies both false-alarm limits')
    plots(met,groups,pairs,not args.no_show);print(f'Saved: {OUT}; elapsed {time.perf_counter()-start:.2f}s. No fitting, threshold changes or test evaluation.')

def plots(met,groups,pairs,show):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,key,cap in zip(axs,('PFA','worst_PFA'),(5,10)):
        for i,r in enumerate(met.itertuples(),1):ax.scatter(100*getattr(r,key),100*r.PD,label=f'{i}: {r.model}');ax.annotate(str(i),(100*getattr(r,key),100*r.PD),xytext=(5,4),textcoords='offset points')
        ax.axvline(cap,color='k',ls='--');ax.set(xlabel=key+' [%]',ylabel='PD [%]');ax.grid(alpha=.2)
    axs[1].legend(fontsize=8,loc='best');fig.suptitle('Frozen validation operating points');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,axs=plt.subplots(2,1,figsize=(11,7),layout='constrained');cols=met.model.tolist()
    for ax,lab in zip(axs,('drone','background')):
        q=groups[groups.label==lab].set_index('group')[cols]*100;q.index=[('D' if lab=='drone' else 'B')+k.split('_')[-1] for k in q.index];q.plot.bar(ax=ax,rot=0);ax.set(ylabel='Rate [%]',title=lab);ax.legend(fontsize=8,ncol=3)
        if lab=='background':ax.axhline(5,ls='--',color='k');ax.axhline(10,ls=':',color='k')
    fig.savefig(OUT/'02_groups.png',dpi=150)
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout='constrained');q=pairs[pairs.reference=='Original6'].set_index('model');q[['recovered_FN','lost_TP']].plot.barh(ax=axs[0]);q[['removed_FP','new_FP']].plot.barh(ax=axs[1]);fig.suptitle('Paired changes vs Logistic Original6');fig.savefig(OUT/'03_paired.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
