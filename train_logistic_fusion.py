"""Phase 6.1: fixed L2 logistic regression on the five Recovery4 inputs.
Run from project root: python train_logistic_fusion.py [--no-show]
No audio processing, no validation fitting, no test features or test evaluation.
Dependencies: existing project NumPy, SciPy, pandas, matplotlib and DSP scripts.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/ml_logistic_fusion'
REFERENCE = ROOT / 'results/dsp_validated_reference'
MODEL_HASH = 'db37a29126d205e25a6ba258979577c7aa201e164a44c67150a5ffe373546334'
LAMBDA = .01
LIMIT = .04
FEATURES = ['hard_-120 1500-2500 N256 O75',
            'mean8 p25 N2048 W160 T0 170-350',
            'median 4500-6500 N1024 O75',
            'mid_relative_above500_all',
            'wave 80-1500 N2048 170-350 persist30']
SHORT = ['Mid persistence','Harmonic mean8','High median PSD','Mid relative','Wave ACF']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loss_grad(theta, X, y, a, lam):
    w, b = theta[:-1], theta[-1]
    z = X @ w + b
    # Stable BCE: softplus(-z) for positive and softplus(z) for negative.
    loss = np.sum(a * np.logaddexp(0., np.where(y, -z, z))) + .5*lam*(w@w)
    r = a * (expit(z) - y)
    return float(loss), np.r_[X.T @ r + lam*w, r.sum()]


def threshold(scores, y, limit):
    bg = np.sort(scores[~y])[::-1]
    require(len(bg)>0 and 0<=limit<1,'Invalid background calibration')
    k = int(np.floor(limit*len(bg)+1e-10))
    return float(bg[k])  # strict >; ties conservative


def fit(X, y, lam=LAMBDA, limit=LIMIT):
    require(X.ndim==2 and len(X)==len(y) and np.isfinite(X).all(), 'Bad input matrix')
    require(y.any() and (~y).any(), 'Both classes needed')
    mu=X.mean(axis=0); sd=X.std(axis=0)
    sd=np.where(sd>1e-12,sd,1.)
    Z=(X-mu)/sd
    a=np.where(y,.5/y.sum(),.5/(~y).sum())
    opt=minimize(loss_grad,np.zeros(X.shape[1]+1),args=(Z,y,a,lam),jac=True,
                 method='L-BFGS-B',options={'maxiter':2000,'gtol':1e-10,'ftol':1e-13})
    require(opt.success and np.isfinite(opt.x).all(),f'Optimizer failed: {opt.message}')
    w,b=opt.x[:-1],float(opt.x[-1]); s=Z@w+b
    t=threshold(s,y,limit)
    require(int((s[~y]>t).sum())<=int(np.floor(limit*(~y).sum()+1e-10)), 'PFA calibration failed')
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=w.tolist(),bias=b,
                threshold=t,lambda_l2=lam,calibration_limit=limit,
                final_loss=float(opt.fun),iterations=int(opt.nit),class_weight='balanced total weight 0.5 per class')


def score(X, m):
    return ((X-np.asarray(m['mean']))/np.asarray(m['scale']))@np.asarray(m['weights'])+m['bias']


def predict(X,m):
    return score(X,m)>m['threshold']


def metrics(y,p,g):
    tp=int((p&y).sum()); fp=int((p&~y).sum()); fn=int(y.sum())-tp; tn=int((~y).sum())-fp
    pd=tp/(tp+fn); pfa=fp/(fp+tn)
    rates=[p[g==v].mean() for v in np.unique(g[y])]
    return dict(PD=pd,PFA=pfa,BA=(pd+1-pfa)/2,accuracy=(tp+tn)/len(y),TP=tp,FN=fn,FP=fp,TN=tn,
                macro_PD=float(np.mean(rates)),worst_PD=float(np.min(rates)))


def auc(y,s):
    n=int(y.sum()); b=int((~y).sum()); r=rankdata(s,method='average')
    return float((r[y].sum()-n*(n+1)/2)/(n*b))


def roc(y,s):
    i=np.argsort(-s,kind='stable'); ss=s[i]; yy=y[i]
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    return np.r_[0,np.cumsum(~yy)[ends]/(~y).sum()],np.r_[0,np.cumsum(yy)[ends]/y.sum()]


def self_test():
    rng=np.random.default_rng(42); y=np.tile([False,True],60); X=rng.normal(size=(120,5))+2*y[:,None]
    a=np.where(y,.5/y.sum(),.5/(~y).sum()); t=rng.normal(size=6)
    err=check_grad(lambda q:loss_grad(q,X,y,a,LAMBDA)[0],lambda q:loss_grad(q,X,y,a,LAMBDA)[1],t)
    require(err<1e-6,f'Gradient error {err}')
    m=fit(X[:80],y[:80]); pred=predict(X[80:],m)
    require(np.mean(pred==y[80:])>.8,'Synthetic separation failed')
    require(np.array_equal(score(X,m),score(X,json.loads(json.dumps(m)))),'Serialization mismatch')
    require(np.isfinite(loss_grad(np.full(6,1000.),X,y,a,LAMBDA)[0]),'Unstable loss')
    s=np.array([3.,3.,1.,0.]); yy=np.array([False,False,True,True])
    require(threshold(s,yy,.5)==3. and not (s>3).any(),'Tie calibration failed')
    require(auc(yy,np.ones(4))==.5 and auc(yy,np.array([0,0,1,1]))==1.,'AUC test failed')
    require(fit(X[:80],y[:80])==m,'Training-only reproducibility failed')
    print('Numerical checks (gradient, stable loss, calibration ties, serialization, AUC): PASS')


def load_train(cfg,model,ev,audit,fusion):
    d=__import__('pandas').read_csv(audit.REF/'outer_decisions.csv')
    pd=__import__('pandas')
    tr=audit.align(d,pd.read_csv(ROOT/'data/training_features.csv'),audit.KEYS[:3])
    require(len(d)==3844 and d.filename.is_unique and d.group.nunique()==30,'Training reference mismatch')
    require(d.label.value_counts().to_dict()=={'drone':3144,'background':700},'Training class counts mismatch')
    if 'partition' in tr: require(set(tr.partition)=={'train'},'Nontrain row')
    manifest=ev.extraction.manifest()
    mt=manifest.loc[manifest.partition.eq('train')]
    audit.align(d,mt,audit.KEYS[:3])
    require(d.groupby('group').outer_fold.nunique().eq(1).all() and set(d.outer_fold)==set(range(1,6)), 'Invalid group folds')
    require(d.groupby('group').label.nunique().eq(1).all(),'Mixed label groups')
    require(set(model['required_features'])==set(FEATURES),'Unexpected Recovery4 feature list')
    ids=d.filename.map(fusion.basename).tolist(); require(len(set(ids))==len(ids),'Duplicate basenames')
    raw={}
    for folder,prefixes in [('autocorrelation_optimization',('wave ',)),('harmonic_optimization',('mean8 ',)),('temporal_optimization',('hard_','median '))]:
        names=[n for n in FEATURES if n.startswith(prefixes)]
        raw.update(fusion.read_archive(ROOT/'results'/folder,ids,names))
    prep=audit.align(d,pd.read_csv(audit.MIT/'scores.csv'))
    raw[FEATURES[3]]=prep[FEATURES[3]].to_numpy(float)
    X=np.column_stack([raw[n] for n in FEATURES]); require(np.isfinite(X).all(),'Invalid train scores')
    return d,X


def figures(yv,gv,sv,pv,dsp,v1,model,fold_models,results,out,show):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for label,s in [('Logistic',sv),('DSP V1 continuous',v1)]:
        x,y=roc(yv,s); ax[0].plot(100*x,100*y,label=f'{label}: AUC={auc(yv,s):.4f}')
    ax[0].axvline(5,ls='--',color='black'); ax[0].set(xlim=(0,15),ylim=(0,101),xlabel='PFA [%]',ylabel='PD [%]',title='Validation ROC (descriptive)'); ax[0].legend(); ax[0].grid(alpha=.25)
    for label,p in [('Recovery4',dsp),('Logistic',pv)]:
        r=metrics(yv,p,gv); ax[1].scatter(100*r['PFA'],100*r['PD'],s=80,label=label)
    ax[1].axvline(5,ls='--',color='black'); ax[1].set(xlabel='PFA [%]',ylabel='PD [%]',title='Frozen validation operating points'); ax[1].legend(); ax[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/'01_validation_roc.png',dpi=150)
    fig,ax=plt.subplots(figsize=(10,5)); w=np.asarray(model['weights']); fw=np.array([m['weights'] for m in fold_models]); pos=np.arange(5)
    ax.bar(pos,w,label='Full training weights'); ax.scatter(np.tile(pos,5),fw.ravel(),color='black',s=13,label='Five fold fits'); ax.axhline(0,color='gray'); ax.set_xticks(pos,SHORT,rotation=20,ha='right'); ax.set(ylabel='Coefficient per training standard deviation',title='Learned feature weights'); ax.legend(); fig.tight_layout(); fig.savefig(out/'02_weights.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(12,7));
    for a,cls in zip(axes,[True,False]):
        groups=sorted(set(gv[yv==cls])); x=np.arange(len(groups));
        for j,(label,p) in enumerate([('Recovery4',dsp),('Logistic',pv)]):
            a.bar(x+(j-.5)*.36,[100*p[gv==g].mean() for g in groups],width=.36,label=label)
        a.set_xticks(x,[g.replace('drone_interval_','D').replace('background_block_','B') for g in groups]); a.set(ylabel='PD [%]' if cls else 'PFA [%]',title='Drone groups' if cls else 'Background groups'); a.legend(); a.grid(axis='y',alpha=.2)
        if not cls:a.axhline(5,ls='--',color='black')
    fig.tight_layout(); fig.savefig(out/'03_groups.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(9,4));
    for a,(label,p) in zip(axes,[('Recovery4',dsp),('Logistic',pv)]):
        r=metrics(yv,p,gv); mat=np.array([[r['TP'],r['FN']],[r['FP'],r['TN']]])
        a.imshow(mat,cmap='Blues'); a.set_xticks([0,1],['Drone','BG']); a.set_yticks([0,1],['Drone','BG']); a.set(xlabel='Predicted',ylabel='Actual',title=label)
        for i in range(2):
            for j in range(2):a.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(out/'04_confusion.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--no-show',action='store_true'); args=ap.parse_args()
    self_test()
    if args.self_test:return
    if args.no_show:
        import matplotlib; matplotlib.use('Agg')
    import pandas as pd
    import evaluate_frozen_dsp_validation as ev
    import investigate_residual_errors as audit
    import optimize_final_dsp_fusion as fusion
    import finalize_validated_dsp as final
    start=time.perf_counter(); require(not OUT.exists(),f'{OUT} exists; preserve the first evaluation, rename it before intentional rerun')
    modelpath=REFERENCE/'recovery4_model.json'; require(digest(modelpath)==MODEL_HASH,'Recovery4 model hash mismatch')
    model=json.loads(modelpath.read_text(encoding='utf-8'))
    ref_hashes=json.loads((REFERENCE/'SHA256SUMS.json').read_text(encoding='utf-8'))
    for name,h in ref_hashes.items():require(digest(REFERENCE/name)==h,f'Reference changed: {name}')
    cfg=json.loads(ev.CONFIG.read_text(encoding='utf-8')); ev.extraction.verify_hashes(cfg)
    d,X=load_train(cfg,model,ev,audit,fusion); y=d.label.eq('drone').to_numpy(); g=d.group.to_numpy(); folds=d.outer_fold.to_numpy(int)
    # Verify exact feature selection against frozen training decisions.
    dsp_predict=final.runtime_functions()['predict']; dsp_train=dsp_predict(dict(zip(FEATURES,X.T)),model)
    require((int((dsp_train&y).sum()),int((dsp_train&~y).sum()))==(3019,31),'Training feature parity failed')
    print('Training archive alignment and Recovery4 count parity: PASS')
    oof=np.zeros(len(y),bool); oof_scores=np.zeros(len(y)); fold_rows=[]; fold_models=[]
    for f in range(1,6):
        tr=folds!=f; te=~tr; require(not(set(g[tr])&set(g[te])),'Group leakage')
        m=fit(X[tr],y[tr]); s=score(X[te],m); p=s>m['threshold']; oof[te]=p; oof_scores[te]=s; fold_models.append(m)
        fold_rows.append(dict(fold=f,threshold=m['threshold'],**metrics(y[te],p,g[te]),AUC=auc(y[te],s)))
        print(f'Group-held-out training fold {f}/5 complete')
    full=fit(X,y); full.update(feature_names=FEATURES,score='linear logit',decision='score > threshold',reference_model_sha256=MODEL_HASH,
                              note='Fixed lambda and calibration limit; no validation tuning. Features selected during earlier DSP development.')
    train_score=score(X,full); train_pred=train_score>full['threshold']
    OUT.mkdir(parents=True,exist_ok=False)
    # Serialize before loading validation features or labels for scoring.
    mp=OUT/'logistic_model.json'; mp.write_text(json.dumps(full,indent=2,allow_nan=False),encoding='utf-8'); mh=digest(mp)
    pd.DataFrame(fold_rows).to_csv(OUT/'development_folds.csv',index=False)
    dev=pd.DataFrame([dict(candidate='Logistic group-held-out',**metrics(y,oof,g),AUC=np.nan),dict(candidate='Logistic apparent training',**metrics(y,train_pred,g),AUC=auc(y,train_score)),dict(candidate='Recovery4 apparent training',**metrics(y,dsp_train,g),AUC=np.nan)])
    dev.to_csv(OUT/'development_metrics.csv',index=False); print('\nTRAINING DEVELOPMENT (not independent)'); print(dev.round(4).to_string(index=False)); print('\nLOGISTIC COEFFICIENTS'); print(pd.DataFrame({'feature':FEATURES,'weight':full['weights']}).to_string(index=False)); print('Bias:',full['bias'],'Logit threshold:',full['threshold'],'Sigmoid threshold:',float(expit(full['threshold'])))
    cfg2,v,raw,prep,diag,files=ev.load_inputs(); allv={**raw,**prep}; V=np.column_stack([allv[n] for n in FEATURES]); yv=v.label.eq('drone').to_numpy(); gv=v.group.to_numpy()
    require(not(set(g)&set(gv)),'Train/validation group overlap'); require(not(set(d.filename)&set(v.filename)),'Train/validation ID overlap')
    margins,old=ev.predict_all(cfg2,raw,prep); dsp=dsp_predict(dict(zip(FEATURES,V.T)),model)
    require(np.array_equal(dsp,old['Recovery4']) and (int((dsp&yv).sum()),int((dsp&~yv).sum()))==(659,2),'Validation reference mismatch')
    saved=pd.read_csv(ev.OUT/'per_recording_decisions.csv'); require(saved[ev.META].equals(v[ev.META]) and np.array_equal(audit.binary(saved.Recovery4),dsp),'Saved decisions mismatch')
    frozen=json.loads(mp.read_text(encoding='utf-8')); sv=score(V,frozen); pv=sv>frozen['threshold']
    results=pd.DataFrame([dict(candidate='Recovery4',**metrics(yv,dsp,gv),AUC=np.nan),dict(candidate='Logistic',**metrics(yv,pv,gv),AUC=auc(yv,sv))]); results['meets_PFA']=results.FP<=7
    paired=dict(recovered_FN=int((~dsp&pv&yv).sum()),lost_TP=int((dsp&~pv&yv).sum()),new_FP=int((~dsp&pv&~yv).sum()),removed_FP=int((dsp&~pv&~yv).sum()))
    print('\nVALIDATION (already used for DSP model selection; no ML fitting)'); print(results.round(4).to_string(index=False)); print('V1 continuous AUC:',round(auc(yv,margins['Overall']),6)); print('Paired changes vs Recovery4:',paired)
    groups=pd.DataFrame([dict(group=k,label=v.loc[gv==k,'label'].iloc[0],clips=int((gv==k).sum()),Recovery4=float(dsp[gv==k].mean()),Logistic=float(pv[gv==k].mean())) for k in sorted(set(gv))]); print('\nGROUP POSITIVE RATES'); print(groups.round(4).to_string(index=False))
    results.to_csv(OUT/'validation_metrics.csv',index=False); groups.to_csv(OUT/'validation_groups.csv',index=False)
    v[ev.META].assign(Recovery4=dsp,Logistic=pv,logit=sv,sigmoid=expit(sv)).to_csv(OUT/'validation_decisions.csv',index=False)
    ev.verify(files); ev.extraction.verify_hashes(cfg); require(digest(mp)==mh and digest(modelpath)==MODEL_HASH,'Frozen model changed')
    for name,h in ref_hashes.items():require(digest(REFERENCE/name)==h,f'Reference changed: {name}')
    (OUT/'provenance.json').write_text(json.dumps(dict(logistic_model_sha256=mh,reference_model_sha256=MODEL_HASH,paired=paired,validation_role='model selection, not final test',test_access=False),indent=2),encoding='utf-8')
    print('\nSaved:',OUT,'Elapsed:',round(time.perf_counter()-start,2),'s'); print('Frozen models unchanged. No test audio or features read. No validation fitting.')
    figures(yv,gv,sv,pv,dsp,margins['Overall'],full,fold_models,results,OUT,not args.no_show)

if __name__=='__main__':main()
