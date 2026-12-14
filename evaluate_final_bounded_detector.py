"""Final bounded acoustic detector development, from verified saved features.
Run in repository root alongside previous analysis scripts. No raw audio, downloads,
old-model inference or archive modification. All examined domains are development data.
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/final_bounded_detector'
BINARY = ('ITU', 'Svanstrom', 'SEU')
DOMAINS = ('ITU', 'Svanstrom', 'DDL', 'SEU')
STRATA = {'ITU': {'drone':674,'background':150},
          'Svanstrom': {'drone':300,'background':290,'helicopter':300},
          'DDL': {'MINI':100,'PRO4':100},
          'SEU': {'quiet_outdoor':56,'urban_outdoor':56,'real_background':56,'controlled_replay':56}}
MODELS = {'ridge_only': ['ridge_q25_db'],
          'fusion3_primary': ['harmonic_margin','ridge_q25_db','ridge_support'],
          'fusion5_ablation': ['harmonic_margin','ridge_q25_db','ridge_support','relative_highband','spectral_flatness']}
PRIMARY = 'fusion3_primary'  # fixed in advance, not chosen from the evaluation
REFERENCES = ('Harmonic','RF_fit_robust','Hybrid_cal2','Hybrid_cal4','V1')
ALPHA = .05
L2 = .10
SEED = 42


def require(ok, msg):
    if not ok: raise ValueError(msg)


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def load_archives():
    import analyze_cross_dataset_failures as old
    import evaluate_physics_features as phy
    import analyze_signal_root_causes as prior
    data=old.load_all()
    prov=read(old.checked(phy.OUT/'provenance.json'))
    inputs=prov['inputs']
    # Verify exact source and current frozen archive hashes against the completed
    # physics study. The already verified feature CSV avoids audio re-extraction.
    for p in (Path(old.__file__),Path(phy.__file__),Path(prior.__file__)):
        rel=p.resolve().relative_to(ROOT).as_posix()
        require(rel in {str(k).replace('\\','/'):v for k,v in inputs.items()},'Missing source provenance '+rel)
        old.checked(p,{str(k).replace('\\','/'):v for k,v in inputs.items()}[rel])
    prev={str(k).replace('\\','/'):v for k,v in inputs.items()}
    for p,h in list(old.H.items()):
        if p.resolve()==(phy.OUT/'provenance.json').resolve(): continue
        rel=p.resolve().relative_to(ROOT).as_posix()
        require(prev.get(rel)==h,'Physics archive input mismatch '+rel)
    q=pd.read_csv(old.checked(phy.OUT/'window_features.csv',prov['outputs']['window_features.csv']))
    require(len(q)==2138 and not q.duplicated(['domain','filename']).any(),'Physics inventory')
    rows=[]
    for d,(v,D,S,F) in data.items():
        z=q[q.domain==d].copy(); require(z.filename.is_unique and set(z.filename)==set(v.filename),'Window IDs '+d)
        z=z.set_index('filename').loc[v.filename].reset_index()
        for k in ['label','group','stratum']:
            require(z[k].astype(str).equals(v[k].astype(str)),f'{d} {k} mismatch')
        require(z.stratum.value_counts().to_dict()==STRATA[d],'Strata '+d)
        require(np.array_equal(z.policies_wrong.to_numpy(),np.sum(D.drop(columns=old.COMP).to_numpy(bool)!=v.label.eq('drone').to_numpy()[:,None],axis=1)),'Policy parity '+d)
        for key in ('physical::relative_4500_6500','physical::spectral_flatness'):
            require(key in F,'Missing complementary feature: '+key)
        z['harmonic_margin']=S['Harmonic'].to_numpy(float)
        z['relative_highband']=F['physical::relative_4500_6500'].to_numpy(float)
        z['spectral_flatness']=F['physical::spectral_flatness'].to_numpy(float)
        require(set(REFERENCES)<=set(S) and set(REFERENCES)<=set(D),'Reference inventory '+d)
        for k in REFERENCES:
            z['ref_score::'+k]=S[k].to_numpy(float);z['ref_decision::'+k]=D[k].to_numpy(bool)
        rows.append(z)
        print(f'{d}: {len(z)} archived feature rows and decisions aligned: PASS',flush=True)
    q=pd.concat(rows,ignore_index=True)
    require(np.isfinite(q[list(dict.fromkeys(sum(MODELS.values(),[])))].to_numpy(float)).all(),'Nonfinite model inputs')
    require(q[q.domain=='DDL'].label.eq('drone').all(),'DDL must remain positive-only')
    old.checked(Path(__file__))
    return q,old


def split_groups(q):
    """Fixed metadata-only partition, separate groups, every stratum in both arms."""
    fit=[];cal=[];inventory=[]
    for d,z in q.groupby('domain',sort=True):
        groups=sorted(z.group.astype(str).unique());rng=np.random.default_rng(SEED)
        n=max(1,int(round(.30*len(groups))))
        require(len(groups)>=2,'Insufficient groups '+d)
        strata=set(z.stratum)
        for s,g in z.groupby('stratum'):
            require(g.group.nunique()>=2,f'Cannot split {d}/{s} into independent fit and calibration groups')
        for _ in range(10000):
            c=set(rng.choice(groups,n,replace=False)); mask=z.group.astype(str).isin(c)
            if set(z.loc[mask,'stratum'])==strata and set(z.loc[~mask,'stratum'])==strata: break
        else: raise ValueError('Unable to build group-disjoint calibration '+d)
        fit.append(z.loc[~mask]);cal.append(z.loc[mask])
        inventory.extend(dict(domain=d,group=str(g),split='calibration' if g in c else 'fit') for g in groups)
    f=pd.concat(fit,ignore_index=True);c=pd.concat(cal,ignore_index=True)
    require(not set(zip(f.domain,f.group))&set(zip(c.domain,c.group)),'Group leakage')
    return f,c,inventory


def weights(q):
    # Equal weight per domain, binary class, stratum within class, then recording group.
    # This prevents ITU's larger positive count and repeated recordings dominating fit.
    w=np.zeros(len(q));domains=q.domain.nunique()
    for _,z in q.groupby('domain'):
        require(z.label.eq('drone').any() and not z.label.eq('drone').all(),'Missing binary class')
        for _,cl in z.groupby(z.label.eq('drone')):
            ns=cl.stratum.nunique()
            for _,st in cl.groupby('stratum'):
                ng=st.group.nunique()
                for _,g in st.groupby('group'):
                    w[g.index]=1/(domains*2*ns*ng*len(g))
    require(np.all(w>0) and np.isclose(w.sum(),1),'Weight normalization')
    return w


def score(bundle,q):
    x=q[bundle['features']].to_numpy(float)
    if bundle['kind']=='ridge': return x[:,0]
    z=np.clip((x-np.array(bundle['center']))/np.array(bundle['scale']),-8,8)
    return z@np.array(bundle['coef'])+bundle['intercept']


def fit_model(name,q):
    keys=MODELS[name]
    if name=='ridge_only': return dict(name=name,kind='ridge',features=keys)
    x=q[keys].to_numpy(float); y=q.label.eq('drone').to_numpy(float); w=weights(q)
    # Scaling fitted only on fit groups. IQR with standard deviation fallback.
    center=np.median(x,axis=0); scale=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
    scale=np.where(scale>1e-10,scale,np.std(x,axis=0));scale=np.where(scale>1e-10,scale,1.)
    z=np.clip((x-center)/scale,-8,8);z=np.column_stack([z,np.ones(len(z))])
    def loss(b):
        s=z@b;val=np.dot(w,np.logaddexp(0,s)-y*s)+.5*L2*np.dot(b[:-1],b[:-1])
        grad=z.T@(w*(expit(s)-y));grad[:-1]+=L2*b[:-1]
        return val,grad
    opt=minimize(loss,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-12,'gtol':1e-8})
    require(opt.success and np.isfinite(opt.x).all(),'Logistic fit failed: '+str(opt.message))
    return dict(name=name,kind='logistic_margin',features=keys,center=center.tolist(),scale=scale.tolist(),coef=opt.x[:-1].tolist(),intercept=float(opt.x[-1]),l2=L2,clip=8.)


def threshold_negative(s,alpha=ALPHA):
    # Strict > threshold; descending order at index floor(alpha*N).
    # Ties make this conservative. No interpolation or optimistic tie breaking.
    s=np.asarray(s,float);require(len(s)>0 and np.isfinite(s).all(),'No calibration negatives')
    return float(np.sort(s)[::-1][min(int(np.floor(alpha*len(s))),len(s)-1)])


def calibrate(bundle,q):
    z=q.assign(score=score(bundle,q));n=z[z.label!='drone'];records=[]
    for (d,s),g in n.groupby(['domain','stratum']):
        records.append(dict(domain=d,stratum=s,windows=len(g),groups=g.group.nunique(),local_threshold=threshold_negative(g.score)))
    require(bool(records),'No calibration strata')
    threshold=max(r['local_threshold'] for r in records)
    for r in records:
        g=n[(n.domain==r['domain'])&(n.stratum==r['stratum'])]
        r['PFA_at_common_threshold']=float((g.score>threshold).mean())
        require(r['PFA_at_common_threshold']<=ALPHA+1e-12,'Calibration PFA violation')
    return {**bundle,'threshold':threshold,'decision_rule':'score > threshold','calibration_target':ALPHA,'calibration_strata':records}


def auc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float);n=y.sum();m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan


def roc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float)
    if not y.any() or y.all():return np.array([]),np.array([])
    ix=np.argsort(-s,kind='stable');a=s[ix];b=y[ix];ends=np.r_[np.flatnonzero(a[1:]!=a[:-1]),len(a)-1]
    return np.r_[0,np.cumsum(~b)[ends]/(~b).sum()],np.r_[0,np.cumsum(b)[ends]/b.sum()]


def metrics(z):
    y=z.label.eq('drone').to_numpy();p=z.decision.to_numpy(bool);s=z.score.to_numpy(float)
    pd_=float(p[y].mean()) if y.any() else np.nan;pf=float(p[~y].mean()) if (~y).any() else np.nan
    f,t=roc(y,s)
    return dict(windows=len(z),groups=z.group.nunique(),positive=int(y.sum()),negative=int((~y).sum()),TP=int((p&y).sum()),FN=int((~p&y).sum()),FP=int((p&~y).sum()) if (~y).any() else np.nan,TN=int((~p&~y).sum()) if (~y).any() else np.nan,PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,AUC=auc(y,s),PD_at_PFA5_descriptive=float(t[f<=ALPHA+1e-12].max()) if len(f) else np.nan)


def predictions(q,bundles,arm):
    rows=[];meta=q[['domain','filename','group','label','stratum']].reset_index(drop=True)
    for n,b in bundles.items():
        s=score(b,q);rows.append(meta.assign(arm=arm,model=n,score=s,decision=s>b['threshold']))
    for n in REFERENCES:
        rows.append(meta.assign(arm=arm,model=n,score=q['ref_score::'+n].to_numpy(),decision=q['ref_decision::'+n].to_numpy(bool)))
    return pd.concat(rows,ignore_index=True)


def report(p):
    rows=[];conds=[]
    for (arm,d,n),z in p.groupby(['arm','domain','model'],sort=False):
        scopes=[('combined',z)]
        if d=='SEU':scopes += [('real_background_only',z[z.stratum!='controlled_replay']),('replay_only_negative',z[z.stratum!='real_background'])]
        if d=='Svanstrom':scopes += [('ordinary_background_only',z[z.stratum!='helicopter']),('helicopter_only_negative',z[z.stratum!='background'])]
        for scope,v in scopes:rows.append(dict(arm=arm,domain=d,model=n,scope=scope,**metrics(v)))
        for s,g in z.groupby('stratum'):
            conds.append(dict(arm=arm,domain=d,model=n,stratum=s,windows=len(g),groups=g.group.nunique(),positive_rate=g.decision.mean(),positive_count=int(g.decision.sum())))
    return pd.DataFrame(rows),pd.DataFrame(conds)


def run(q):
    # No DDL fit or calibration: it has no negatives. All 4 datasets have already
    # informed research choices, so even domain-held-out results are exploratory.
    p=[];bundles={};splits=[]
    for target in (*BINARY,'DDL'):
        train=q[q.domain.isin([d for d in BINARY if d!=target])]
        fit,cal,inv=split_groups(train)
        require(target not in set(fit.domain)|set(cal.domain),'Target leaked')
        arm='domain_holdout_'+target if target!='DDL' else 'ddl_positive_transfer'
        b={n:calibrate(fit_model(n,fit),cal) for n in MODELS}
        p.append(predictions(q[q.domain==target],b,arm));bundles[arm]=b
        splits.extend(dict(arm=arm,**r) for r in inv)
    fit,cal,inv=split_groups(q[q.domain.isin(BINARY)])
    b={n:calibrate(fit_model(n,fit),cal) for n in MODELS}
    bundles['final_frozen_candidate']=b
    splits.extend(dict(arm='final_frozen_candidate',**r) for r in inv)
    # Report calibration performance separately, not as independent evaluation.
    calp=predictions(cal,b,'final_calibration_only')
    p.append(calp)
    return pd.concat(p,ignore_index=True),bundles,pd.DataFrame(splits)


def figures(p,m,c,out):
    held=m[(m.arm!='final_calibration_only')&(m.scope=='combined')]
    models=list(MODELS)+list(REFERENCES)
    fig,ax=plt.subplots(1,3,figsize=(15,6),layout='constrained')
    for a,key in zip(ax,['PD','PFA','AUC']):
        v=held.pivot(index='model',columns='domain',values=key).reindex(index=models,columns=DOMAINS)
        im=a.imshow(np.ma.masked_invalid(v.to_numpy()),vmin=0,vmax=1,cmap='viridis',aspect='auto');a.set_xticks(range(4),DOMAINS,rotation=35);a.set_yticks(range(len(models)),models if a is ax[0] else ['']*len(models));a.set_title(key)
        for i in range(len(models)):
            for j in range(4):
                x=v.iloc[i,j];a.text(j,i,f'{x:.3f}' if np.isfinite(x) else 'N/A',ha='center',va='center',fontsize=8,color='white' if np.isfinite(x) and x<.45 else 'black')
    fig.colorbar(im,ax=ax,shrink=.7);fig.suptitle('Exploratory held-domain transfer | frozen historical references');fig.savefig(out/'01_transfer_metrics.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for a,d in zip(ax,BINARY):
        for n in ['ridge_only',PRIMARY,'fusion5_ablation','Harmonic','RF_fit_robust']:
            z=p[(p.arm=='domain_holdout_'+d)&(p.model==n)];f,t=roc(z.label.eq('drone'),z.score);a.plot(f,t,label=n);r=metrics(z);a.scatter(r['PFA'],r['PD'],s=20)
        a.plot([0,1],[0,1],'--',color='gray');a.axvline(ALPHA,ls=':',color='gray');a.set(title=d,xlabel='PFA',ylabel='PD',xlim=(0,1),ylim=(0,1.02));a.legend(fontsize=7)
    fig.suptitle('Retrospective ROC curves; dots = actual frozen/calibrated thresholds');fig.savefig(out/'02_transfer_roc.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for a,d in zip(ax,['Svanstrom','SEU']):
        z=c[(c.arm=='domain_holdout_'+d)&c.model.isin(['ridge_only',PRIMARY,'fusion5_ablation','Harmonic','RF_fit_robust'])]
        v=z.pivot(index='stratum',columns='model',values='positive_rate');v.plot.bar(ax=a,rot=20);a.set(title=d,ylabel='Positive decision fraction',ylim=(0,1.05));a.legend(fontsize=7)
    fig.suptitle('Per-condition actual decisions | positive rates are PD or PFA by label');fig.savefig(out/'03_interference_and_conditions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for a,d in zip(ax,['Svanstrom','SEU']):
        z=m[(m.arm=='domain_holdout_'+d)&m.model.isin(['ridge_only',PRIMARY,'fusion5_ablation','Harmonic','RF_fit_robust'])]
        v=z.pivot(index='model',columns='scope',values='AUC');v.plot.bar(ax=a,rot=20);a.set(title=d,ylabel='AUC',ylim=(0,1.05));a.axhline(.5,ls='--',color='gray');a.legend(fontsize=7)
    fig.suptitle('Negative-class sensitivity (no relabeling)');fig.savefig(out/'04_negative_policy_sensitivity.png',dpi=150);plt.close(fig)


def selftest():
    rng=np.random.default_rng(42);rows=[]
    for d in DOMAINS:
        strata=STRATA[d]
        for st in strata:
            y=st in ('drone','MINI','PRO4','quiet_outdoor','urban_outdoor')
            for g in range(4):
                for i in range(5):
                    x=float(y)*2+rng.normal(0,.3);r=dict(domain=d,group=f'{st}_{g}',filename=f'{st}_{g}_{i}',stratum=st,label='drone' if y else 'helicopter' if st=='helicopter' else 'background',harmonic_margin=x,ridge_q25_db=x+5,ridge_support=float(expit(x)),relative_highband=float(expit(x-.5)),spectral_flatness=float(expit(-x)))
                    for n in REFERENCES:r['ref_score::'+n]=x-1;r['ref_decision::'+n]=x>1
                    rows.append(r)
    q=pd.DataFrame(rows);p,b,s=run(q);m,c=report(p)
    require(threshold_negative([1,1,1,0])==1 and threshold_negative(np.arange(20))==18,'Threshold ties/order')
    require(np.isnan(auc([1],[1])) and auc([1,0],[1,1])==.5,'ROC ties or DDL')
    require(m[m.domain=='DDL'].PFA.isna().all() and m[m.domain=='DDL'].AUC.isna().all(),'Positive only metrics')
    for arm,bb in b.items():
        for model in bb.values():require(all(x['PFA_at_common_threshold']<=ALPHA for x in model['calibration_strata']),'Calibration limit')
    for d in BINARY:
        require(d not in set(s[s.arm=='domain_holdout_'+d].domain),'Held-out leakage')
    # Synthetic fit should separate classes, even after serialization.
    z=q[q.domain=='ITU'];bb=b['final_frozen_candidate'][PRIMARY];require(auc(z.label.eq('drone'),score(bb,z))>.95,'Synthetic fit')
    require(np.array_equal(score(bb,z),score(json.loads(json.dumps(bb)),z)),'Bundle replay')
    with tempfile.TemporaryDirectory() as td:
        figures(p,m,c,Path(td));require(len(list(Path(td).glob('*.png')))==4,'Plot smoke test')
    print('Synthetic group split, calibration ties, weighted logistic, DDL, bundle replay and 4 figures: PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    require(not OUT.exists(),'Output exists; preserve or rename it before re-running')
    start=time.perf_counter();q,old=load_archives();p,b,s=run(q);m,c=report(p)
    for path,h in old.H.items():require(sha(path)==h,'Input changed '+str(path))
    OUT.mkdir(parents=True,exist_ok=False)
    p.to_csv(OUT/'window_decisions.csv',index=False);m.to_csv(OUT/'metrics.csv',index=False);c.to_csv(OUT/'condition_rates.csv',index=False);s.to_csv(OUT/'group_splits.csv',index=False)
    write(OUT/'all_bundles.json',b)
    final=dict(scope='Frozen exploratory candidate; independent validation pending',primary=PRIMARY,model=b['final_frozen_candidate'][PRIMARY],fit_calibration_groups=s[s.arm=='final_frozen_candidate'].drop(columns='arm').to_dict('records'),feature_sources={'harmonic_margin':'archived frozen Harmonic score, exact original extraction required','ridge_q25_db':'evaluate_physics_features.extract','ridge_support':'evaluate_physics_features.extract'},source_sha256={str(Path(k).relative_to(ROOT)):v for k,v in old.H.items() if Path(k).suffix=='.py'},limitations=['All four datasets informed feature choice; no independent performance claim','Calibration empirical PFA is not a guarantee on future groups','Single-channel 1s audio; no calibrated SPL or replay authenticity evidence'])
    write(OUT/'frozen_primary_candidate.json',final)
    figures(p,m,c,OUT)
    write(OUT/'provenance.json',dict(scope='bounded post-hoc development; historical reference decisions unchanged; no independent validation',primary=PRIMARY,alpha=ALPHA,l2=L2,seed=SEED,inputs={str(k.relative_to(ROOT)):v for k,v in old.H.items()},outputs={x.name:sha(x) for x in OUT.iterdir() if x.is_file()}))
    held=m[(m.arm!='final_calibration_only')&(m.scope=='combined')]
    print('\nHELD-DOMAIN TRANSFER (exploratory; no target fit/calibration)\n'+held[['domain','model','PD','PFA','BA','AUC','PD_at_PFA5_descriptive']].round(4).to_string(index=False))
    print('\nCONDITION POSITIVE RATES\n'+c[(c.arm!='final_calibration_only')].pivot(index=['domain','stratum'],columns='model',values='positive_rate').round(3).to_string())
    print('\nNEGATIVE POLICY SENSITIVITY\n'+m[(m.arm!='final_calibration_only')&(m.domain.isin(['SEU','Svanstrom']))][['domain','model','scope','PD','PFA','AUC']].round(3).to_string(index=False))
    print('\nFINAL PRIMARY MODEL (not selected from held-domain results)\n'+json.dumps(final['model'],indent=2))
    print(f'\nSaved 4 PNG figures, 4 CSV tables and frozen exploratory bundles to {OUT}; elapsed {time.perf_counter()-start:.1f}s. Original archives unchanged.',flush=True)

if __name__=='__main__':main()
