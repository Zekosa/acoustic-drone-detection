"""One-run task-aware DSP cooperation experiment. No new ML, no audio extraction.
Run next to optimize_dsp_all_domains.py after its completed study.
Uses its hash-verified feature scores and saved specialist configurations.
All existing domains are previously examined; this is exploratory development.
"""
import argparse, hashlib, json, itertools, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import optimize_dsp_all_domains as old
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'results/dsp_local_transfer_study'
OUT=ROOT/'results/task_aware_dsp'
DOMAINS=old.DOMAINS; BINARY=old.BINARY
TASKS=('background','helicopter','replay')
ARMS=('background_only','background_helicopter','background_replay','all_specialists','soft_veto')
ALPHA=.05; BAND=.25
EXPECTED={'ITU':(674,150),'Svanstrom':(300,590),'SEU':(112,112),'DDL':(200,0)}
req=old.req; sha=old.sha; read=old.read; write=old.write

def load():
    p=read(SRC/'provenance.json'); h={SRC/'provenance.json':sha(SRC/'provenance.json')}
    for n in ('window_features.csv','optimized_fold_bundles.json','specialized_fold_bundles.json','specialized_decisions.csv','window_decisions.csv','candidate_catalog.json','group_folds.csv'):
        f=SRC/n; req(sha(f)==p['outputs'][n],'Archive hash mismatch: '+n); h[f]=sha(f)
    f=Path(old.__file__).resolve(); req(p['inputs'][str(f.relative_to(ROOT))]==sha(f),'Prior optimizer changed');h[f]=sha(f)
    q=pd.read_csv(SRC/'window_features.csv',float_precision='round_trip');b=read(SRC/'optimized_fold_bundles.json');s=read(SRC/'specialized_fold_bundles.json');cat=read(SRC/'candidate_catalog.json')
    req(len(q)==2138 and not q.duplicated(['domain','filename']).any(),'Window inventory');req(set(q.domain)==set(DOMAINS),'Domain inventory');req(set(q.fold)=={0,1,2},'Fold inventory')
    req(set(cat)==set(old.CAT)==set(old.NEW),'Feature catalog mismatch');req(cat==json.loads(json.dumps(old.CAT)),'Catalog metadata mismatch')
    for d,z in q.groupby('domain'):
        y=z.label.eq('drone');req((int(y.sum()),int((~y).sum()))==EXPECTED[d],'Class inventory '+d);req(z.groupby('group').fold.nunique().max()==1,'Group leakage '+d)
    folds=pd.read_csv(SRC/'group_folds.csv');a=q[['domain','group','fold']].drop_duplicates().astype(str).sort_values(['domain','group']).reset_index(drop=True);c=folds.astype(str).sort_values(['domain','group']).reset_index(drop=True);req(a.equals(c),'Fold manifest mismatch')
    req(np.isfinite(q[old.NEW].to_numpy(float)).all(),'Nonfinite feature')
    # Verify all 15 chosen source/rotation specialist configurations against archived held-out decisions.
    sp=pd.read_csv(SRC/'specialized_decisions.csv',float_precision='round_trip');wp=pd.read_csv(SRC/'window_decisions.csv',float_precision='round_trip')
    for k in range(3):
        for task,d in [('background','ITU'),('background','Svanstrom'),('background','SEU'),('helicopter','Svanstrom'),('replay','SEU')]:
            v=source_bundle(b,s,d,k,task);z=task_rows(q[(q.domain==d)&(q.fold==k)],task);score=old.score(z,v['model']);pred=score>v['threshold']
            if d=='ITU':a=wp[(wp.source==d)&(wp.target==d)&(wp.fold==k)&(wp.family=='harmonic')&(wp.arm=='optimized')]
            else:a=sp[(sp.domain==d)&(sp.fold==k)&(sp.scope==v['scope'])&(sp.family==v['family'])]
            req(a.filename.is_unique and set(a.filename)==set(z.filename),'Specialist archived IDs');a=a.set_index('filename').loc[z.filename];req(np.allclose(score,a.score,rtol=1e-10,atol=1e-10),'Specialist archived score parity');req(np.array_equal(pred,as_bool(a.decision)),'Specialist archived decision parity')
    return q,b,s,cat,h

def as_bool(s):
    a=pd.Series(s).astype(str).str.lower();req(a.isin(['true','false','1','0','1.0','0.0']).all(),'Nonbinary value');return a.isin(['true','1','1.0']).to_numpy()

def task_rows(q,task):
    neg={'background':['background','real_background'],'helicopter':['helicopter'],'replay':['controlled_replay']}[task]
    return q[q.label.eq('drone')|q.stratum.isin(neg)]

def source_bundle(b,s,d,k,task):
    if d=='ITU':
        req(task=='background','Unavailable ITU specialist');v=[x for x in b if x['source']==d and x['fold']==k and x['family']=='harmonic' and x['arm']=='optimized']
    else:
        scope={'background':'drone_vs_background','helicopter':'drone_vs_helicopter','replay':'drone_vs_replay'}[task];family={'background':'harmonic','helicopter':'fusion','replay':'spectral_temporal'}[task]
        v=[x for x in s if x['source']==d and x['fold']==k and x['scope']==scope and x['family']==family]
    req(len(v)==1,f'Missing specialist {d} {k} {task}');return v[0]

def build_bank(q,b,s,sources,k):
    bank={}
    for task in TASKS:
        ds=[d for d in sources if task=='background' or (task=='helicopter' and d=='Svanstrom') or (task=='replay' and d=='SEU')];bank[task]=[]
        for d in ds:
            v=source_bundle(b,s,d,k,task);fit=task_rows(q[(q.domain==d)&(q.fold==(k+2)%3)],task);cal=task_rows(q[(q.domain==d)&(q.fold==(k+1)%3)],task)
            req(not set(fit.group)&set(cal.group),'Group leakage');f=old.score(fit,v['model']);c=old.score(cal,v['model']);t,details=old.calibrate(cal,c);req(np.isclose(t,v['threshold'],rtol=1e-10,atol=1e-10),'Archived specialist calibration mismatch');scale=max(float(np.quantile(f,.75)-np.quantile(f,.25)),1e-9)
            bank[task].append(dict(source=d,model=v['model'],center=float(v['threshold']),scale=scale,source_family=v['family'],fit_groups=int(fit.group.nunique()),cal_groups=int(cal.group.nunique())))
    req(bool(bank['background']),'No background specialist');return bank

def branch_scores(q,bank):
    # Equal contribution from available background experts, no knowledge of the target class/stratum.
    return {task:np.median(np.stack([(old.score(q,z['model'])-z['center'])/z['scale'] for z in experts]),axis=0) for task,experts in bank.items() if experts}

def use_tasks(arm,branch):
    desired={'background_only':['background'],'background_helicopter':['background','helicopter'],'background_replay':['background','replay'],'all_specialists':list(TASKS),'soft_veto':list(TASKS)}[arm]
    return [t for t in desired if t in branch]

def combined(branch,tasks,arm='all_specialists'):
    if arm=='soft_veto':
        # Fixed, bounded one-sided penalty: weak evidence does not become an absolute rejection.
        # No tuning against evaluation results; no positive evidence boost from interference specialists.
        v=branch['background'].copy()
        for t in tasks:
            if t!='background':v-=.5*np.clip(-branch[t],0.,2.)
        return v
    return np.min(np.stack([branch[t] for t in tasks]),axis=0)

def calibration(q,s):
    s=np.asarray(s,float);rows=[]
    for (d,st),z in q.assign(_s=s).loc[q.label.ne('drone')].groupby(['domain','stratum']):
        t=old.threshold(z._s);rows.append(dict(domain=d,stratum=st,windows=len(z),groups=int(z.group.nunique()),local_threshold=t))
    req(bool(rows),'No negatives for common calibration');t=max(0.,max(x['local_threshold'] for x in rows))
    for x in rows:
        z=q.domain.eq(x['domain'])&q.stratum.eq(x['stratum'])&q.label.ne('drone');x['PFA']=float(np.mean(s[z]>t));req(x['PFA']<=ALPHA+1e-12,'Calibration failed')
    return float(t),rows

def evaluate(q,b,s):
    predictions=[];branches=[];bundles=[]
    for target in DOMAINS:
        modes={'pooled_group_held_out':list(BINARY),'leave_domain_out':[d for d in BINARY if d!=target]}
        if target in BINARY:modes['local']=[target]
        else:del modes['leave_domain_out'] # identical to pooled for DDL
        for mode,sources in modes.items():
            for k in range(3):
                ev=q[(q.domain==target)&(q.fold==k)];cal=q[q.domain.isin(sources)&(q.fold==(k+1)%3)];fit=q[q.domain.isin(sources)&(q.fold==(k+2)%3)]
                ids=lambda z:set(zip(z.domain,z.group.astype(str)))
                req(not (ids(ev)&ids(cal) or ids(ev)&ids(fit) or ids(fit)&ids(cal)),'Evaluation leakage');bank=build_bank(q,b,s,sources,k);c=branch_scores(cal,bank);e=branch_scores(ev,bank)
                base=ev[['domain','filename','group','stratum','label','fold']].copy();base['mode']=mode
                for task,a in e.items():
                    z=base.copy();z['branch']=task;z['score']=a;z['pass_at_zero']=a>0;branches.append(z)
                for arm in ARMS:
                    ts=use_tasks(arm,c);x=combined(c,ts,arm);v=combined(e,ts,arm);t,details=calibration(cal,x);p=v>t
                    z=base.copy();z['arm']=arm;z['active_tasks']='+'.join(ts);z['score']=v;z['threshold']=t;z['decision']=p;z['uncertain']=np.abs(v-t)<=BAND;z['strict_zero_decision']=v>0;predictions.append(z)
                    bundles.append(dict(target=target,mode=mode,fold=k,arm=arm,sources=sources,active_tasks=ts,bank=bank,threshold=t,calibration=details))
            print(f'{target} {mode}: 3 rotations complete; specialists available: {list(e)}',flush=True)
        # Frozen historical reference on the same folds; uncertainty is not defined.
        z=q[q.domain==target]
        for ref in ('Harmonic','ACF','Temporal','V1'):
            a=z[['domain','filename','group','stratum','label','fold']].copy();a['mode']='frozen';a['arm']=ref;a['active_tasks']='historical';a['score']=z['ref::'+ref].to_numpy(float);a['threshold']=np.nan;a['decision']=as_bool(z['decision::'+ref]);a['uncertain']=False;a['strict_zero_decision']=a.decision;predictions.append(a)
    return pd.concat(predictions,ignore_index=True),pd.concat(branches,ignore_index=True),bundles

def reports(p,br):
    rows=[];conds=[];ab=[];pair=[];unc=[]
    keys=['domain','mode','arm']
    for key,z in p.groupby(keys):
        base=dict(zip(keys,key));rows.append(dict(**base,**old.metrics(z)))
        for st,g in z.groupby('stratum'):
            conds.append(dict(**base,stratum=st,label=g.label.iloc[0],windows=len(g),positive_rate=float(g.decision.mean())))
        if key[1]!='frozen':
            y=z.label.eq('drone');u=z.uncertain;d=z.decision;dec=~u
            unc.append(dict(**base,coverage=float(dec.mean()),uncertain_drone_fraction=float(u[y].mean()) if y.any() else np.nan,uncertain_negative_fraction=float(u[~y].mean()) if (~y).any() else np.nan,confident_PD=float((d&dec)[y].mean()) if y.any() else np.nan,confident_PFA=float((d&dec)[~y].mean()) if (~y).any() else np.nan,selective_PD=float(d[y&dec].mean()) if (y&dec).any() else np.nan,selective_PFA=float(d[~y&dec].mean()) if (~y&dec).any() else np.nan))
    for (d,mode),z in p[p['mode']!='frozen'].groupby(['domain','mode']):
        r=z[z.arm=='background_only'].set_index('filename');y=r.label.eq('drone').to_numpy();base=r.decision.to_numpy(bool)
        for arm in ARMS[1:]:
            a=z[z.arm==arm].set_index('filename').loc[r.index];v=a.decision.to_numpy(bool)
            ab.append(dict(domain=d,mode=mode,arm=arm,drone_lost=int((y&base&~v).sum()),drone_recovered=int((y&~base&v).sum()),false_alarms_removed=int((~y&base&~v).sum()),false_alarms_added=int((~y&~base&v).sum())))
            # Same branch-zero operating point: isolates veto effect without global recalibration.
            for st in r.stratum.unique():
                m=r.stratum.eq(st).to_numpy();x=r.strict_zero_decision.to_numpy(bool);w=a.strict_zero_decision.to_numpy(bool);req(not np.any(w&~x),'Veto cannot add detections at same zero point');pair.append(dict(domain=d,mode=mode,arm=arm,stratum=st,label=r.loc[m,'label'].iloc[0],windows=int(m.sum()),background_pass=int((m&x).sum()),removed_by_veto=int((m&x&~w).sum())))
    branch=br.groupby(['domain','mode','branch','stratum','label']).agg(windows=('filename','size'),pass_rate=('pass_at_zero','mean'),median_score=('score','median')).reset_index()
    return tuple(map(pd.DataFrame,(rows,conds,ab,pair,unc))),branch

def intervals(p,reps=400):
    rng=np.random.default_rng(20261214);rows=[]
    for (d,mode,arm),a in p[(p['mode']!='frozen')&p.arm.isin(['all_specialists','soft_veto'])].groupby(['domain','mode','arm']):
        z=p[(p.domain==d)&(p['mode']==mode)]
        a=a.set_index('filename');r=z[z.arm=='background_only'].set_index('filename').loc[a.index];y=a.label.eq('drone').to_numpy();v=a.decision.to_numpy(bool);w=r.decision.to_numpy(bool);s=a.score.to_numpy(float);t=r.score.to_numpy(float);f=a.fold.to_numpy();blocks=[]
        for k in range(3):
            g=a.group.astype(str).to_numpy();blocks.append([np.flatnonzero((f==k)&(g==gg)) for gg in np.unique(g[f==k])])
        vals=[]
        for _ in range(reps):
            ix=np.concatenate([bb[j] for bb in blocks for j in rng.integers(0,len(bb),len(bb))]);yy=y[ix];dp=float(v[ix][yy].mean()-w[ix][yy].mean()) if yy.any() else np.nan;df=float(v[ix][~yy].mean()-w[ix][~yy].mean()) if (~yy).any() else np.nan;av=[];wt=[]
            for k in range(3):
                j=ix[f[ix]==k];n=int(y[j].sum()*(~y[j]).sum())
                if n:av.append(old.auc(y[j],s[j])-old.auc(y[j],t[j]));wt.append(n)
            vals.append([dp,df,float(np.average(av,weights=wt)) if wt else np.nan])
        x=np.array(vals);row=dict(domain=d,mode=mode,arm=arm)
        for i,k in enumerate(['delta_PD','delta_PFA','delta_AUC']):
            a=x[np.isfinite(x[:,i]),i];row[k+'_valid']=len(a);row[k+'_lo'],row[k+'_hi']=np.quantile(a,[.025,.975]) if len(a) else (np.nan,np.nan)
        rows.append(row)
    return pd.DataFrame(rows)

def figures(m,c,ab,pr,u,br,out):
    # 1. Complete model comparison.
    fig,ax=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    for i,mode in enumerate(('pooled_group_held_out','leave_domain_out')):
        for j,k in enumerate(('PD','PFA','AUC_fold_weighted')):
            a=ax[i,j];z=m[(m['mode']==mode)&m.domain.isin(BINARY)];v=z.pivot(index='domain',columns='arm',values=k).reindex(index=BINARY,columns=ARMS);v.plot.bar(ax=a,rot=0,legend=i==0 and j==0);a.set(ylim=(0,1),title=mode+' | '+k,xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'01_architecture_metrics.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for a,(d,mode) in zip(ax.flat,itertools.product(('Svanstrom','SEU'),('local','pooled_group_held_out'))):
        z=c[(c.domain==d)&(c['mode']==mode)];z.pivot(index='stratum',columns='arm',values='positive_rate').reindex(columns=ARMS).plot.bar(ax=a,rot=20,legend=a is ax[0,0]);a.set(ylim=(0,1),title=d+' | '+mode,xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'02_condition_rates.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for a,d in zip(ax,BINARY):
        z=br[(br.domain==d)&(br['mode']=='pooled_group_held_out')];v=z.pivot(index='stratum',columns='branch',values='pass_rate').reindex(columns=TASKS);v.plot.bar(ax=a,rot=25,legend=a is ax[0]);a.set(ylim=(0,1),title=d+' | individual branch pass rate',xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'03_specialist_cross_rejection.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for a,d in zip(ax,BINARY):
        z=pr[(pr.domain==d)&(pr['mode']=='pooled_group_held_out')];z=z.assign(removed_fraction=z.removed_by_veto/z.windows);z.pivot(index='stratum',columns='arm',values='removed_fraction').plot.bar(ax=a,rot=25,legend=a is ax[0]);a.set(ylim=(0,1),title=d+' | zero-point veto removals',xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'04_veto_cost.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for a,k in zip(ax,('coverage','uncertain_drone_fraction','uncertain_negative_fraction')):
        z=u[(u['mode']=='pooled_group_held_out')&u.domain.isin(BINARY)];z.pivot(index='domain',columns='arm',values=k).reindex(index=BINARY,columns=ARMS).plot.bar(ax=a,rot=0,legend=a is ax[0]);a.set(ylim=(0,1),title=k,xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'05_uncertainty.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for a,k in zip(ax,('PD','PFA','AUC_fold_weighted')):
        z=m[((m['mode']=='pooled_group_held_out')&(m.arm=='all_specialists'))|((m['mode']=='leave_domain_out')&(m.arm=='all_specialists'))|((m['mode']=='frozen')&m.arm.isin(['Harmonic','V1']))].copy();z['name']=np.where(z['mode']=='frozen',z.arm,z['mode']);v=z.pivot(index='domain',columns='name',values=k).reindex(index=DOMAINS);v.plot.bar(ax=a,rot=0,legend=a is ax[0]);a.set(ylim=(0,1),title=k,xlabel='');a.grid(axis='y',alpha=.2)
    fig.savefig(out/'06_historical_comparison.png',dpi=150);plt.close(fig)

def selftest():
    # Direct constructed evidence: background gate passes drone + replay; replay gate rejects replay,
    # but also rejects one real drone. Ensure cost and benefit are counted separately.
    q=pd.DataFrame(dict(domain=['SEU']*4,stratum=['quiet_outdoor','urban_outdoor','controlled_replay','real_background'],label=['drone','drone','background','background'],group=['a','b','c','d']))
    b={'background':np.array([2.,2.,2.,-2.]),'replay':np.array([2.,-2.,-2.,2.])};req(np.array_equal(combined(b,use_tasks('all_specialists',b))>0,[True,False,False,False]),'Veto logic');req(calibration(q,np.array([2.,2.,.5,-1.]))[0]==.5,'Strict threshold');req(use_tasks('all_specialists',b)==['background','replay'],'Unavailable task handling');req(np.array_equal(combined(b,['background','replay'],'soft_veto'),[2.,1.,1.,-2.]),'Soft penalty logic')
    # Small complete synthetic archive, using the same structure as the archived bundles.
    rows=[];bb=[];ss=[];strata={'ITU':[('drone','drone'),('background','background')],'Svanstrom':[('drone','drone'),('background','background'),('helicopter','helicopter')],'SEU':[('quiet_outdoor','drone'),('urban_outdoor','drone'),('real_background','background'),('controlled_replay','background')],'DDL':[('MINI','drone'),('PRO4','drone')]}
    for d,st in strata.items():
        for k in range(3):
            for j,(st_,lab) in enumerate(st):
                r=dict(domain=d,fold=k,group=f'{st_}_{k}',stratum=st_,label=lab,filename=f'{st_}_{k}',x=1. if lab=='drone' else -1.)
                for ref in ('Harmonic','ACF','Temporal','V1'):r['ref::'+ref]=r['x'];r['decision::'+ref]=lab=='drone'
                rows.append(r)
            model=old.single('x');v=dict(source=d,fold=k,model=model,threshold=-1.)
            if d=='ITU':bb.append(dict(**v,family='harmonic',arm='optimized'))
            if d in ('SEU','Svanstrom'):
                ss.append(dict(**v,scope='drone_vs_background',family='harmonic'));ss.append(dict(**v,scope='drone_vs_replay' if d=='SEU' else 'drone_vs_helicopter',family='spectral_temporal' if d=='SEU' else 'fusion'))
    q=pd.DataFrame(rows);p,br,bund=evaluate(q,bb,ss);(m,c,ab,pr,u),br=reports(p,br);req((m.PD==1).all() and (m.loc[m.domain!='DDL','PFA']==0).all(),'Synthetic benchmark');req(m[m.domain=='DDL'].PFA.isna().all(),'DDL no negatives');req(len(intervals(p,10))==20,'Bootstrap inventory')
    with tempfile.TemporaryDirectory() as td:figures(m,c,ab,pr,u,br,Path(td));req(len(list(Path(td).glob('*.png')))==6,'Plot inventory')
    print('Synthetic strict/soft gate logic, unavailable specialists, group exclusion, thresholds, metrics, bootstrap and six plots: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();start=time.perf_counter();selftest()
    if args.self_test:return
    req(not OUT.exists(),'Output exists; preserve or rename before rerunning');q,b,s,cat,h=load();print(f'{len(q)} cached windows; archive checks and specialist score/decision replay: PASS',flush=True)
    p,br,bund=evaluate(q,b,s);(m,c,ab,pr,u),br=reports(p,br);ci=intervals(p)
    for f,v in h.items():req(sha(f)==v,'Input changed: '+str(f))
    OUT.mkdir(parents=True,exist_ok=False)
    tables={'metrics':m,'condition_rates':c,'ablation_counts':ab,'fixed_zero_veto_counts':pr,'uncertainty':u,'branch_condition_rates':br,'paired_group_bootstrap':ci,'window_decisions':p}
    for n,z in tables.items():z.to_csv(OUT/(n+'.csv'),index=False)
    write(OUT/'fold_architectures.json',bund);write(OUT/'candidate_catalog.json',cat);figures(m,c,ab,pr,u,br,OUT)
    write(OUT/'provenance.json',dict(scope='exploratory task-aware DSP only; prior inspected datasets; no fifth dataset; no retraining or audio processing',architecture='background median across available source experts; minimum with available veto scores, or fixed soft penalty 0.5*clip(-specialist,0,2) per available interference branch; max(0, empirical 5% calibration threshold) across negative source strata; no target label/stratum routing',normalization='archived specialist threshold center and fit-group IQR scale; fixed zero-point veto ablation; abstention band +/-0.25 around final threshold is illustrative',bootstrap='400 paired group resamples within fixed evaluation folds, conditional on configurations, unadjusted',inputs={str(f.relative_to(ROOT)):v for f,v in h.items()},script_sha256=sha(Path(__file__)),outputs={f.name:sha(f) for f in OUT.iterdir()}))
    cols=['domain','mode','arm','PD','PFA','BA','AUC_fold_weighted'];print('\nALL ARCHITECTURES\n'+m[cols].round(4).to_string(index=False));print('\nSPECIALIST PASS RATES\n'+br.round(4).to_string(index=False));print('\nACTUAL ABLATION COUNTS (separately calibrated)\n'+ab.to_string(index=False));print('\nSAME ZERO-POINT VETO COUNTS\n'+pr.to_string(index=False));print('\nPAIRED STRICT/SOFT VS BACKGROUND BOOTSTRAP\n'+ci.round(4).to_string(index=False));print('\nUNCERTAINTY (illustrative, not calibrated confidence)\n'+u.round(4).to_string(index=False));print('\nSELECTED SPECIALISTS (archived, fold-specific)')
    for z in bund:
        if z['mode']=='pooled_group_held_out' and z['target']=='SEU' and z['arm']=='all_specialists':
            print('Fold',z['fold'],json.dumps(z['bank'],sort_keys=True));
            for t,experts in z['bank'].items():
                for e in experts:
                    if e['model']['kind']=='single':print(t,e['source'],cat[e['model']['column']])
    print(f'\nSaved {len(tables)} CSV tables and 6 PNG figures to {OUT}; elapsed {time.perf_counter()-start:.1f}s. No original archive modified.')
if __name__=='__main__':main()
