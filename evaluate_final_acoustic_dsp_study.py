"""Final exploratory DSP audit; single run, no downloads or ML fitting.
Uses evaluate_joint_acoustic_estimation.py and its verified local audio loaders.
All real domains have influenced development. No blind-test or deployment claim.
Original outputs untouched. Run from existing repository root.
"""
from pathlib import Path
import argparse, hashlib, json, time, tempfile, platform, zipfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import evaluate_joint_acoustic_estimation as j

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/final_acoustic_dsp_study'
F=j.F; DF=j.DF; EPS=j.EPS; SEED=20261214; ALPHA=.05
BANDS={'low':(80,300),'mid':(500,1500),'high':(4500,6500),'wide':(80,9000)}
MASK={k:(F>=a)&(F<=b) for k,(a,b) in BANDS.items()}
SINGLE=['V1','Harmonic','high_original','local_margin','source_fraction','candidate_fraction','raw_high_db','residual_high_db','raw_high_relative','residual_high_relative','raw_mid_relative','residual_mid_relative']
# Fixed a priori comparison set; no search, sign flips or feature selection.
FUSION={'local_plus_absolute':('local_margin','raw_high_db'), 'local_plus_relative':('local_margin','raw_high_relative'), 'local_plus_residual_relative':('local_margin','residual_high_relative')}
CAL=['V1','Harmonic','high_original','local_margin','source_fraction','candidate_fraction','raw_high_db','raw_high_relative','residual_high_relative']+list(FUSION)

def req(x,msg):
    if not x: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(p,h,expected=None):
    p=Path(p).resolve();z=sha(p);req(expected is None or z==expected,'Hash mismatch '+str(p));req(p not in h or h[p]==z,'Input changed '+str(p));h[p]=z;return p

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def components(p):
    """Exactly the prior local decomposition, plus ungated candidate diagnostic.
    Residual is unexplained observed power, NOT a known background PSD.
    """
    loc=j.local_floor(p);s,f0,mask,n=j.harmonic_evidence(p,loc)
    candidate=np.where(mask,np.maximum(p-loc,0.),0.)
    src=candidate if s>0 else np.zeros_like(p);res=p-src
    total=float(p.sum()*DF);sp=float(src.sum()*DF);rp=float(res.sum()*DF)
    row=dict(local_margin=s,candidate_hz=f0,supported_harmonics=n,source_fraction=sp/max(total,EPS),candidate_fraction=float(candidate.sum()*DF)/max(total,EPS),raw_power=total,source_power=sp,residual_power=rp)
    for name,m in MASK.items():
        for part,z,t in [('raw',p,total),('source',src,sp),('residual',res,rp)]:
            v=float(z[m].sum()*DF);row[f'{part}_{name}_db']=10*np.log10(max(v,EPS));row[f'{part}_{name}_relative']=v/max(t,EPS)
    req(np.isfinite(list(row.values())).all(),'Nonfinite component')
    req(np.all(src>=0) and np.all(res>=0) and np.allclose(src+res,p,rtol=1e-12,atol=EPS),'Conservation')
    req(np.array_equal(p[MASK['high']],res[MASK['high']]),'Historical mask unexpectedly reaches high band')
    return row

def auc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float);n=y.sum();m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan

def roc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float)
    if not y.any() or y.all():return np.array([]),np.array([])
    order=np.argsort(-s,kind='stable');a=s[order];b=y[order];end=np.r_[np.flatnonzero(a[1:]!=a[:-1]),len(a)-1]
    return np.r_[0,np.cumsum(~b)[end]/(~b).sum()],np.r_[0,np.cumsum(b)[end]/b.sum()]

def stats(z,score,decision=None):
    y=z.label.eq('drone').to_numpy();s=np.asarray(score,float);n=int(y.sum());m=len(y)-n;f,t=roc(y,s)
    row=dict(windows=len(z),groups=z.group.nunique(),positive_groups=z.loc[y,'group'].nunique(),negative_groups=z.loc[~y,'group'].nunique(),AUC=auc(y,s),PD5_retrospective=float(t[f<=ALPHA+1e-12].max()) if len(f) else np.nan,PD=np.nan,PFA=np.nan,BA=np.nan,PD_group_macro=np.nan,PFA_group_macro=np.nan)
    if decision is not None:
        d=np.asarray(decision,bool);pd_=float(d[y].mean()) if n else np.nan;pf=float(d[~y].mean()) if m else np.nan
        g=z[['label','group']].assign(d=d).groupby(['label','group']).d.mean();gg=g.index.get_level_values(0)=='drone'
        row.update(TP=int(d[y].sum()) if n else np.nan,FP=int(d[~y].sum()) if m else np.nan,PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,PD_group_macro=float(g[gg].mean()) if gg.any() else np.nan,PFA_group_macro=float(g[~gg].mean()) if (~gg).any() else np.nan)
    return row

def describe(q):
    met=[];dist=[];groups=[]
    for (scope,dom),z in q.groupby(['scope','domain'],sort=True):
        for c in SINGLE:
            d=z[c].to_numpy()>0 if c in ['V1','Harmonic','high_original','local_margin'] else None
            met.append(dict(scope=scope,domain=dom,feature=c,**stats(z,z[c],d)))
            for st,v in z.groupby('stratum'):
                x=v[c].to_numpy(float);lo,md,hi=np.quantile(x,[.25,.5,.75]);dist.append(dict(scope=scope,domain=dom,stratum=st,feature=c,windows=len(v),groups=v.group.nunique(),q25=lo,median=md,q75=hi))
        for (g,st,label),v in z.groupby(['group','stratum','label']):
            groups.append(dict(scope=scope,domain=dom,group=g,stratum=st,label=label,windows=len(v),**{c:float(v[c].median()) for c in SINGLE},local_positive=float((v.local_margin>0).mean())))
    return pd.DataFrame(met),pd.DataFrame(dist),pd.DataFrame(groups)

def threshold(x):
    s=np.sort(np.asarray(x,float));req(len(s)>0,'Empty reference');return float(s[len(s)-int(np.floor(ALPHA*len(s)+1e-12))-1])

def prepare(cal,ev,arm):
    """Fixed equal-weight score combination, standardization fitted only on calibration negatives."""
    if arm not in FUSION:return cal[arm].to_numpy(float),ev[arm].to_numpy(float),{}
    bg=cal[cal.label.ne('drone')&cal.stratum.isin(['background','real_background'])];req(len(bg)>0,'Missing ordinary calibration background')
    pars={};a=[];b=[]
    for c in FUSION[arm]:
        x=bg[c].to_numpy(float);l,m,u=np.quantile(x,[.25,.5,.75]);scale=max(float((u-l)/1.349),float(np.std(x))*.1,1e-9);pars[c]=[float(m),scale]
        a.append(np.clip((cal[c].to_numpy(float)-m)/scale,-20,20));b.append(np.clip((ev[c].to_numpy(float)-m)/scale,-20,20))
    return np.mean(a,axis=0),np.mean(b,axis=0),pars

def calibrated(q):
    q=q[q.scope=='archive'].copy();binary=[d for d,z in q.groupby('domain') if z.label.eq('drone').any() and z.label.ne('drone').any()];sources=q[q.domain.isin(binary)];pred=[];params=[]
    def run(cal,ev,protocol,dom,fold):
        req(not(set(zip(cal.domain,cal.group))&set(zip(ev.domain,ev.group))),'Calibration overlap');neg=cal.label.ne('drone').to_numpy()
        req(neg.any(),'No negative calibration')
        for arm in CAL:
            sc,se,pars=prepare(cal,ev,arm);cuts={}
            # Worst observed reference tail across source domains and negative strata.
            for (d,st),ix in cal[neg].groupby(['domain','stratum']).groups.items():
                loc=cal.index.get_indexer(ix);cuts[f'{d}|{st}']=threshold(sc[loc]);req((sc[loc]>cuts[f'{d}|{st}']).mean()<=ALPHA+1e-12,'Reference tail')
            th=max(cuts.values());p=ev[['domain','filename','group','label','stratum']].copy();p['protocol']=protocol;p['fold']=str(fold);p['arm']=arm;p['score']=se;p['decision']=se>th;pred.append(p)
            params.append(dict(protocol=protocol,domain=dom,fold=str(fold),arm=arm,threshold=th,normalization=json.dumps(pars),reference_thresholds=json.dumps(cuts),cal_groups=json.dumps(sorted({f'{d}|{g}' for d,g in zip(cal.domain,cal.group)})),eval_groups=json.dumps(sorted({f'{d}|{g}' for d,g in zip(ev.domain,ev.group)}))))
    for dom,z in q.groupby('domain'):
        req(z.groupby('group').fold.nunique().max()==1,'Group fold mismatch')
        if dom in binary:
            for fold in sorted(z.fold.unique()):run(z[z.fold!=fold],z[z.fold==fold],'local_group_calibration',dom,fold)
        run(sources[sources.domain!=dom],z,'leave_domain_out_calibration',dom,'external')
    p=pd.concat(pred,ignore_index=True);out=[];cond=[]
    for (protocol,dom,arm),z in p.groupby(['protocol','domain','arm']):
        req(z.filename.is_unique,'Duplicate prediction');row=stats(z,z.score,z.decision);av=[];w=[]
        for _,v in z.groupby('fold'):
            n=v.label.eq('drone').sum();m=len(v)-n
            if n*m:av.append(auc(v.label.eq('drone'),v.score));w.append(n*m)
        row['AUC_fold_weighted']=float(np.average(av,weights=w)) if w else np.nan
        # Across local folds, normalized scores may use different scales.
        row.pop('AUC');row.pop('PD5_retrospective');out.append(dict(protocol=protocol,domain=dom,arm=arm,**row))
        for st,v in z.groupby('stratum'):cond.append(dict(protocol=protocol,domain=dom,arm=arm,stratum=st,windows=len(v),groups=v.group.nunique(),positive_rate=float(v.decision.mean())))
    return pd.DataFrame(out),pd.DataFrame(cond),p,pd.DataFrame(params)

def boot(q,reps=400):
    """Paired whole-recording-group resampling; descriptive, not selection-adjusted."""
    rng=np.random.default_rng(SEED);rows=[];pairs=[('local_margin','Harmonic'),('local_margin','V1'),('residual_high_relative','raw_high_relative'),('source_fraction','candidate_fraction')]
    for (scope,dom),z in q.groupby(['scope','domain']):
        z=z.reset_index(drop=True);y=z.label.eq('drone').to_numpy()
        if not y.any() or y.all():continue
        # Keep whole groups intact even if labels or strata are mixed.
        groups=[v.index.to_numpy() for _,v in z.groupby('group')]
        draws=[]
        for _ in range(reps):
            ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
            if y[ix].any() and not y[ix].all():draws.append(ix)
        req(len(draws)>0,'No valid group bootstrap draws')
        for a,b in pairs:
            x=z[a].to_numpy();w=z[b].to_numpy();d=np.array([auc(y[ix],x[ix])-auc(y[ix],w[ix]) for ix in draws]);lo,hi=np.nanquantile(d,[.025,.975]);rows.append(dict(scope=scope,domain=dom,feature=a,reference=b,delta=auc(y,x)-auc(y,w),lo=lo,hi=hi,reps=len(draws),positive_groups=z.loc[y,'group'].nunique(),negative_groups=z.loc[~y,'group'].nunique()))
    return pd.DataFrame(rows)

def subset_audit(q,manifest,selection):
    """Same group / same timestamp controls, not independent samples."""
    arc=q[(q.scope=='archive')&(q.domain=='UaVirBASE')].copy();nat=q[q.scope=='natural'].copy();req(len(nat)>0,'No natural windows')
    meta=manifest[['filename','group','start_seconds']];arc=arc.merge(meta,on=['filename','group'],how='left',validate='one_to_one',suffixes=('','_manifest'));arc['start_seconds']=arc.pop('start_seconds_manifest') if 'start_seconds_manifest' in arc else arc.start_seconds
    req(arc.start_seconds.notna().all(),'Missing archive timestamps');selected=arc[arc.group.isin(nat.group)].copy()
    matched=selected.merge(nat,on=['group','start_seconds'],suffixes=('_archive','_natural'),validate='one_to_one')
    req(len(matched)>0,'No exact timestamp matches')
    for c in ['local_margin','source_fraction','raw_high_db','residual_high_relative','V1','Harmonic','high_original']:
        np.testing.assert_allclose(matched[c+'_archive'],matched[c+'_natural'],rtol=1e-9,atol=1e-7,err_msg='Matched waveform score '+c)
    mask=arc.set_index(['group','start_seconds']).index.isin(pd.MultiIndex.from_frame(matched[['group','start_seconds']]));matched_arc=arc[mask]
    rows=[]
    for name,z in [('full_archive',arc),('archive_selected_groups',selected),('archive_other_groups',arc[~arc.group.isin(nat.group)]),('archive_exact_eligible_matches',matched_arc),('natural_eligible',nat)]:
        for c in ['local_margin','V1','Harmonic','high_original','raw_high_relative']:
            rows.append(dict(subset=name,feature=c,**stats(z,z[c],z[c]>0 if c!='raw_high_relative' else None)))
    geom=nat.merge(selection[['group','distance_m','height_m']],on='group',how='left',validate='many_to_one');geo=[]
    for (dist,height),z in geom[geom.label.eq('drone')].groupby(['distance_m','height_m']):
        for c in ['local_margin','V1','Harmonic']:
            geo.append(dict(distance_m=dist,height_m=height,feature=c,windows=len(z),groups=z.group.nunique(),PD=float((z[c]>0).mean()),median=float(z[c].median())))
    return pd.DataFrame(rows),pd.DataFrame(geo),matched[['group','start_seconds','filename_archive','filename_natural']]

def synthetic_controls():
    """PSD-domain invariance and residual interpretation, not a deployment simulation."""
    rng=np.random.default_rng(SEED);t=np.arange(j.FS)/j.FS
    x=sum(np.sin(2*np.pi*205*k*t)/k for k in range(1,9))*.015
    b=rng.normal(size=j.FS)*.01
    high=rng.normal(size=j.FS);X=np.fft.rfft(high);f=np.fft.rfftfreq(j.FS,1/j.FS);X[(f<4500)|(f>6500)]=0;high=np.fft.irfft(X,n=j.FS);high*=.01/np.sqrt(np.mean(high**2))
    rows=[]
    for name,w in [('noise',b),('harmonic_plus_noise',x+b),('harmonic_plus_high_band_noise',x+b+high),('high_band_noise_only',b+high)]:
        p=j.psd(w);base=components(p)
        for gain in [-12,0,12]:
            z=components(p*10**(gain/10));rows.append(dict(case=name,gain_db=gain,**z))
            np.testing.assert_allclose(z['raw_high_db']-base['raw_high_db'],gain,atol=1e-8)
            np.testing.assert_allclose(z['raw_high_relative'],base['raw_high_relative'],atol=1e-12)
    return pd.DataFrame(rows)

def desktop_benchmark(n=40):
    """Wall clock for one-second mono input -> PSD -> component features.
    Synthetic resident arrays; excludes audio acquisition, I/O and prior frozen detectors.
    """
    rng=np.random.default_rng(SEED);t=np.arange(j.FS)/j.FS
    xs=[.01*rng.normal(size=j.FS)+.01*np.sin(2*np.pi*205*t) for _ in range(n)]
    for x in xs[:3]:components(j.psd(x))
    rows=[]
    for i,x in enumerate(xs):
        start=time.perf_counter();p=j.psd(x);mid=time.perf_counter();components(p);end=time.perf_counter()
        rows.append(dict(trial=i,psd_ms=1000*(mid-start),components_ms=1000*(end-mid),total_ms=1000*(end-start),real_time_factor=end-start))
    return pd.DataFrame(rows)


def report_bundle(out):
    # Compact review archive; full per-window decisions and features remain on disk.
    names=['protocol.json','report_ready_summary.txt','representation_metrics.csv','calibrated_metrics.csv','condition_rates.csv','paired_group_bootstrap.csv','subset_audit.csv','geometry_metrics.csv','desktop_benchmark.csv','runtime_summary.csv','synthetic_controls.csv']
    names+=sorted(p.name for p in out.glob('*.png'))
    with zipfile.ZipFile(out/'review_bundle.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(out/name,arcname=name)
    with zipfile.ZipFile(out/'review_bundle.zip') as z:req(z.testzip() is None,'Review zip integrity')


def figures(m,dist,cal,bootdf,sub,cond,syn,out):
    def save(fig,name):fig.savefig(out/name,dpi=150,bbox_inches='tight');plt.close(fig)
    def heat(a,z,index,col,val,title,lo=0,hi=1):
        if z.empty:a.text(.5,.5,'N/A',ha='center',transform=a.transAxes);a.set_title(title);return
        v=z.pivot(index=index,columns=col,values=val);a.imshow(v.to_numpy(float),vmin=lo,vmax=hi,aspect='auto',cmap='viridis');a.set_xticks(range(len(v.columns)),v.columns,rotation=25,ha='right');a.set_yticks(range(len(v.index)),v.index,fontsize=8);a.set_title(title)
        for i in range(len(v.index)):
            for k in range(len(v.columns)):
                x=v.iloc[i,k];a.text(k,i,f'{x:.2f}' if np.isfinite(x) else 'N/A',ha='center',va='center',fontsize=8,color='white' if np.isfinite(x) and x<.5 else 'black')
    z=m[m.scope=='archive'];fig,ax=plt.subplots(1,2,figsize=(15,7),layout='constrained');heat(ax[0],z,'feature','domain','AUC','Fixed score direction: AUC');heat(ax[1],z,'feature','domain','PD5_retrospective','Retrospective PD at PFA ≤ 5%');save(fig,'01_representation_discrimination.png')
    z=dist[(dist.scope=='archive')&dist.feature.isin(['source_fraction','candidate_fraction','raw_high_relative','residual_high_relative'])];fig,ax=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for a,(c,v) in zip(ax.ravel(),z.groupby('feature')):
        xx=np.arange(len(v));a.errorbar(xx,v['median'],yerr=np.vstack([v['median']-v.q25,v.q75-v['median']]),fmt='o',capsize=3);a.set_xticks(xx,[f'{d}\n{s}' for d,s in zip(v.domain,v.stratum)],rotation=65,ha='right',fontsize=8);a.set_title(c);a.grid(alpha=.2)
    save(fig,'02_component_distributions.png')
    fig,ax=plt.subplots(2,3,figsize=(18,11),layout='constrained')
    for i,protocol in enumerate(['local_group_calibration','leave_domain_out_calibration']):
        for k,col in enumerate(['PD','PFA','AUC_fold_weighted']):heat(ax[i,k],cal[cal.protocol==protocol],'arm','domain',col,protocol+' | '+col)
    save(fig,'03_calibration_transfer.png')
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for a,col in zip(ax,['PD','AUC']):heat(a,sub,'feature','subset',col,'UaVirBASE matched support | '+col)
    save(fig,'04_subset_audit.png')
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for a,scope in zip(ax,['archive','natural']):
        v=bootdf[bootdf.scope==scope].reset_index(drop=True);xx=np.arange(len(v));a.axvline(0,color='k',ls=':');a.errorbar(v.delta,xx,xerr=np.vstack([np.maximum(v.delta-v.lo,0),np.maximum(v.hi-v.delta,0)]),fmt='o');a.set_yticks(xx,[f'{d}: {f} - {r}' for d,f,r in zip(v.domain,v.feature,v.reference)],fontsize=8);a.set_title(scope+' | paired group bootstrap AUC delta')
    save(fig,'05_paired_group_uncertainty.png')
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');v=syn[syn.gain_db==0]
    for a,col in zip(ax,['raw_high_db','raw_high_relative']):
        x=np.arange(len(v));a.bar(x-.17,v[col],.34,label='raw');a.bar(x+.17,v[col.replace('raw','residual')],.34,label='residual');a.set_xticks(x,v.case,rotation=25,ha='right');a.set_title(col);a.legend()
    save(fig,'06_synthetic_residual_controls.png')
    fig,ax=plt.subplots(1,2,figsize=(15,7),layout='constrained');v=cond[cond.domain=='SEU']
    for a,protocol in zip(ax,['local_group_calibration','leave_domain_out_calibration']):heat(a,v[v.protocol==protocol],'arm','stratum','positive_rate',protocol+' | SEU conditions')
    save(fig,'07_interference_conditions.png')

def load(args):
    import evaluate_autonomous_acoustic_receiver as a
    previous=j.OUT;h={};protocol=read(verify(previous/'protocol.json',h));trace=pd.read_csv(verify(previous/'real_window_trace.csv',h,protocol['outputs']['real_window_trace.csv']))
    streams,powers,h2=j.real_inputs(args)
    for p,digest in h2.items():
        req(p not in h or h[p]==digest,'Conflicting input hashes '+str(p));h[p]=digest
    verify(__file__,h);verify(j.__file__,h)
    timings=[];values={}
    for k,p in powers.items():
        t=time.perf_counter();values[k]=components(p);timings.append(dict(domain=k[0],filename=k[1],component_ms=1000*(time.perf_counter()-t)))
    old=trace[trace.method=='local'].drop_duplicates(['domain','filename']);req(set(zip(old.domain,old.filename))==set(powers),'Previous local inventory differs')
    for r in old.itertuples(index=False):
        v=values[(r.domain,r.filename)];np.testing.assert_allclose([v['local_margin'],v['source_fraction']],[r.score,r.source_fraction],rtol=1e-9,atol=1e-8)
    print('Previous local margin and decomposition fraction parity: PASS',flush=True)
    # Use each independent archive window once and each eligible natural window once.
    prov=read(verify(a.PREV/'provenance.json',h));arc=pd.read_csv(verify(a.PREV/'features.csv',h,prov['outputs']['features.csv']));arc['scope']='archive'
    pp=read(verify(a.OUT/'protocol_and_provenance.json',h));nat=pd.read_csv(verify(a.OUT/'consecutive_scores.csv',h,pp['outputs']['consecutive_scores.csv']));nat=nat[nat.start_seconds>=j.WARMUP].copy();nat['scope']='natural'
    sel=pd.read_csv(verify(a.OUT/'recording_selection.csv',h,pp['outputs']['recording_selection.csv']));done=read(verify(a.FIFTH/'completed.json',h));man=pd.read_csv(verify(a.FIFTH/'manifest.csv',h,done['outputs_sha256']['manifest.csv']))
    q=pd.concat([arc,nat],ignore_index=True);req(not q.duplicated(['scope','domain','filename']).any(),'Duplicate unique window');q=pd.concat([q,pd.DataFrame([values[(d,f)] for d,f in zip(q.domain,q.filename)])],axis=1);req(q.columns.is_unique,'Feature name collision')
    for c in SINGLE:req(np.isfinite(q[c].to_numpy(float)).all(),'Nonfinite '+c)
    return q,man,sel,pd.DataFrame(timings),h

def selftest():
    syn=synthetic_controls();p=j.psd(np.random.default_rng(42).normal(size=j.FS));r,b,s=j.estimate(np.stack([p,p]),'local');v=components(p);np.testing.assert_allclose([v['local_margin'],v['source_fraction']],[r.score.iloc[0],r.source_fraction.iloc[0]],atol=1e-12)
    v=components(np.zeros_like(F));assert v['source_fraction']==0 and np.isfinite(list(v.values())).all();assert auc([0,1],[1,1])==.5 and threshold(np.ones(20))==1
    rows=[]
    for dom in ['ITU','SEU','UaVirBASE','DDL']:
        for fold in range(3):
            for label in (['drone'] if dom=='DDL' else ['background','drone']):
                for i in range(4):
                    value=(2 if label=='drone' else -2)+i*.1+fold*.01
                    rows.append(dict(scope='archive',domain=dom,filename=f'{fold}-{label}-{i}',label=label,stratum=label,group=f'{fold}-{label}',fold=fold,**{c:value for c in SINGLE}))
    q=pd.DataFrame(rows);z=q[q.domain=='UaVirBASE'].copy();z['scope']='natural';z['filename']='n-'+z.filename;z['start_seconds']=z.groupby('group').cumcount()+10;q=pd.concat([q,z],ignore_index=True);arc=q[(q.domain=='UaVirBASE')&(q.scope=='archive')].copy();arc['start_seconds']=arc.groupby('group').cumcount()+10;man=arc[['filename','group','start_seconds']];sel=z[['group']].drop_duplicates().assign(distance_m=10.,height_m=10.)
    m,d,g=describe(q);cal,cond,pred,pars=calibrated(q);b=boot(q,20);sub,geo,match=subset_audit(q,man,sel)
    assert len(match)==24 and (cal.PD==1).all() and cal.PFA.dropna().between(0,1).all() and m[(m.domain=='DDL')].AUC.isna().all()
    assert cal[cal.domain=='DDL'].PFA.isna().all() and cal[cal.domain=='DDL'].protocol.eq('leave_domain_out_calibration').all()
    # A held-out recording can exceed the empirical calibration tail target.
    assert (cal.PFA>.05).any()
    with tempfile.TemporaryDirectory() as td:figures(m,d,cal,b,sub,cond,syn,Path(td));assert len(list(Path(td).glob('*.png')))==7
    assert desktop_benchmark(4).total_ms.gt(0).all()
    print('Local parity, conservation, high-band identity, gain controls, ties, group isolation, transfer, matched support, DDL, bootstrap and seven figures: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--archive',type=Path,default=ROOT/'data/external/uavirbase/Microphone_array.zip');args=ap.parse_args();args.archived_only=False;selftest()
    if args.self_test:return
    req(not OUT.exists(),'Output exists; preserve or rename it before rerunning');t=time.perf_counter();q,man,sel,rt,h=load(args);m,d,g=describe(q);cal,cond,pred,pars=calibrated(q);b=boot(q);sub,geo,match=subset_audit(q,man,sel);syn=synthetic_controls();desk=desktop_benchmark()
    require_counts=q.groupby(['scope','domain']).size().to_dict();req(sum(v for (s,_),v in require_counts.items() if s=='archive')==2854,'Archive count mismatch');req(len(q[q.scope=='natural'])==856,'Natural eligible count mismatch')
    for p,z in h.items():
        if p!=args.archive.resolve():req(sha(p)==z,'Input changed '+str(p))
    OUT.mkdir(parents=True,exist_ok=False)
    for name,x in dict(component_features=q,representation_metrics=m,component_distributions=d,group_summary=g,calibrated_metrics=cal,condition_rates=cond,calibrated_decisions=pred,calibration_parameters=pars,paired_group_bootstrap=b,subset_audit=sub,geometry_metrics=geo,matched_timestamps=match,synthetic_controls=syn,component_runtime=rt,desktop_benchmark=desk).items():x.to_csv(OUT/(name+'.csv'),index=False)
    figures(m,d,cal,b,sub,cond,syn,OUT)
    rt_sum=rt.groupby('domain').component_ms.agg(['median',lambda x:x.quantile(.95)]).rename(columns={'<lambda_0>':'p95'});rt_sum.to_csv(OUT/'runtime_summary.csv')
    summary='\nREPRESENTATION METRICS\n'+m[m.scope=='archive'][['domain','feature','AUC','PD5_retrospective']].round(4).to_string(index=False)+'\n\nCALIBRATION\n'+cal[['protocol','domain','arm','PD','PFA','BA','AUC_fold_weighted']].round(4).to_string(index=False)+'\n\nSUBSET AUDIT\n'+sub[sub.feature.isin(['local_margin','Harmonic','V1'])].round(4).to_string(index=False)+f'\n\nMATCHED TIMESTAMPS: {len(match)}'+'\n\nDESKTOP SYNTHETIC BENCHMARK (ms)\n'+desk[['psd_ms','components_ms','total_ms']].quantile([.5,.95]).round(4).to_string()+'\n\nPAIRED GROUP BOOTSTRAP\n'+b.round(4).to_string(index=False)
    (OUT/'report_ready_summary.txt').write_text(summary,encoding='utf-8')
    report={'scope':'all real data exploratory; original frozen evaluations unchanged; no independent validation of these comparisons','feature_scope':'prior local PSD estimate; source gated by its original margin; candidate_fraction ungated diagnostic; residual is unexplained power; high band unchanged by harmonic mask','calibration':'fixed arms, no search; negative-only threshold and fusion scaling; local group-held-out and leave-domain-out source-only; 5% empirical reference target not guarantee','bootstrap':'paired whole-recording-group resampling; invalid single-class draws omitted; descriptive, few background groups; no multiplicity correction','subset':'natural excludes first 10 windows per recording to match previous benchmark; same timestamps verify score parity; reused groups are not independent','runtime':'real window component processing uses precomputed PSD; desktop_benchmark measures synthetic resident mono waveform -> Welch PSD -> components; both exclude I/O, acquisition, other legacy scores and embedded profiling','environment':{'platform':platform.platform(),'processor':platform.processor(),'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},'inputs':{str(k):v for k,v in h.items()},'outputs':{p.name:sha(p) for p in OUT.iterdir()}}
    (OUT/'protocol.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    report_bundle(OUT);print(summary);print(f'\nSaved {OUT}; elapsed {time.perf_counter()-t:.1f}s; previous archives unchanged. Review upload: {OUT / "review_bundle.zip"}')

if __name__=='__main__':main()
