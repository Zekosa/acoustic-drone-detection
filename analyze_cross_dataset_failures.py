"""Read-only cross-dataset diagnosis of frozen acoustic drone detectors.
No training, inference, threshold fitting, calibration or downloads.
Run in repository root: python analyze_cross_dataset_failures.py
"""
import argparse, hashlib, json, itertools, time, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.ndimage import median_filter, maximum_filter1d
from scipy.signal import stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/cross_dataset_failure_analysis'
DOMAINS=['ITU','Svanstrom','DDL','SEU']
COMP=['Harmonic','ACF','Temporal']
SHORT=['V1','Recovery4','Both5_exploratory','Harmonic','ACF','Temporal','RF_fit_robust','rbf_5','GB_final_pool','Depth4_cal2','ITU_argmax','Hybrid_cal2','Hybrid_cal4']
FOLDERS={'ITU':'all_frozen_test_benchmark','Svanstrom':'external_svanstrom_zero_shot','DDL':'external_ddl_positive_zero_shot','SEU':'external_seu_binary_zero_shot'}
PROTOCOL={'ITU':'7e219e0b2e74c1709641e50d698472c901c42735ce316f42e38b1e615c5c3ddf','Svanstrom':'91c54d8e54ca0cf9e3ebaa9e59dc185bef046f21314e6bbf693778f7c325d941','DDL':'72109166306b817e77a80c7f33443d2f91f1c7e6c498fdaa05071b73e629c75e','SEU':'1a4511337ff31d45bfcb20916e26303fc35f6b813f38ff75af7603562ac00a9b'}
EXPECTED={'ITU':(674,150),'Svanstrom':(300,590),'DDL':(200,0),'SEU':(112,112)}
H={}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def checked(p,expected=None):
    p=Path(p);z=sha(p);req(expected is None or z==expected,'Hash mismatch: '+str(p));req(p not in H or H[p]==z,'Input changed: '+str(p));H[p]=z;return p

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def archive(folder,files,expected=None):
    done=read(checked(folder/'completed.json'));p=checked(folder/'protocol.json',done['protocol_sha256']);req(expected is None or sha(p)==expected,'Wrong benchmark protocol: '+str(folder))
    for n in files: checked(folder/n,done['outputs_sha256'][n])
    return read(p)

def aligned(q,ids):
    req(q.filename.is_unique and len(q)==len(ids) and set(q.filename)==set(ids),'Filename mismatch');return q.set_index('filename').loc[ids].reset_index()

def boolean(a):
    b=pd.Series(a).astype(str).str.lower();req(b.isin(['true','false','1','0','1.0','0.0']).all(),'Nonbinary decisions');return b.isin(['true','1','1.0']).to_numpy()

def frame_dict(d): return pd.DataFrame({k:boolean(v) for k,v in d.items()})

def npz_scores(path,ids):
    with np.load(path,allow_pickle=False) as z:
        idx=pd.Index(z['filename']);req(idx.is_unique and set(idx)==set(ids),'Score alignment');ix=idx.get_indexer(ids);return pd.DataFrame({k:z[k][ix] for k in z.files if k!='filename'})

def load_all():
    data={};gain=ROOT/'results/receiver_gain_sensitivity';families=None
    for domain in DOMAINS:
        folder=ROOT/'results'/FOLDERS[domain]
        if domain in ('ITU','Svanstrom'):
            stem='test' if domain=='ITU' else 'external';fn=stem+'_decisions.csv';sn=stem+'_scores.npz'
            p=archive(folder,[fn,sn],PROTOCOL[domain]);v=pd.read_csv(folder/fn);names=list(p['families']);D=frame_dict(v[names]);S=npz_scores(folder/sn,v.filename.tolist())
            arm=domain.lower()+'_+0dB_pure.npz';archive(gain,[arm,arm.replace('.npz','.json')]);req(sha(gain/arm)==read(gain/arm.replace('.npz','.json'))['sha256'],'Zero arm hash')
            with np.load(gain/arm,allow_pickle=False) as z:
                idx=pd.Index(z['filename']);req(idx.is_unique and set(idx)==set(v.filename),'Gain arm alignment');ix=idx.get_indexer(v.filename);F=pd.DataFrame(z['features'][ix],columns=z['feature_names']);req(set(k[3:] for k in z.files if k.startswith('d::'))==set(names),'Gain policy inventory')
                for n in names: req(np.array_equal(boolean(z['d::'+n][ix]),D[n]),'Zero gain decision mismatch '+n)
            for n in COMP: S[n]=F['margin::'+n];D[n]=S[n]>0
        else:
            p=archive(folder,['decisions_scores.csv','features.csv'],PROTOCOL[domain]);names=list(p['policies']);v=pd.read_csv(folder/'decisions_scores.csv');D=frame_dict({k[10:]:v[k] for k in v if k.startswith('decision::')});S=pd.DataFrame({k[7:]:v[k] for k in v if k.startswith('score::')});F=aligned(pd.read_csv(folder/'features.csv'),v.filename.tolist()).drop(columns='filename')
            v=v[[k for k in v if not k.startswith(('decision::','score::'))]]
        if families is None: families=names
        req(set(names)==set(families) and len(names)==35,'Policy mismatch '+domain);req(set(D)==set(names+COMP),'Decision inventory '+domain)
        req(v.filename.is_unique and v.group.notna().all(),'Bad metadata');y=v.label.eq('drone').to_numpy();req((int(y.sum()),int((~y).sum()))==EXPECTED[domain],'Class counts '+domain)
        req(v.label.isin(['drone','background','helicopter']).all(),'Unexpected label');req(set(S)<=set(D) and F.columns.is_unique and np.isfinite(F.to_numpy(float)).all() and np.isfinite(S.to_numpy(float)).all(),'Invalid features/scores')
        for n in S: req(np.array_equal(S[n]>0,D[n]),'Score/decision mismatch '+domain+' '+n)
        for n in COMP: req(np.array_equal(D[n],F['margin::'+n]>0),'Component mismatch')
        if domain=='SEU': stratum=v.stratum.astype(str);req(set(stratum)=={'quiet_outdoor','urban_outdoor','real_background','controlled_replay'},'SEU strata')
        elif domain=='DDL':stratum=v.source_class.astype(str)
        else:stratum=v.label.astype(str)
        data[domain]=(v.assign(stratum=stratum),D[families+COMP],S,F)
        print(f'{domain}: {len(v)} windows, {v.group.nunique()} groups, {len(D.columns)} decisions, {len(F.columns)} features: PASS',flush=True)
    return data

def auc(pos,neg):
    if not len(pos) or not len(neg):return np.nan
    r=rankdata(np.r_[pos,neg]);n=len(pos);return float((r[:n].sum()-n*(n+1)/2)/(n*len(neg)))

def envelope(pos,neg,limit=.05):
    if not len(pos) or not len(neg):return np.nan
    a=np.r_[pos,neg];y=np.r_[np.ones(len(pos),bool),np.zeros(len(neg),bool)];ix=np.argsort(-a,kind='stable');a=a[ix];y=y[ix];ends=np.r_[np.flatnonzero(a[1:]!=a[:-1]),len(a)-1];f=np.r_[0,np.cumsum(~y)[ends]/len(neg)];t=np.r_[0,np.cumsum(y)[ends]/len(pos)];return float(t[f<=limit+1e-12].max())

def mean(x): return float(np.mean(x)) if len(x) else np.nan

def rates(y,p):
    pd_=mean(p[y]);pf=mean(p[~y]);return dict(TP=int(p[y].sum()),FN=int((~p[y]).sum()),FP=int(p[~y].sum()) if (~y).any() else np.nan,TN=int((~p[~y]).sum()) if (~y).any() else np.nan,PD=pd_,PFA=pf,BA=(pd_+1-pf)/2)

def metrics(data):
    rows=[];conditions=[];quant=[];cohorts=[];pairs=[];patterns=[]
    for domain,(v,D,S,F) in data.items():
        y=v.label.eq('drone').to_numpy();g=v.group.to_numpy();d=D.to_numpy(bool)
        # Per-stratum reporting and equal-group summaries are descriptive, not independent trial estimates.
        for n in D:
            p=D[n].to_numpy(bool);a=S[n].to_numpy(float) if n in S else None
            gp=pd.DataFrame({'y':y,'p':p,'g':g}).groupby(['y','g']).p.mean();r=rates(y,p)
            rows.append(dict(domain=domain,model=n,**r,AUC=auc(a[y],a[~y]) if a is not None else np.nan,PD_at_PFA5_descriptive=envelope(a[y],a[~y]) if a is not None else np.nan,macro_PD=mean(gp.loc[True].to_numpy()) if True in gp.index.get_level_values(0) else np.nan,macro_PFA=mean(gp.loc[False].to_numpy()) if False in gp.index.get_level_values(0) else np.nan,worst_group_PD=gp.loc[True].min() if True in gp.index.get_level_values(0) else np.nan,worst_group_PFA=gp.loc[False].max() if False in gp.index.get_level_values(0) else np.nan))
            for c in sorted(v.stratum.unique()):
                m=v.stratum.eq(c).to_numpy();conditions.append(dict(domain=domain,model=n,stratum=c,windows=int(m.sum()),groups=len(set(g[m])),positive_rate=mean(p[m])))
                if a is not None:
                    q=np.quantile(a[m],[.1,.5,.9]);quant.append(dict(domain=domain,model=n,stratum=c,p10=q[0],median=q[1],p90=q[2]))
        for i,k in enumerate(v.filename):
            ix=y[i];err=~d[i] if ix else d[i];cohorts.append(dict(domain=domain,filename=k,label=v.label.iloc[i],group=g[i],stratum=v.stratum.iloc[i],policies_wrong=int(err[:35].sum()),policies_positive=int(d[i,:35].sum()),harmonic=bool(D.Harmonic.iloc[i]),acf=bool(D.ACF.iloc[i]),temporal=bool(D.Temporal.iloc[i])))
        # Complementarity of fixed decisions: union/intersection are diagnostics, not selected models.
        for a,b in itertools.combinations(SHORT,2):
            p=D[a].to_numpy(bool);q=D[b].to_numpy(bool)
            for op,z in [('OR',p|q),('AND',p&q)]:
                pairs.append(dict(domain=domain,A=a,B=b,operation=op,**rates(y,z),B_recovers_A_FN=int((y&~p&q).sum()),B_adds_A_FP=int((~y&~p&q).sum()) if (~y).any() else np.nan))
        for c in sorted(v.stratum.unique()):
            m=v.stratum.eq(c);a=D.loc[m,COMP].astype(int).astype(str).agg(''.join,axis=1).value_counts();patterns.extend(dict(domain=domain,stratum=c,pattern_HAT=k,windows=int(n),fraction=n/int(m.sum())) for k,n in a.items())
    return tuple(map(pd.DataFrame,(rows,conditions,quant,cohorts,pairs,patterns)))

def feature_analysis(data):
    common=sorted(set.intersection(*(set(z[3].columns) for z in data.values())));req(len(common)>0,'No common saved features');print('Shared exact feature names:',len(common),flush=True)
    rows=[];quant=[];fail=[]
    vi,_,_,Fi=data['ITU'];yi=vi.label.eq('drone').to_numpy()
    for k in common:
        ai=Fi[k].to_numpy(float);a0=auc(ai[yi],ai[~yi]);sign=1 if a0>=.5 else -1
        for domain,(v,D,S,F) in data.items():
            y=v.label.eq('drone').to_numpy();a=F[k].to_numpy(float);rows.append(dict(feature=k,domain=domain,ITU_direction=sign,oriented_AUC=auc(sign*a[y],sign*a[~y])))
            for c in sorted(v.stratum.unique()):
                m=v.stratum.eq(c).to_numpy();q=np.quantile(a[m],[.1,.5,.9]);quant.append(dict(feature=k,domain=domain,stratum=c,n=int(m.sum()),p10=q[0],median=q[1],p90=q[2]))
            for n in ['Harmonic','ACF','RF_fit_robust','Depth4_cal2','Hybrid_cal2','Recovery4']:
                p=D[n].to_numpy(bool);tp=a[y&p];fn=a[y&~p];fail.append(dict(feature=k,domain=domain,model=n,TP_n=len(tp),FN_n=len(fn),TP_median=np.median(tp) if len(tp) else np.nan,FN_median=np.median(fn) if len(fn) else np.nan,TP_vs_FN_AUC=auc(tp,fn)))
    return tuple(map(pd.DataFrame,(rows,quant,fail)))

def harmonic_probe(x):
    # Independent descriptive comb scan: NOT the frozen harmonic detector.
    # Broad search chosen before inspecting SEU spectra; candidate can be a harmonic/subharmonic.
    f0=np.arange(80.,501.,2.);fs=22050;n=2048
    _,_,z=stft(x,fs=fs,window='hann',nperseg=n,noverlap=3*n//4,boundary=None,padded=False)
    P=np.abs(z)**2;P=P[:int(np.ceil(8*500/(fs/n)))+20]
    local=median_filter(P,size=(15,1),mode='nearest');C=10*np.log10(np.maximum(P,1e-30)/np.maximum(local,1e-30));C=maximum_filter1d(C,size=3,axis=0)
    ix=np.rint(f0[:,None]*np.arange(1,9)[None,:]/(fs/n)).astype(int);M=C[ix].mean(axis=1);profile=np.median(M,axis=1);inside=(f0>=170)&(f0<=350);outside=~inside
    return dict(candidate_hz=float(f0[np.argmax(profile)]),broad_comb_db=float(profile.max()),in_band_comb_db=float(profile[inside].max()),out_band_comb_db=float(profile[outside].max()),out_minus_in_db=float(profile[outside].max()-profile[inside].max()))

def seu_harmonics(data):
    v,D,S,F=data['SEU'];folder=ROOT/'data/external/seu/prepared_binary_v1'
    # Resolve exact prepared folder from evaluator, not from inference output guesses.
    meta=read(checked(folder/'prepared.json'));m=pd.read_csv(checked(folder/'manifest.csv',meta['manifest_sha256']));p=checked(folder/'pcm_counts.npy',meta['pcm_sha256']);x=np.load(p,allow_pickle=False);req(x.shape==(224,22050) and np.isfinite(x).all(),'Prepared SEU audio shape');req(m.filename.is_unique and set(m.filename)==set(v.filename),'SEU waveform IDs');ix=pd.Index(m.filename).get_indexer(v.filename);req(np.array_equal(m.waveform_sha256.to_numpy()[ix],v.waveform_sha256.to_numpy()),'SEU waveform provenance');rows=[]
    for i,k in enumerate(ix):
        a=x[k];req(hashlib.sha256(a.tobytes()).hexdigest()==v.waveform_sha256.iloc[i],'SEU waveform hash');rows.append(dict(filename=v.filename.iloc[i],stratum=v.stratum.iloc[i],group=v.group.iloc[i],harmonic_detected=bool(D.Harmonic.iloc[i]),**harmonic_probe(a/32768.)))
    return pd.DataFrame(rows)

def figures(m,cond,feat,coh,out):
    fig,ax=plt.subplots(1,3,figsize=(17,8),layout='constrained')
    for a,k in zip(ax,['PD','PFA','AUC']):
        q=m.pivot(index='model',columns='domain',values=k).reindex(index=SHORT,columns=DOMAINS);im=a.imshow(np.ma.masked_invalid(q.to_numpy()),vmin=0,vmax=1,cmap='viridis',aspect='auto');a.set_xticks(range(4),DOMAINS,rotation=35);a.set_yticks(range(len(SHORT)),SHORT if a is ax[0] else []);a.set_title(k+' (combined negatives)');
        for i,j in itertools.product(range(len(q)),range(4)):
            x=q.iloc[i,j];a.text(j,i,'—' if not np.isfinite(x) else f'{x:.2f}',ha='center',va='center',fontsize=8,color='white' if not np.isfinite(x) or x<.45 else 'black')
    fig.colorbar(im,ax=ax,shrink=.6);fig.savefig(out/'01_cross_dataset_metrics.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for a,domain in zip(ax,['ITU','Svanstrom','SEU']):
        q=m[(m.domain==domain)&m.model.isin(SHORT)];a.scatter(q.PFA,q.PD,label='Frozen');a.scatter(np.full(len(q),.05),q.PD_at_PFA5_descriptive,marker='x',label='Descriptive ROC ceiling');a.plot([0,1],[0,1],'--',color='gray');a.set(xlim=(0,1),ylim=(0,1),xlabel='Combined PFA',ylabel='PD',title=domain);a.legend(fontsize=8)
    fig.savefig(out/'02_threshold_vs_discrimination.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for a,positive in zip(ax,[True,False]):
        for domain in DOMAINS:
            q=coh[(coh.domain==domain)&(coh.label.eq('drone')==positive)];
            if len(q):a.plot(range(36),[(q.policies_wrong>=i).mean() for i in range(36)],label=domain)
        a.set(xlabel='At least this many of 35 policies wrong',ylabel='Fraction of windows',ylim=(0,1.02),title='Missed drones' if positive else 'False alarms');a.legend()
    fig.savefig(out/'03_common_failures.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained');q=feat.pivot(index='feature',columns='domain',values='oriented_AUC')
    for a,domain in zip(ax,['Svanstrom','SEU']):
        a.scatter(q.ITU,q[domain],s=12,alpha=.5);a.axhline(.5,ls='--',color='gray');a.set(xlim=(.5,1.01),ylim=(0,1),xlabel='ITU oriented AUC',ylabel=domain+' AUC (same direction)',title='Shared features')
    fig.savefig(out/'04_feature_transfer.png',dpi=140);plt.close(fig)

def selftest():
    req(auc(np.array([2,3]),np.array([0,1]))==1 and auc([1],[1])==.5 and np.isnan(auc([1],[])),'AUC check');req(envelope(np.array([2,3]),np.array([0,1]))==1 and envelope(np.ones(2),np.ones(2))==0,'Tied ROC check');req(np.isnan(rates(np.ones(2,bool),np.ones(2,bool))['PFA']),'Positive only check')
    names=[n for n in SHORT if n not in COMP];names+=['extra'+str(i) for i in range(35-len(names))];names+=COMP
    data={}
    for domain in DOMAINS:
        lab=['drone','drone'] if domain=='DDL' else ['drone','drone','background','background'];v=pd.DataFrame(dict(filename=[str(i) for i in range(len(lab))],label=lab,stratum=lab,group=[str(i) for i in range(len(lab))]));s=np.arange(len(v),dtype=float)-.5;S=pd.DataFrame({n:s for n in names});D=S>0;F=pd.DataFrame({'physical::rms_dbfs':s,'margin::Harmonic':s});data[domain]=(v,D,S,F)
    m,c,q,e,p,z=metrics(data);f,t,b=feature_analysis(data);req(len(m)==4*38 and len(p)>0 and len(f)==8 and m[m.domain=='DDL'].PFA.isna().all(),'Synthetic metrics');
    with tempfile.TemporaryDirectory() as d:figures(m,c,f,e,Path(d));req(len(list(Path(d).glob('*.png')))==4,'Plot smoke test')
    t=np.arange(22050)/22050.;x=sum(np.cos(2*np.pi*k*250*t)/k for k in range(1,9));a=harmonic_probe(x);b=harmonic_probe(x*.25);req(abs(a['candidate_hz']-250)<=12 and abs(a['broad_comb_db']-b['broad_comb_db'])<1e-6,'Synthetic harmonic comb');
    print('Synthetic metrics, tied-score ROC, missing negatives, feature analysis and plots: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    t=time.perf_counter();req(not OUT.exists(),'Output exists; preserve it or rename it before re-running');data=load_all();m,c,q,e,p,z=metrics(data);f,ft,fail=feature_analysis(data);harm=seu_harmonics(data)
    # No pooling of datasets; use equal-domain averages only for descriptive ranking.
    wide=m.pivot(index='model',columns='domain',values=['PD','PFA','BA','AUC','PD_at_PFA5_descriptive']);wide.columns=['__'.join(k) for k in wide.columns];wide=wide.reset_index();wide['worst_PD_4']=wide[['PD__'+d for d in DOMAINS]].min(axis=1);wide['worst_PFA_3']=wide[['PFA__'+d for d in ['ITU','Svanstrom','SEU']]].max(axis=1);wide['worst_BA_3']=wide[['BA__'+d for d in ['ITU','Svanstrom','SEU']]].min(axis=1)
    for k,v in H.items():req(sha(k)==v,'Input changed '+str(k))
    OUT.mkdir(parents=True);tables={'metrics':m,'condition_rates':c,'score_quantiles':q,'window_errors':e,'pair_diagnostics':p,'component_patterns':z,'feature_transfer':f,'feature_quantiles':ft,'feature_tp_fn':fail,'model_summary':wide,'seu_harmonic_probe':harm}
    for name,v in tables.items():v.to_csv(OUT/(name+'.csv'),index=False)
    figures(m,c,f,e,OUT)
    (OUT/'provenance.json').write_text(json.dumps(dict(scope='post-hoc development diagnostics; no inference, no fit, no threshold selection; pair operations and ROC envelope descriptive only',inputs={str(k.relative_to(ROOT)):v for k,v in H.items()},script_sha256=sha(Path(__file__)),outputs={k.name:sha(k) for k in OUT.iterdir()}),indent=2))
    cols=['model','domain','PD','PFA','BA','AUC','PD_at_PFA5_descriptive'];print('\nFROZEN METRICS AND DESCRIPTIVE ROC CEILING\n'+m[m.model.isin(SHORT)][cols].round(4).to_string(index=False));print('\nWORST-DOMAIN SUMMARY (not a selection rule)\n'+wide[['model','worst_PD_4','worst_PFA_3','worst_BA_3']].sort_values('worst_BA_3',ascending=False).round(4).to_string(index=False));print('\nCOMMON FAILURES (35 policies, not independent votes)\n'+e.assign(all_wrong=e.policies_wrong.eq(35),at_least_30=e.policies_wrong.ge(30)).groupby(['domain','stratum']).agg(windows=('filename','size'),all_wrong=('all_wrong','sum'),at_least_30=('at_least_30','sum'),median_wrong=('policies_wrong','median')).to_string());ff=f.pivot(index='feature',columns='domain',values='oriented_AUC');ff['worst_binary_AUC']=ff[['ITU','Svanstrom','SEU']].min(axis=1);print('\nTOP SHARED FEATURES (ITU direction; retrospective)\n'+ff.sort_values('worst_binary_AUC',ascending=False).head(15).round(4).to_string());print('\nHARMONIC / ACF / RF / CNN CONDITIONAL RATES\n'+c[c.model.isin(['Harmonic','ACF','Temporal','RF_fit_robust','Depth4_cal2','Hybrid_cal2'])].pivot(index=['domain','stratum'],columns='model',values='positive_rate').round(4).to_string());print('\nSEU DESCRIPTIVE COMB SCAN (candidate, not verified rotor frequency)\n'+harm.groupby(['stratum','harmonic_detected']).agg(windows=('filename','size'),candidate_hz_median=('candidate_hz','median'),in_band_db=('in_band_comb_db','median'),out_minus_in_db=('out_minus_in_db','median'),outside_fraction=('candidate_hz',lambda a:((a<170)|(a>350)).mean())).round(3).to_string());print(f'\nSaved {OUT}; elapsed {time.perf_counter()-t:.1f}s. No inference or changes to original archives.')

if __name__=='__main__':main()
