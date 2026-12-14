"""Read-only post-hoc physics feature study. Run in repository root.
Requires analyze_cross_dataset_failures.py and analyze_signal_root_causes.py.
No training, detector inference, threshold fitting for deployment, or downloads.
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import stft, butter, sosfiltfilt, correlate, find_peaks
from scipy.ndimage import median_filter, maximum_filter1d
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/physics_feature_study'
FS = 22050
DOMAINS = ('ITU', 'Svanstrom', 'DDL', 'SEU')
GRID = np.arange(80., 501., 2.)
NFFT = 2048
INSIDE = (GRID >= 170) & (GRID <= 350)
EPS = 1e-30
SOS = butter(4, [120, 4000], btype='bandpass', fs=FS, output='sos')
# All feature definitions and diagnostic directions fixed in code before this run.
FEATURES = {
    'legacy_comb_narrow': 'Control: original diagnostic comb, fixed 170–350 Hz',
    'legacy_comb_broad': 'E1: original diagnostic comb, fixed spacing over time, 80–500 Hz',
    'global_comb_broad': 'E2 control: global spectral median reference',
    'local_comb_broad': 'E2: local spectral median reference, wider 31-bin neighborhood',
    'legacy_acf_max': 'Control: original unfiltered ACF maximum',
    'acf_prominence': 'E3: bandpassed positive peak prominence',
    'acf_repeat': 'E3: bandpassed local peaks with repeat-lag consistency',
    'ridge_q25_db': 'E4: lower-quartile contrast on bounded-motion comb ridge',
    'ridge_support': 'E4: fraction of ridge frames with at least 6 dB local contrast',
    'strict_agreement': 'E5: spectral/ACF spacing agreement, without strength weighting',
    'weighted_agreement': 'E5: spacing agreement weighted by ACF repeat strength',
}
SHORT = list(FEATURES)

def req(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def db(x):
    return 10*np.log10(np.maximum(x, EPS))

def comb_maps(x):
    # Match the previous 2048-point diagnostic exactly for the control.
    _, t, z = stft(x, fs=FS, window='hann', nperseg=NFFT,
                   noverlap=1536, boundary=None, padded=False)
    p = np.abs(z)**2
    p = p[:int(np.ceil(8*500/(FS/NFFT)))+20]
    ix = np.rint(GRID[:, None]*np.arange(1, 9)[None, :]/(FS/NFFT)).astype(int)
    # Same harmonic count, grid, FFT and max-bin tolerance in each whitening arm.
    # Global median is a gain-invariant reference but does not remove spectral tilt.
    band = (np.arange(len(p))*FS/NFFT >= 80) & (np.arange(len(p))*FS/NFFT <= 4000)
    global_floor = np.median(p[band], axis=0, keepdims=True)
    floors = [median_filter(p, size=(15, 1), mode='nearest'),
              global_floor, median_filter(p, size=(31, 1), mode='nearest')]
    maps = []
    for floor in floors:
        contrast = maximum_filter1d(db(p)-db(floor), size=3, axis=0)
        maps.append(contrast[ix].mean(axis=1))
    return t, maps

def trace_ridge(c):
    # Dynamic programming: maximize summed contrast minus 0.12 dB/Hz jump cost.
    # A bounded 24 Hz/frame jump is a diagnostic continuity prior, not rotor truth.
    n, m = c.shape
    dp = c[:, 0].copy()
    back = np.zeros((m, n), dtype=np.int16)
    shifts = np.arange(-12, 13)
    for j in range(1, m):
        q = np.full((len(shifts), n), -np.inf)
        for k, s in enumerate(shifts):
            dst = np.arange(max(0, -s), min(n, n-s))
            q[k, dst] = dp[dst+s] - 0.12*abs(2*s)
        k = np.argmax(q, axis=0)
        back[j] = np.arange(n) + shifts[k]
        dp = c[:, j] + q[k, np.arange(n)]
    path = np.empty(m, dtype=int)
    path[-1] = np.argmax(dp)
    for j in range(m-1, 0, -1):
        path[j-1] = back[j, path[j]]
    return path

def acf_features(x):
    x = x - x.mean()
    raw = correlate(x, x, mode='full', method='fft')[len(x)-1:]
    raw = raw[:int(.025*FS)+1]/max(raw[0], EPS)
    lo, hi = int(np.ceil(FS/500)), int(np.floor(FS/80))
    legacy = float(raw[lo:hi+1].max())
    y = sosfiltfilt(SOS, x)
    r = correlate(y, y, mode='full', method='fft')[len(y)-1:]
    r = r[:int(np.ceil(3.2*FS/80))+3]/max(r[0], EPS)
    peaks, prop = find_peaks(r, prominence=0, wlen=2*hi+1)
    prom = prop['prominences']
    valid = (peaks >= lo) & (peaks <= hi) & (r[peaks] > 0)
    p, a = peaks[valid], prom[valid]
    if not len(p):
        return legacy, 0., 0., 0., r
    # True local maxima near integer multiples, not just large ACF samples.
    scores = []
    for k, prominence in zip(p, a):
        matches = []
        for multiple in (2, 3):
            target = multiple*k
            tol = max(2, int(np.ceil(.06*target)))
            z = peaks[(np.abs(peaks-target) <= tol) & (r[peaks] > 0)]
            matches.append(float(max(r[z])) if len(z) else 0.)
        scores.append(min(1., prominence)*max(0., r[k])*min(matches))
    j = int(np.argmax(scores))
    return legacy, float(a.max()), float(scores[j]), float(FS/p[j]) if scores[j]>0 else 0., r

def extract(pcm, detail=False):
    x = np.asarray(pcm, dtype=float)/32768.
    req(x.shape == (FS,) and np.isfinite(x).all(), 'Bad PCM window')
    t, (legacy, glob, local) = comb_maps(x)
    p0, pg, pl = [np.median(c, axis=1) for c in (legacy, glob, local)]
    ridge = trace_ridge(local)
    rv = local[ridge, np.arange(len(t))]
    freq = GRID[ridge]
    spec = float(np.median(freq))
    l0, prominence, repeat, acf_hz, ac = acf_features(x)
    # Agreement alone and strength-weighted agreement are separate exploratory scores.
    # Strict agreement deliberately does not resolve octave/harmonic ambiguities.
    agreement = float(np.exp(-.5*(np.log2(spec/acf_hz)/.10)**2)) if acf_hz>0 else 0.
    result = dict(legacy_comb_narrow=float(p0[INSIDE].max()),
        legacy_comb_broad=float(p0.max()), global_comb_broad=float(pg.max()),
        local_comb_broad=float(pl.max()), legacy_acf_max=l0,
        acf_prominence=prominence, acf_repeat=repeat, ridge_q25_db=float(np.quantile(rv,.25)),
        ridge_support=float(np.mean(rv>=6.)), strict_agreement=agreement,
        weighted_agreement=agreement*repeat, legacy_candidate_hz=float(GRID[np.argmax(p0)]),
        local_candidate_hz=float(GRID[np.argmax(pl)]), ridge_median_hz=spec,
        ridge_iqr_hz=float(np.quantile(freq,.75)-np.quantile(freq,.25)),
        acf_candidate_hz=acf_hz, rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean(x*x)),1e-15))))
    if np.max(np.abs(x-x.mean())) < 1e-14:
        # Silence/DC: no candidate spacing, no physical evidence.
        for k in result:
            if k != 'rms_dbfs': result[k] = 0.
    req(np.isfinite(list(result.values())).all(), 'Nonfinite feature')
    return (result, (t, local, ridge, ac)) if detail else result

def auc(y, s):
    y=np.asarray(y,dtype=bool); s=np.asarray(s,float)
    n=int(y.sum()); m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan

def roc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float)
    if not y.any() or y.all(): return np.array([]),np.array([])
    ix=np.argsort(-s,kind='stable');a=s[ix];b=y[ix]
    ends=np.r_[np.flatnonzero(a[1:]!=a[:-1]),len(a)-1]
    return np.r_[0,np.cumsum(~b)[ends]/(~b).sum()],np.r_[0,np.cumsum(b)[ends]/b.sum()]

def envelope(y,s):
    f,t=roc(y,s)
    return float(t[f<=.05+1e-12].max()) if len(f) else np.nan

def evaluate(q):
    rows=[]; cond=[]
    # Use combined negatives for historical comparability; additionally isolate SEU replay.
    subsets=[(d,'frozen',q[q.domain==d]) for d in DOMAINS]
    subsets += [('SEU','real_background_only',q[(q.domain=='SEU') & (q.stratum!='controlled_replay')]),
                ('SEU','replay_only_negative',q[(q.domain=='SEU') & (q.stratum!='real_background')])]
    for d,scope,z in subsets:
        y=z.label.eq('drone').to_numpy(); groups=z.group.nunique()
        for k in SHORT:
            s=z[k].to_numpy(float)
            rows.append(dict(domain=d,scope=scope,feature=k,windows=len(z),groups=groups,
                             positive=int(y.sum()),negative=int((~y).sum()),AUC=auc(y,s),
                             PD_at_PFA5_descriptive=envelope(y,s)))
        for st,g in z.groupby('stratum'):
            for k in SHORT:
                x=g[k];cond.append(dict(domain=d,scope=scope,stratum=st,feature=k,
                    windows=len(g),groups=g.group.nunique(),p10=x.quantile(.1),median=x.median(),p90=x.quantile(.9)))
    return pd.DataFrame(rows),pd.DataFrame(cond)

def bootstrap(q,reps=400):
    # Paired cluster resampling: group is the unit; no claims of independent windows.
    # Keep groups whole even when they contain mixed labels. Percentile intervals are descriptive.
    rng=np.random.default_rng(42);rows=[]
    for d in ('ITU','Svanstrom','SEU'):
        z=q[q.domain==d].reset_index(drop=True); y=z.label.eq('drone').to_numpy()
        s=z[SHORT].to_numpy(); groups=[g.index.to_numpy() for _,g in z.groupby('group',sort=True)]
        vals=[]
        for _ in range(reps):
            ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
            if y[ix].all() or not y[ix].any(): continue
            a=np.array([auc(y[ix],s[ix,j]) for j in range(len(SHORT))]);vals.append(a)
        a=np.array(vals);req(len(a)>0,'No valid cluster bootstrap samples')
        base=SHORT.index('legacy_comb_broad')
        for j,k in enumerate(SHORT):
            ci=np.quantile(a[:,j],[.025,.975]);delta=np.quantile(a[:,j]-a[:,base],[.025,.975]);
            rows.append(dict(domain=d,feature=k,reps_valid=len(a),auc_lo=ci[0],auc_hi=ci[1],delta_vs_legacy_lo=delta[0],delta_vs_legacy_hi=delta[1]))
    return pd.DataFrame(rows)

def figures(q,m,out):
    z=m[m.scope=='frozen'];binary=['ITU','Svanstrom','SEU']
    fig,ax=plt.subplots(1,2,figsize=(12,7),layout='constrained')
    for a,key,title in zip(ax,['AUC','PD_at_PFA5_descriptive'],['ROC AUC (fixed high-is-drone direction)','Retrospective PD at PFA ≤ 5%']):
        v=z.pivot(index='feature',columns='domain',values=key).reindex(index=SHORT,columns=binary)
        im=a.imshow(v,vmin=0,vmax=1,cmap='viridis',aspect='auto');a.set_xticks(range(3),binary);a.set_yticks(range(len(SHORT)),SHORT if a is ax[0] else ['']*len(SHORT));a.set_title(title)
        for i in range(len(v)):
            for j in range(3):
                s=v.iloc[i,j];a.text(j,i,f'{s:.3f}',ha='center',va='center',color='white' if s<.45 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,shrink=.7);fig.savefig(out/'01_feature_performance.png',dpi=150);plt.close(fig)
    keys=['legacy_comb_broad','local_comb_broad','acf_repeat','ridge_q25_db','weighted_agreement']
    fig,ax=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    for a,d in zip(ax,binary):
        v=q[q.domain==d];y=v.label.eq('drone')
        for k in keys:
            f,t=roc(y,v[k]);a.step(f,t,where='post',label=k)
        a.plot([0,1],[0,1],'--',color='gray');a.axvline(.05,ls=':',color='gray');a.set(xlim=(0,1),ylim=(0,1.02),xlabel='PFA',ylabel='PD',title=d);a.legend(fontsize=7)
    fig.savefig(out/'02_feature_roc.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    for a,k in zip(ax.flat,['local_comb_broad','acf_repeat','acf_prominence','ridge_q25_db','ridge_support','weighted_agreement']):
        groups=list(q.groupby(['domain','stratum'],sort=False));a.boxplot([g[k] for _,g in groups],showfliers=False);a.set_xticks(range(1,len(groups)+1),[f'{d}\n{s}' for (d,s),_ in groups],rotation=55,ha='right',fontsize=7);a.set_title(k);a.grid(axis='y',alpha=.2)
    fig.savefig(out/'03_feature_distributions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for a,sc in zip(ax,['real_background_only','replay_only_negative']):
        v=q[(q.domain=='SEU') & (q.stratum!=('controlled_replay' if sc=='real_background_only' else 'real_background'))];y=v.label.eq('drone')
        for k in keys:
            f,t=roc(y,v[k]);a.step(f,t,where='post',label=k)
        a.plot([0,1],[0,1],'--',color='gray');a.axvline(.05,ls=':',color='gray');a.set(title=sc.replace('_',' '),xlabel='PFA',ylabel='PD',xlim=(0,1),ylim=(0,1.02));a.legend(fontsize=7)
    fig.savefig(out/'04_seu_negative_sensitivity.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,9),layout='constrained')
    for a,d in zip(ax.flat,DOMAINS):
        v=q[q.domain==d]
        for s,g in v.groupby('stratum'):
            h=g[g.acf_candidate_hz>0];a.scatter(h.ridge_median_hz,h.acf_candidate_hz,s=10,alpha=.5,label=s)
        a.plot([80,500],[80,500],'--',color='gray');a.set(title=d,xlim=(75,505),ylim=(75,505),xlabel='Median spectral ridge spacing (Hz)',ylabel='ACF repeat candidate (Hz)');a.legend(fontsize=7)
    fig.savefig(out/'05_spectral_acf_agreement.png',dpi=150);plt.close(fig)

def selftest():
    t=np.arange(FS)/FS; rng=np.random.default_rng(42)
    x=sum(.08/k*np.cos(2*np.pi*k*250*t) for k in range(1,9))*32768
    z=extract(x); scaled=extract(x*.2); silence=extract(np.zeros(FS));low=extract(.2*32768*np.cos(2*np.pi*30*t));noise=extract(32768*.05*rng.normal(size=FS))
    req(abs(z['legacy_candidate_hz']-250)<=12,'Legacy candidate')
    req(abs(z['acf_candidate_hz']-250)<=4 and z['acf_repeat']>.6,'Periodic ACF')
    req(z['acf_repeat']>noise['acf_repeat'] and z['acf_repeat']>low['acf_repeat'],'Reject aperiodic/slow controls')
    req(silence['acf_repeat']==0 and silence['ridge_support']==0,'Silence')
    req(low['legacy_acf_max']>.8 and low['acf_repeat']<.01 and z['strict_agreement']>.9 and z['ridge_support']>.9,'Slow variation counterexample and strong ridge')
    for k in SHORT: req(abs(z[k]-scaled[k])<1e-5,'Gain invariance '+k)
    req(auc([1,0],[1,1])==.5 and envelope([1,0],[1,1])==0 and np.isnan(auc([1],[1])),'ROC ties or missing negatives')
    # Verify a drifting harmonic comb tracks a bounded synthetic ridge.
    c=np.zeros((len(GRID),20));ix=np.arange(60,80);c[ix,np.arange(20)]=12
    req(np.array_equal(trace_ridge(c),ix),'Ridge tracking')
    # End-to-end synthetic tables/plots including DDL positive-only and SEU replay.
    rows=[]
    for d in DOMAINS:
        for i in range(6):
            label='drone' if i<3 or d=='DDL' else 'background';st=label
            if d=='SEU' and label!='drone':st='controlled_replay' if i==3 else 'real_background'
            rows.append(dict(domain=d,group=str(i),label=label,stratum=st,**(z if label=='drone' else noise)))
    q=pd.DataFrame(rows);m,_=evaluate(q);req(m[(m.domain=='DDL')].AUC.isna().all(),'DDL invalid AUC')
    boot=bootstrap(q,20);req(len(boot)==3*len(SHORT) and np.isfinite(boot.auc_lo).all(),'Cluster bootstrap smoke test')
    with tempfile.TemporaryDirectory() as td:
        figures(q,m,Path(td));req(len(list(Path(td).glob('*.png')))==5,'Plot smoke test')
    print('Synthetic comb, ACF periodicity, low-frequency/noise controls, gain, ridge, tied ROC, tables, cluster bootstrap and 5 plots: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--bootstrap',type=int,default=400);a=ap.parse_args();req(a.bootstrap>=20,'At least 20 bootstrap draws');selftest()
    if a.self_test:return
    import analyze_cross_dataset_failures as old
    import analyze_signal_root_causes as prior
    req(not OUT.exists(),'Output exists; preserve or rename it before re-running')
    start=time.perf_counter();data=old.load_all()
    prov=read(old.checked(prior.OUT/'provenance.json'))
    req(prov['script_sha256']==sha(Path(prior.__file__)),'Prior script differs from completed run')
    previous=pd.read_csv(old.checked(prior.OUT/'all_window_signal_metrics.csv',prov['outputs']['all_window_signal_metrics.csv']))
    req(len(previous)==2138 and not previous.duplicated(['domain','filename']).any(),'Previous identity')
    for p in (Path(__file__),Path(old.__file__),Path(prior.__file__)):old.checked(p)
    rows=[]
    for d,(v,D,S,F) in data.items():
        prev=previous[previous.domain==d].set_index('filename').loc[v.filename].reset_index();y=v.label.eq('drone').to_numpy();wrong=np.sum(D.drop(columns=old.COMP).to_numpy(bool)!=y[:,None],axis=1)
        req(np.array_equal(wrong,prev.policies_wrong),'Frozen decision mismatch '+d)
        for k in ['label','group','stratum']:req(prev[k].astype(str).equals(v[k].astype(str)),f'{d} {k} mismatch')
        get=prior.audio_loader(d,v,old)
        for i,r in prev.iterrows():
            z=extract(get(i));req(abs(z['legacy_comb_broad']-r.comb_db)<1e-7 and abs(z['legacy_comb_narrow']-r.in_band_comb_db)<1e-7 and abs(z['legacy_acf_max']-r.acf_peak)<1e-7,'Legacy feature parity '+d+' '+r.filename)
            rows.append(dict(domain=d,filename=r.filename,label=r.label,group=r.group,stratum=r.stratum,policies_wrong=int(r.policies_wrong),**z))
            if (i+1)%200==0:print(f'{d}: {i+1}/{len(v)} verified',flush=True)
        print(f'{d}: {len(v)} windows; legacy parity PASS',flush=True)
    q=pd.DataFrame(rows);m,c=evaluate(q);b=bootstrap(q,a.bootstrap)
    for p,h in old.H.items():req(sha(p)==h,'Input changed '+str(p))
    OUT.mkdir(parents=True);q.to_csv(OUT/'window_features.csv',index=False);m.to_csv(OUT/'feature_metrics.csv',index=False);c.to_csv(OUT/'conditional_quantiles.csv',index=False);b.to_csv(OUT/'group_bootstrap.csv',index=False)
    figures(q,m,OUT)
    write(OUT/'provenance.json',dict(scope='post-hoc development only; no model fit, no deployment threshold selection; no claim of independent validation',features=FEATURES,bootstrap_reps=a.bootstrap,bootstrap_seed=42,inputs={str(p.relative_to(ROOT)):h for p,h in old.H.items()},outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
    for k in ('AUC','PD_at_PFA5_descriptive'):
        print('\n'+k+' (fixed score direction; DDL not estimable)\n'+m[m.scope=='frozen'].pivot(index='feature',columns='domain',values=k).reindex(SHORT).round(3).to_string())
    print('\nSEU NEGATIVE-POLICY SENSITIVITY\n'+m[m.domain=='SEU'].pivot(index='feature',columns='scope',values='AUC').reindex(SHORT).round(3).to_string())
    print('\nPAIRED GROUP BOOTSTRAP (AUC delta vs broad legacy comb)\n'+b[['domain','feature','delta_vs_legacy_lo','delta_vs_legacy_hi']].round(3).to_string(index=False))
    print(f'\nSaved 5 PNG figures and 4 CSV tables to {OUT}; elapsed {time.perf_counter()-start:.1f}s. No model changes.',flush=True)

if __name__=='__main__':main()
