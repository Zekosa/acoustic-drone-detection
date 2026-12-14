"""Training-only autocorrelation optimization. Run from repository root.
python optimize_autocorrelation_features.py [--check-only] [--no-show]
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
from scipy.fft import rfft, irfft, next_fast_len
import build_training_features as base
import audit_dsp_features as audit
import optimize_frequency_bands as bands
import optimize_multiband_fusion as fusion
import investigate_spectral_dynamics as dynamics
import investigate_spectral_shape as shape
import optimize_harmonic_features as harmonic

OUT=Path('results/autocorrelation_optimization'); FS=base.FS
CHANNELS=[('wave',80,1500),('wave',300,3000),('wave',1500,3500),('wave',80,6500),('wave',1000,2500),('wave',2500,4500),('wave',4500,6500),('env',1000,2500),('env',2500,4500),('env',4500,6500)]
LENGTHS=(1024,2048,4096); RANGES=((80,350),(80,170),(170,350))
METHODS=('median','p25','p75','persist30','persist50','persist70','stability50','fixed','repeat2')
LIMITS=fusion.LIMITS; MAXLAG=int(np.floor(2*FS/80))+1
FILTERS={c:butter(4,c[1:],btype='bandpass',fs=FS,output='sos') for c in CHANNELS}
FAMILIES=('wave','env','overall')

def req(ok,msg):
    if not ok: raise ValueError(msg)

def specs():
    rows=[]
    for typ,lo,hi in CHANNELS:
        for n in LENGTHS:
            for low,high in RANGES:
                for m in METHODS:
                    rows.append(dict(index=len(rows),feature=f'{typ} {lo}-{hi} N{n} {low}-{high} {m}',family=typ,band=f'{lo}-{hi}',frame=n,f0_low=low,f0_high=high,method=m))
    return pd.DataFrame(rows)
META=specs(); NAMES=META.feature.tolist()
ORIGINAL=[NAMES.index('wave 80-1500 N4096 80-350 '+m) for m in ('median','persist50','stability50')]

def acf(frames):
    """Linear, overlap-energy normalized ACF, no circular wraparound."""
    x=np.asarray(frames,float); x=x-x.mean(axis=1,keepdims=True); n=x.shape[1]
    L=min(MAXLAG,n-1); k=np.arange(L+1); nf=next_fast_len(2*n-1)
    X=rfft(x,n=nf,axis=1); c=irfft(abs(X)**2,n=nf,axis=1)[:,:L+1]
    e=np.concatenate([np.zeros((len(x),1)),np.cumsum(x*x,axis=1)],axis=1)
    den=np.sqrt(np.maximum(e[:,n-k]*(e[:,n,None]-e[:,k]),0))
    return np.clip(np.divide(c,den,out=np.zeros_like(c),where=den>1e-30),-1,1)

def summarize(rho,low,high,original_pairs=None):
    lo=int(np.ceil(FS/high)); hi=int(np.floor(FS/low)); lags=np.arange(lo,hi+1)
    # Match scipy find_peaks exactly, including its plateau convention.
    peak=np.zeros((len(rho),len(lags)),bool)
    for i,r in enumerate(rho):
        p,_=find_peaks(r[:hi+1]); p=p[(p>=lo)&(p<=hi)&(r[p]>0)]; peak[i,p-lo]=True
    v=np.where(peak,rho[:,lags],0); j=v.argmax(axis=1); strength=v.max(axis=1)
    freq=np.where(strength>0,FS/lags[j],np.nan)
    if original_pairs is not None: strength,freq=original_pairs.T
    reliable=(strength>=.5)&np.isfinite(freq)
    stability=0.
    if reliable.any():
        centre=np.median(freq[reliable]); stability=np.mean(reliable&(abs(freq-centre)<=.1*centre))
    # Fixed lag: one period candidate explains the median frame.
    fixed=max(0.,np.median(rho[:,lags],axis=0).max())
    # Require positive correlation at both one and two candidate periods.
    rep=np.maximum(0,np.minimum(rho[:,lags],rho[:,2*lags])).max(axis=1)
    z=[np.median(strength),np.percentile(strength,25),np.percentile(strength,75),*(np.mean(strength>=p) for p in (.3,.5,.7)),stability,fixed,np.median(rep)]
    return z,strength,freq

def extract(x,details=False):
    req(np.asarray(x).shape==(FS,) and np.isfinite(x).all(),'Invalid waveform'); out=[]; diag={}
    for c in CHANNELS:
        typ,lo,hi=c; signal=sosfiltfilt(FILTERS[c],x)
        if typ=='env': signal=np.abs(hilbert(signal))
        for n in LENGTHS:
            hop=n//4; frames=np.lib.stride_tricks.sliding_window_view(signal,n)[::hop]; rho=acf(frames)
            for low,high in RANGES:
                pairs=None
                if c==CHANNELS[0] and n==4096 and (low,high)==(80,350):
                    pairs=np.array([base.autocorrelation(frame) for frame in frames])
                z,s,f=summarize(rho,low,high,pairs); out.extend(z)
                if details and n==2048 and (low,high)==(80,350):
                    diag[c]=((np.arange(len(frames))*hop+n/2)/FS,rho,s,f)
    z=np.asarray(out); req(z.shape==(len(META),) and np.isfinite(z).all(),'Invalid features')
    return (z,diag) if details else z

def sanity():
    rng=np.random.default_rng(42); t=np.arange(FS)/FS; x=.025*np.cos(2*np.pi*200*t)+.005*rng.normal(size=FS)
    a=extract(x); orig=base.extract_features(x)
    np.testing.assert_allclose(a[ORIGINAL],[orig[k] for k in ('autocorr_strength','periodicity_persistence','frequency_stability')],atol=1e-9,rtol=0)
    np.testing.assert_allclose(a,extract(x*.5),atol=1e-9,rtol=0)
    np.testing.assert_allclose(extract(np.zeros(FS)),0,atol=1e-12)
    frame=np.cos(2*np.pi*np.arange(2048)/100); r=acf(frame[None,:])[0]; assert r[100]>.9999 and r[50]<-.9999
    # Amplitude-modulated carrier: its envelope repeats at 200 Hz.
    am=(1+.8*np.cos(2*np.pi*200*t))*np.cos(2*np.pi*5500*t); z,d=extract(am,True)
    assert np.median(d[('env',4500,6500)][2])>.9
    assert np.all((a>=0)&(a<=1+1e-12))
    print('Numerical checks (F11-F13, gain, silence, known period, AM envelope, bounds): PASS')

def rank(Z,y):
    rows=[]
    for j in range(Z.shape[1]):
        r=audit.roc(y,Z[:,j]); th=fusion.cutoffs(Z[~y,j,None],[.05])[0,0]; m=audit.metrics(y,Z[:,j]>th)
        rows.append(dict(AUC=r['auc'],AP=r['ap'],PD5=m['PD'],PFA5=m['PFA']))
    return pd.concat([META,pd.DataFrame(rows)],axis=1).sort_values('AUC',ascending=False)

def cv(Z,y,g,k,seed):
    n=Z.shape[1]; tp=np.zeros((n,len(LIMITS))); fp=tp.copy(); macro=tp.copy(); ng=0
    for held in fusion.group_folds(y,g,k,seed):
        th=fusion.cutoffs(Z[~held&~y]); p=Z[held,:,None]>th[None,:,:]; yy=y[held]; gg=g[held]; tp+=p[yy].sum(0); fp+=p[~yy].sum(0)
        for group in np.unique(gg[yy]): macro+=p[gg==group].mean(0); ng+=1
    r=META.loc[META.index.repeat(len(LIMITS))].reset_index(drop=True).copy(); r['limit']=np.tile(LIMITS,n); r['PD']=(tp/y.sum()).ravel(); r['PFA']=(fp/(~y).sum()).ravel(); r['macro_PD']=(macro/ng).ravel(); return r

def choose(tab,fam):
    q=tab if fam=='overall' else tab[tab.family==fam]; good=q[q.PFA<=.05+1e-12]; feasible=not good.empty
    q=good.sort_values(['macro_PD','PD','PFA','index','limit'],ascending=[False,False,True,True,True]) if feasible else q.sort_values(['PFA','macro_PD','PD','index'],ascending=[True,False,False,True])
    return dict(q.iloc[0],inner_feasible=feasible)

def nested(Z,y,g,folds):
    pred={f'ACF {m}':np.zeros(len(y),bool) for m in FAMILIES}; pred.update({f'Original F{i}':np.zeros(len(y),bool) for i in (11,12,13)}); rows=[]
    for k,held in enumerate(folds,1):
        cal=~held; tab=cv(Z[cal],y[cal],g[cal],4,100+k)
        for fam in FAMILIES:
            c=choose(tab,fam); j=int(c['index']); th=float(fusion.cutoffs(Z[cal&~y,j,None],[c['limit']])[0,0]); name=f'ACF {fam}'; pred[name][held]=Z[held,j]>th
            rows.append(dict(outer_fold=k,detector=name,**c,threshold=th,held_PD=pred[name][held&y].mean(),held_PFA=pred[name][held&~y].mean()))
        for i,j in zip((11,12,13),ORIGINAL):
            th=fusion.cutoffs(Z[cal&~y,j,None],[.05])[0,0]; pred[f'Original F{i}'][held]=Z[held,j]>th
        print(f'Outer fold {k}/{len(folds)} complete',flush=True)
    return pred,pd.DataFrame(rows)

def case_plot(cases,details):
    fig,ax=plt.subplots(len(cases),3,figsize=(14,3*len(cases)),squeeze=False,layout='constrained')
    for i,(name,role) in enumerate(cases):
        d=details[name]
        for c,label,color in [(('wave',80,1500),'Original band waveform','tab:blue'),(('wave',1500,3500),'Mid-band waveform','tab:orange'),(('env',4500,6500),'High-band envelope','tab:green')]:
            t,r,s,f=d[c]; k=np.arange(r.shape[1]); ax[i,0].plot(1000*k/FS,np.median(r,axis=0),label=label,color=color); ax[i,1].plot(t,s,label=label,color=color); ax[i,2].plot(t,f,'.-',label=label,color=color)
        ax[i,0].set(title=f'{Path(name).stem} | {role}',xlabel='Lag [ms]',ylabel='Median correlation',xlim=(0,25),ylim=(-1,1)); ax[i,1].set(title='Frame peak strength',xlabel='Time [s]',ylim=(0,1)); ax[i,2].set(title='Estimated repetition frequency',xlabel='Time [s]',ylabel='Hz',ylim=(70,360))
        for a in ax[i]: a.grid(alpha=.25)
    for a in ax[0]: a.legend(fontsize=8)
    fig.savefig(OUT/'01_acf_examples.png',dpi=150)

def ranking_plot(ranking):
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for a,metric in zip(ax,['AUC','PD5']):
        q=ranking[(ranking.method=='median')&(ranking.f0_low==80)&(ranking.f0_high==350)]
        for c in CHANNELS:
            r=q[(q.family==c[0])&(q.band==f'{c[1]}-{c[2]}')].set_index('frame').loc[list(LENGTHS)]
            a.plot(range(3),r[metric],'o-',label=f'{c[0]} {c[1]}-{c[2]}')
        a.set_xticks(range(3),LENGTHS); a.set(xlabel='Frame length',ylabel=metric,title='Matched median-strength comparison',ylim=(0,1)); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.savefig(OUT/'02_matched_parameters.png',dpi=150)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--check-only',action='store_true'); p.add_argument('--no-show',action='store_true'); a=p.parse_args(); start=time.perf_counter(); sanity()
    if a.check_only:return
    OUT.mkdir(parents=True,exist_ok=True); full,_,old,selected=bands.load(); y=full.label.to_numpy()=='drone'; g=full.group.to_numpy(); folds=fusion.group_folds(y,g,5,20261204); expected=np.sum(np.array(folds)*np.arange(1,6)[:,None],axis=0)
    prev=pd.read_csv(harmonic.OUT/'per_recording_decisions.csv'); req(prev.filename.is_unique and len(prev)==len(full),'Previous decisions invalid'); prev=full[audit.META+['cohort']].merge(prev,on=audit.META+['cohort'],validate='one_to_one'); req(len(prev)==len(full) and np.array_equal(prev.outer_fold,expected),'Previous fold mismatch')
    refnames=['Original median','Wide median','Selected OR 3','Selected hard','Harmonic overall','Harmonic nonharmonic4']; refs={n:bands.bool_array(prev[n]) for n in refnames}
    failure=pd.read_csv(harmonic.OUT/'original_failure_union.csv'); req(failure.filename.is_unique and len(failure)==489,'Invalid original failure archive'); old_remaining=set(failure.loc[~bands.bool_array(failure.any_detector_positive),'filename']); req(len(old_remaining)==26,'Unexpected remaining failure count')
    req(set(failure.filename)==set(full.loc[full.cohort=='A_none','filename']),'Cohort mismatch')
    print('Fixed cohorts and previous outer folds verified. Training only.')
    cases=[]
    for role in ['A_none','D_most','B00 FP (H/T/fusion)']:
        q=selected[selected.role==role];
        if len(q): cases.append((q.iloc[0].filename,role))
    for group in ('drone_interval_32','drone_interval_33'):
        q=full[(full.group==group)&~refs['Harmonic overall']&refs['Original median']];
        if len(q): cases.append((q.iloc[0].filename,group+' H missed / T detected'))
    for name in sorted(old_remaining)[:1]: cases.append((name,'Remaining failure'))
    needed={n for n,_ in cases}; details={}; Z=np.empty((len(full),len(META)))
    for i,r in enumerate(full.itertuples(index=False)):
        x=dynamics.read(r)
        if r.filename in needed: Z[i],details[r.filename]=extract(x,True)
        else: Z[i]=extract(x)
        if (i+1)%250==0 or i+1==len(full):print(f'Processed {i+1}/{len(full)}',flush=True)
    np.testing.assert_allclose(Z[:,ORIGINAL],full[['autocorr_strength','periodicity_persistence','frequency_stability']].to_numpy(),rtol=0,atol=1e-7,err_msg='Original F11-F13 regression failed'); print('Original F11-F13 regression: PASS for all clips')
    np.savez_compressed(OUT/'autocorrelation_scores.npz',filename=full.filename.to_numpy(dtype=str),feature=np.array(NAMES),scores=Z)
    ranking=rank(Z,y); ranking.to_csv(OUT/'feature_ranking.csv',index=False); new,choices=nested(Z,y,g,folds); pred={**refs,**new}; summary,gt,ct=fusion.diagnostics(full,y,g,pred,old)
    for tag,n in [('harmonic','Harmonic overall'),('hard','Selected hard')]:
        ref=refs[n]
        for i,key in enumerate(summary.detector):
            v=pred[key]
            for col,mask in [('gained',y&v&~ref),('lost',y&~v&ref),('new_FP',~y&v&~ref),('removed_FP',~y&~v&ref)]: summary.loc[i,col+'_vs_'+tag]=int(mask.sum())
    rem=full.filename.isin(old_remaining).to_numpy(); union=np.logical_or.reduce([new[f'ACF {m}'] for m in FAMILIES]); summary['recovered_remaining26']=[int(np.sum(rem&pred[n])) for n in summary.detector]
    summary.to_csv(OUT/'nested_metrics.csv',index=False); gt.to_csv(OUT/'group_rates.csv',index=False); ct.to_csv(OUT/'cohort_recovery.csv',index=False); choices.to_csv(OUT/'outer_selected_rules.csv',index=False)
    df=full[audit.META+['cohort']].copy(); df['outer_fold']=expected
    for n,v in pred.items():df[n]=v
    df.to_csv(OUT/'per_recording_decisions.csv',index=False); df[y].to_csv(OUT/'drone_decisions.csv',index=False); df[~y].to_csv(OUT/'background_decisions.csv',index=False)
    fail=df[rem].copy(); fail['new_acf_union_positive']=union[rem]; fail.to_csv(OUT/'remaining26_diagnostic.csv',index=False); fail[~fail.new_acf_union_positive].to_csv(OUT/'original_failures_remaining.csv',index=False)
    print(f'Remaining 26: {int(np.sum(rem&union))} recovered by ACF diagnostic union; {int(np.sum(rem&~union))} remain. Not a calibrated detector.')
    search=cv(Z,y,g,5,90210); search.to_csv(OUT/'full_training_cv_search.csv',index=False); configs={}
    for fam in FAMILIES:
        c=choose(search,fam); j=int(c['index']); configs[fam]={**c,'threshold':float(fusion.cutoffs(Z[~y,j,None],[c['limit']])[0,0]),'comparison':'strictly_greater'}
    (OUT/'provisional_configs.json').write_text(json.dumps(configs,indent=2,default=lambda v:v.item()),encoding='utf-8')
    case_plot(cases,details); ranking_plot(ranking)
    old_out,old_families=shape.OUT,shape.FAMILIES
    try:
        shape.OUT=OUT; shape.FAMILIES=[]; before=set(plt.get_fignums()); shape.plot_results(full,ranking,pred,summary,gt,ct); newfig=sorted(set(plt.get_fignums())-before); plt.close(newfig[0]); (OUT/'03_feature_ranking.png').unlink(missing_ok=True)
    finally:shape.OUT=old_out; shape.FAMILIES=old_families
    cols=['feature','AUC','PD5','PFA5']; print('\nMATCHED WAVEFORM / ENVELOPE (N2048, 80-350 Hz, median)\n'+ranking[(ranking.frame==2048)&(ranking.f0_low==80)&(ranking.f0_high==350)&(ranking.method=='median')&ranking.band.isin(['1000-2500','2500-4500','4500-6500'])][cols].to_string(index=False)); print('\nTOP 12 BY AUC\n'+ranking.head(12)[cols].to_string(index=False)); print('\nTOP 12 BY PD5\n'+ranking.sort_values(['PD5','AUC'],ascending=False).head(12)[cols].to_string(index=False))
    cols=['detector','PD','PFA','macro_PD','recovered_A','recovered_remaining26','gained_vs_harmonic','lost_vs_harmonic','new_FP_vs_harmonic','removed_FP_vs_harmonic']; print('\nNESTED HELD-OUT RESULTS (same outer folds)\n'+summary[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}')); print('\nOUTER SELECTED RULES\n'+choices[['outer_fold','detector','feature','limit','inner_feasible','held_PD','held_PFA']].to_string(index=False))
    print(f'\n{len(META)} features; saved to {OUT}; elapsed {time.perf_counter()-start:.2f} s'); print('Training-development only. No fusion or final threshold changes; validation/test untouched.')
    if not a.no_show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
