"""Phase 5.7: spectral slope, multiscale spectral dynamics and D07 diagnosis.
Run from project root: python investigate_spectral_dynamics.py [--no-show]
Requires previously used project scripts and training outputs. No downloads.
"""
from pathlib import Path
import argparse, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import spectrogram
import audit_dsp_features as audit
import optimize_frequency_bands as bands
import optimize_multiband_fusion as fusion
import investigate_spectral_shape as shape
import optimize_temporal_features as temporal

OUT=Path('results/spectral_dynamics')
FS=22050; N=1024; HOP=256
LAGS=(4,8,16,32)
SLOPE_BANDS=((1000,2500),(2500,4000),(4000,6500),(5000,7000),(6500,9500),(1000,9500))
LEVEL_BANDS=((1500,2500),(2500,4000),(4500,6500),(5000,7000),(6500,9500))
RATIOS=(((5000,7000),(80,1000)),((4500,6500),(1500,2500)),((6500,9500),(1500,2500)),((5000,7000),(2500,4000)))
SPECS=[('slope',f'{lo}-{hi}',0) for lo,hi in SLOPE_BANDS]+[('level',f'{lo}-{hi}',0) for lo,hi in LEVEL_BANDS]+[('ratio',f'{a[0]}-{a[1]}/{b[0]}-{b[1]}',0) for a,b in RATIOS]+[(m,f'{lo}-{hi}',lag) for m in ('consistency','flux') for lo,hi in shape.BANDS for lag in LAGS]
NAMES=[f'{m} {b}'+(f' L{l}' if l else '') for m,b,l in SPECS]
SIGNED=[(i,s) for i in range(len(NAMES)) for s in (1,-1)]
META=pd.DataFrame([dict(index=j,feature=NAMES[i]+(' (high)' if s==1 else ' (low)'),family=SPECS[i][0],band=SPECS[i][1],lag=SPECS[i][2],direction=s) for j,(i,s) in enumerate(SIGNED)])
FAMILIES=['slope','level','ratio','consistency','flux','overall']
LIMITS=fusion.LIMITS
REFS=['Original median','Wide median','Selected weighted 3','Selected OR 3','Selected hard','Selected soft','Selected level','Selected variability']

def req(ok,msg):
    if not ok: raise ValueError(msg)

def stft(x):
    x=np.asarray(x,float); req(x.shape==(FS,) and np.isfinite(x).all(),'Invalid waveform')
    f,t,P=spectrogram(x,fs=FS,window='hann',nperseg=N,noverlap=N-HOP,nfft=N,detrend=False,scaling='density',mode='psd')
    req(P.shape==(513,83),'Unexpected STFT dimensions'); return f,t,P

def slope(f,q):
    # q: normalized bin powers; relative floor preserves uniform gain invariance.
    a=f/1000; a=a-a.mean(); d=10*np.log10(np.maximum(q,1e-12)); return (a@d)/(a@a)

def dynamics(q,lag):
    a,b=q[:,:-lag],q[:,lag:]
    sim=np.clip(np.sum(a*b,axis=0)/(np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)),0,1)
    flux=.5*np.abs(a-b).sum(axis=0)
    return sim,flux

def extract(x,details=False):
    f,t,P=stft(x); mask=(f>=80)&(f<11000); Q=shape.prob(P[mask]); ff=f[mask]
    active=P[mask].sum(axis=0)>0
    def band(lo,hi): return Q[(ff>=lo)&(ff<hi)]
    def level(lo,hi): return 10*np.log10(np.maximum(band(lo,hi).mean(0),1e-12))
    vals={}; traces={}
    for lo,hi in SLOPE_BANDS:
        v=slope(ff[(ff>=lo)&(ff<hi)],band(lo,hi)); vals['slope',f'{lo}-{hi}',0]=np.median(v[active]) if active.any() else 0.
    for lo,hi in LEVEL_BANDS:
        v=level(lo,hi); vals['level',f'{lo}-{hi}',0]=np.median(v[active]) if active.any() else -120.
    for a,b in RATIOS:
        v=level(*a)-level(*b); vals['ratio',f'{a[0]}-{a[1]}/{b[0]}-{b[1]}',0]=np.median(v[active]) if active.any() else 0.
    for lo,hi in shape.BANDS:
        q=shape.prob(P[(f>=lo)&(f<hi)])
        for lag in LAGS:
            sim,flux=dynamics(q,lag)
            for m,v in [('consistency',sim),('flux',flux)]:
                vals[m,f'{lo}-{hi}',lag]=np.median(v); traces[m,f'{lo}-{hi}',lag]=v
    z=np.array([vals[s] for s in SPECS]); req(np.isfinite(z).all(),'Nonfinite feature')
    if details: return z,(ff,10*np.log10(np.maximum(np.median(Q,axis=1),1e-12)),t,traces)
    return z

def sanity():
    f=np.arange(1000,2001,100); q=10**((-20-8*f/1000)/10)[:,None]*np.ones((1,5)); np.testing.assert_allclose(slope(f,q),-8,atol=1e-10)
    a=np.array([[.2,.2,.8,.8],[.8,.8,.2,.2]]); sim,flux=dynamics(a,2); np.testing.assert_allclose(flux,.6); np.testing.assert_allclose(sim, .32/.68)
    rng=np.random.default_rng(42); x=.01*rng.normal(size=FS); z=extract(x)
    np.testing.assert_allclose(z,extract(x*.01),atol=1e-8,rtol=0); assert np.isfinite(extract(np.zeros(FS))).all()
    old=shape.extract(x)
    for i,(m,b,l) in enumerate(SPECS):
        if l==4: np.testing.assert_allclose(z[i],old[shape.NAMES.index(m+' '+b)],atol=1e-10)
    print('Numerical checks (known slope, gain invariance, lag-4 regression, silence, flux): PASS')

def load_npz(path,full):
    with np.load(path,allow_pickle=False) as d:
        ids=pd.Index(d['filename'].astype(str)); names=list(d['feature'].astype(str)); X=d['scores']
    req(ids.is_unique and len(ids)==len(full) and len(set(names))==len(names),'Invalid score archive '+str(path)); ix=ids.get_indexer(full.filename); req((ix>=0).all() and X.shape==(len(ids),len(names)) and np.isfinite(X).all(),'Score archive mismatch '+str(path)); return X[ix],names

def cv(Z,y,g,k,seed):
    n=Z.shape[1]; tp=np.zeros((n,len(LIMITS))); fp=tp.copy(); macro=tp.copy(); ng=0
    for held in fusion.group_folds(y,g,k,seed):
        th=fusion.cutoffs(Z[~held&~y]); p=Z[held,:,None]>th[None,:,:]; yy=y[held]; gg=g[held]; tp+=p[yy].sum(0); fp+=p[~yy].sum(0)
        for group in np.unique(gg[yy]): macro+=p[gg==group].mean(0); ng+=1
    r=META.loc[META.index.repeat(len(LIMITS))].reset_index(drop=True).copy(); r['limit']=np.tile(LIMITS,n); r['PD']=(tp/y.sum()).ravel(); r['PFA']=(fp/(~y).sum()).ravel(); r['macro_PD']=(macro/ng).ravel(); return r

def nested(Z,y,g,folds):
    pred={f'Dynamics {m}':np.zeros(len(y),bool) for m in FAMILIES}; rows=[]
    for k,held in enumerate(folds,1):
        cal=~held; tab=cv(Z[cal],y[cal],g[cal],4,100+k)
        for fam in FAMILIES:
            c=temporal.choose(tab,fam); j=int(c['index']); th=float(fusion.cutoffs(Z[cal&~y,j,None],[c['limit']])[0,0]); name=f'Dynamics {fam}'; pred[name][held]=Z[held,j]>th
            rows.append(dict(outer_fold=k,detector=name,**c,threshold=th,held_PD=pred[name][held&y].mean(),held_PFA=pred[name][held&~y].mean()))
        print(f'Outer fold {k}/{len(folds)} complete',flush=True)
    return pred,pd.DataFrame(rows)

def rank(Z,y):
    rows=[]
    for j in range(Z.shape[1]):
        r=audit.roc(y,Z[:,j]); th=fusion.cutoffs(Z[~y,j,None],[.05])[0,0]; m=audit.metrics(y,Z[:,j]>th); rows.append(dict(AUC=r['auc'],AP=r['ap'],PD5=m['PD'],PFA5=m['PFA']))
    return pd.concat([META,pd.DataFrame(rows)],axis=1).sort_values('AUC',ascending=False)

def read(row):
    path=bands.ROOT/row.filename; info=sf.info(path); req(info.format=='WAV' and info.subtype=='PCM_16' and info.channels==1 and info.frames==FS and info.samplerate==FS,f'Invalid WAV {path}'); return sf.read(path,dtype='float64')[0]

def d07(full,y,fold_id,refs,T,tnames,choices):
    ids=np.flatnonzero(full.group.to_numpy()=='drone_interval_07'); req(len(ids)>0,'Missing D07')
    k=int(fold_id[ids[0]]); rule=choices[(choices.outer_fold==k)&(choices.detector=='Selected variability')]; req(len(rule)==1,'Missing D07 variability rule'); r=rule.iloc[0]; name=str(r.feature).rsplit(' (',1)[0]; raw=T[:,tnames.index(name)]; direction=int(r.direction); th=float(r.threshold); score=direction*raw; held=fold_id==k
    req(np.array_equal(score[held]>th,refs['Selected variability'][held]),'D07 fold decision regression failed')
    target=ids[0]; bg=np.flatnonzero(held&~y); near=lambda ix: sorted(ix,key=lambda i:abs(score[i]-score[target]))[:2]
    picks=list(ids)+near(bg[score[bg]>th])+near(bg[score[bg]<=th]); rows=[]
    for i in picks:
        rows.append(dict(filename=full.filename.iloc[i],group=full.group.iloc[i],label=full.label.iloc[i],outer_fold=k,feature=name,direction=direction,raw_value=raw[i],oriented_score=score[i],threshold=th,margin=score[i]-th,detected=score[i]>th))
    table=pd.DataFrame(rows); table.to_csv(OUT/'d07_diagnostic.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for i in picks:
        f,t,P=spectrogram(read(full.iloc[i]),fs=FS,window='hann',nperseg=int(r.frame),noverlap=int(r.frame)*int(r.overlap)//100,detrend=False,scaling='density',mode='psd'); lo,hi=map(int,str(r.band).split('-')); d=temporal.db(P[(f>=lo)&(f<hi)].mean(0)); ax[0].plot(t,d-d.mean(),lw=1,label=Path(full.filename.iloc[i]).stem+f' ({raw[i]:.2f})')
    ax[0].set(title=f'D07 and same-fold background comparisons: {name}',xlabel='Time [s]',ylabel='Frame PSD minus clip mean [dB]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.25)
    for mask,label in [(held&~y,'Held-out background'),(held&y,'Held-out drone')]:
        v=np.sort(score[mask]); ax[1].step(v,np.arange(1,len(v)+1)/len(v),where='post',label=label)
    ax[1].axvline(th,color='black',ls='--',label='Calibration cutoff'); ax[1].axvline(score[target],color='tab:red',ls=':',label='D07 score'); ax[1].set(title='Same outer fold: variability score distribution',xlabel='Oriented variability score (larger = drone)',ylabel='Empirical CDF'); ax[1].legend(); ax[1].grid(alpha=.25); fig.savefig(OUT/'01_d07_variability.png',dpi=150)
    print(f'\nD07 DIAGNOSTIC: {len(ids)} training clip(s), outer fold {k}; held-out background count {len(bg)}'); print(table.to_string(index=False)); print(f'Same-fold background positive rate for this rule: {(score[bg]>th).mean():.4f}')

def correlation(full,T,tnames,X):
    names=['p10 1500-2500 N512 O0','hard_-120 1500-2500 N512 O50','soft_-120_s2 1500-2500 N512 O0','median 5500-6500 N1024 O75']; a={n:T[:,tnames.index(n)] for n in names}; a['harmonic_score']=full.harmonic_score.to_numpy(); a['slope 5000-7000']=X[:,NAMES.index('slope 5000-7000')]; a['level 5000-7000']=X[:,NAMES.index('level 5000-7000')]; a['consistency 1000-2500 L4']=X[:,NAMES.index('consistency 1000-2500 L4')]; a['flux 1000-2500 L4']=X[:,NAMES.index('flux 1000-2500 L4')]; df=pd.DataFrame(a); fig,axes=plt.subplots(1,3,figsize=(17,6),layout='constrained')
    for ax,mask,label in zip(axes,[np.ones(len(full),bool),full.label=='drone',full.label=='background'],['All training','Drone only','Background only']):
        c=df.loc[mask].corr(method='spearman'); c.to_csv(OUT/f'correlation_{label.lower().replace(" ","_")}.csv'); im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(a)),list(a),rotation=90,fontsize=7); ax.set_yticks(range(len(a)),list(a),fontsize=7); ax.set_title(label)
        for i in range(len(a)):
            for j in range(len(a)): ax.text(j,i,f'{c.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7)
    fig.colorbar(im,ax=axes,shrink=.6); fig.savefig(OUT/'02_feature_correlations.png',dpi=150)

def plots(full,pred,summary,gt,ct,ranking,X,details,selected):
    # Selected case spectra and fitted slopes; zoom on the actual hypothesis.
    fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True,sharey=True,layout='constrained')
    for r in selected.drop_duplicates('filename').itertuples():
        f,d,_,_=details[r.filename]; ax=axes[0 if r.label=='drone' else 1]; m=(f>=4000)&(f<=8500); ax.plot(f[m]/1000,d[m],label=Path(r.filename).stem+' '+r.role,lw=.9)
    for ax,label in zip(axes,['Drone','Background']): ax.axvspan(5,7,alpha=.12,color='gray'); ax.set(title=label+' selected recordings',ylabel='Median normalized bin power [dB]'); ax.legend(fontsize=7,ncol=3); ax.grid(alpha=.2)
    axes[-1].set_xlabel('Frequency [kHz]'); fig.savefig(OUT/'03_spectral_decay.png',dpi=150)
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for ax,(m,metric) in zip(axes.flat,[('consistency','AUC'),('flux','AUC'),('consistency','PD5'),('flux','PD5')]):
        for b in [f'{lo}-{hi}' for lo,hi in shape.BANDS]:
            # Same direction for each family across all lags; reverse results retained in CSV.
            q=ranking[(ranking.family==m)&(ranking.band==b)&(ranking.direction==(1 if m=='consistency' else -1))].set_index('lag').loc[list(LAGS)]; ax.plot(np.array(LAGS)*HOP/FS*1000,q[metric],'o-',label=b)
        ax.set(title=m+' — '+metric,xlabel='Frame separation [ms]',ylabel=metric,ylim=(0,1)); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2)
    fig.savefig(OUT/'04_multiscale_sweep.png',dpi=150)
    # Reuse prior plotting implementation for operating points, class decisions and groups.
    old_out=shape.OUT; old_families=shape.FAMILIES
    try:
        shape.OUT=OUT; shape.FAMILIES=[]
        shape.plot_results(full,ranking,pred,summary,gt,ct)
        # Prior helper saves an empty ranking figure when families=[]; remove it.
        plt.close(plt.get_fignums()[-4]); (OUT/'03_feature_ranking.png').unlink(missing_ok=True)
        for a,b in [('04_nested_and_cohorts.png','05_nested_and_cohorts.png'),('05_class_decisions.png','06_class_decisions.png'),('06_group_rates.png','07_group_rates.png')][::-1]: (OUT/a).replace(OUT/b)
    finally: shape.OUT=old_out; shape.FAMILIES=old_families

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--no-show',action='store_true'); a=p.parse_args(); start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); sanity()
    full,_,old,selected=bands.load(); y=full.label.to_numpy()=='drone'; g=full.group.to_numpy(); folds=fusion.group_folds(y,g,5,20261204); expected=np.sum(np.array(folds)*np.arange(1,6)[:,None],axis=0)
    saved=pd.read_csv(temporal.OUT/'per_recording_decisions.csv'); req(saved.filename.is_unique and len(saved)==len(full),'Previous decisions invalid'); saved=full[audit.META+['cohort']].merge(saved,on=audit.META+['cohort'],validate='one_to_one'); req(len(saved)==len(full) and np.array_equal(saved.outer_fold,expected),'Previous fold mismatch'); refs={n:bands.bool_array(saved[n]) for n in REFS}
    T,tnames=load_npz(temporal.OUT/'temporal_scores.npz',full); S,snames=load_npz(shape.OUT/'shape_scores.npz',full); choices_old=pd.read_csv(temporal.OUT/'outer_selected_rules.csv',float_precision='round_trip')
    print('Fixed cohorts, score archive IDs and previous outer folds verified. Training only.')
    d07(full,y,expected,refs,T,tnames,choices_old)
    X=np.empty((len(full),len(SPECS))); details={}; ix={v:i for i,v in enumerate(full.filename)}; sel=set(selected.filename); order=list(dict.fromkeys(ix[v] for v in selected.filename))+[i for i,v in enumerate(full.filename) if v not in sel]
    for count,i in enumerate(order,1):
        r=full.iloc[i]; x=read(r)
        if r.filename in sel: X[i],details[r.filename]=extract(x,True)
        else: X[i]=extract(x)
        if count%500==0 or count==len(full): print(f'Processed {count}/{len(full)}',flush=True)
    for i,(m,b,l) in enumerate(SPECS):
        if l==4: np.testing.assert_allclose(X[:,i],S[:,snames.index(m+' '+b)],atol=1e-8,rtol=0,err_msg='Lag-4 regression '+m+' '+b)
    print('Original lag-4 consistency and flux regression: PASS for all clips')
    np.savez_compressed(OUT/'dynamics_scores.npz',filename=full.filename.to_numpy(dtype=str),feature=np.array(NAMES),scores=X)
    Z=X[:,[i for i,s in SIGNED]]*np.array([s for i,s in SIGNED]); ranking=rank(Z,y); ranking.to_csv(OUT/'feature_ranking.csv',index=False); new,choices=nested(Z,y,g,folds); pred={**refs,**new}; summary,gt,ct=fusion.diagnostics(full,y,g,pred,old)
    for tag,n in [('hard','Selected hard'),('OR3','Selected OR 3')]:
        r=refs[n]
        for i,key in enumerate(summary.detector):
            v=pred[key]
            for col,val in [('gained',y&v&~r),('lost',y&~v&r),('new_FP',~y&v&~r),('removed_FP',~y&~v&r)]: summary.loc[i,col+'_vs_'+tag]=int(val.sum())
    summary.to_csv(OUT/'nested_metrics.csv',index=False); gt.to_csv(OUT/'group_rates.csv',index=False); ct.to_csv(OUT/'cohort_recovery.csv',index=False); choices.to_csv(OUT/'outer_selected_rules.csv',index=False)
    df=full[audit.META+['cohort']].copy(); df['outer_fold']=expected
    for n,v in pred.items(): df[n]=v
    df.to_csv(OUT/'per_recording_decisions.csv',index=False); df[y].to_csv(OUT/'drone_decisions.csv',index=False); df[~y].to_csv(OUT/'background_decisions.csv',index=False); df[y&(full.cohort=='A_none')&~np.logical_or.reduce(list(pred.values()))].to_csv(OUT/'original_failures_missed_by_all_displayed.csv',index=False)
    search=cv(Z,y,g,5,90210); search.to_csv(OUT/'full_training_cv_search.csv',index=False); configs={}
    for fam in FAMILIES:
        c=temporal.choose(search,fam); j=int(c['index']); configs[fam]={**{k:c[k] for k in ('feature','family','band','lag','direction','limit','PD','PFA','macro_PD')},'threshold':float(fusion.cutoffs(Z[~y,j,None],[c['limit']])[0,0]),'comparison':'strictly_greater'}
    (OUT/'provisional_configs.json').write_text(json.dumps(configs,indent=2,default=lambda v:v.item()),encoding='utf-8')
    correlation(full,T,tnames,X); plots(full,pred,summary,gt,ct,ranking,X,details,selected)
    cols=['feature','AUC','PD5','PFA5']; print('\nTOP 3 BY AUC PER FAMILY\n'+ranking.groupby('family',sort=False).head(3)[cols].to_string(index=False)); print('\nTOP 10 BY TRAINING PD5\n'+ranking.sort_values(['PD5','AUC'],ascending=False).head(10)[cols].to_string(index=False))
    cols=['detector','PD','PFA','macro_PD','recovered_A','gained_vs_hard','lost_vs_hard','new_FP_vs_hard','removed_FP_vs_hard']; print('\nNESTED HELD-OUT RESULTS (same outer folds)\n'+summary[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}')); print('\nOUTER SELECTED OVERALL\n'+choices[choices.detector=='Dynamics overall'][['outer_fold','feature','limit','inner_feasible','held_PD','held_PFA']].to_string(index=False))
    print(f'\n{len(SPECS)} raw features, {len(SIGNED)} oriented scores; saved to {OUT}; elapsed {time.perf_counter()-start:.2f} s'); print('Training-development only. No fusion or final threshold changes; validation/test untouched.')
    if not a.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
