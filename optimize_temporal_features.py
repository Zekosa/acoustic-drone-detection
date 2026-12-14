"""Phase 5.6: temporal energy and persistence sweep. Training only.
Run from project root: python optimize_temporal_features.py [--no-show]
Requires the previous project scripts, audio and saved multiband decisions.
"""
from pathlib import Path
import argparse, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import spectrogram
from scipy.special import expit
import audit_dsp_features as audit
import optimize_frequency_bands as bands
import optimize_multiband_fusion as fusion

OUT=Path('results/temporal_optimization')
FS=22050
LENGTHS=(256,512,1024,2048,4096)
OVERLAPS=(0,50,75)
BANDS=((5500,6500),(4500,6500),(1750,2000),(1500,2500))
HARD=(-125,-120,-115,-110,-105)
SOFT=((-120,2),(-120,5),(-110,2),(-110,5))
LEVEL=('mean','p10','p25','median','p75','p90','max','trimmed_mean')
VAR=('std','iqr','max_minus_median','p90_minus_median')
STATS=LEVEL+VAR+tuple(f'hard_{t}' for t in HARD)+tuple(f'soft_{t}_s{s}' for t,s in SOFT)
SPECS=[(n,o,lo,hi,stat) for n in LENGTHS for o in OVERLAPS for lo,hi in BANDS for stat in STATS]
NAMES=[f'{stat} {lo}-{hi} N{n} O{o}' for n,o,lo,hi,stat in SPECS]
SIGNED=[(i,s) for i,sp in enumerate(SPECS) for s in ((1,-1) if sp[-1] in VAR else (1,))]
SNAMES=[NAMES[i]+(' (low)' if s<0 else ' (high)') for i,s in SIGNED]
FAMILIES=['level','hard','soft','variability','overall']
REFS=['Original median','Wide median','Selected weighted 3','Selected OR 3']
LIMITS=fusion.LIMITS
CHUNK=96

def require(ok,msg):
    if not ok: raise ValueError(msg)

def db(p): return 10*np.log10(np.maximum(p,1e-30))

def statistics(p):
    # p: bands x frames, linear one-sided density averaged over bins.
    d=db(p); q=db(np.quantile(p,[.1,.25,.5,.75,.9],axis=1)); med=q[2]
    ordered=np.sort(p,axis=1); trim=int(.1*p.shape[1]); trimmed=ordered[:,trim:p.shape[1]-trim]
    mx=db(np.max(p,axis=1))
    vals=[db(p.mean(1)),q[0],q[1],med,q[3],q[4],mx,db(trimmed.mean(1)),d.std(1),q[3]-q[1],mx-med,q[4]-med]
    vals += [(d>=t).mean(1) for t in HARD]
    vals += [expit((d-t)/s).mean(1) for t,s in SOFT]
    return np.stack(vals,axis=1)

def extract(x,fs=FS,details=False):
    x=np.asarray(x,float); require(fs==FS and x.shape==(FS,) and np.isfinite(x).all(),'Invalid waveform')
    result=[]; trace={}
    for n in LENGTHS:
        f,t,P=spectrogram(x,fs=FS,window='hann',nperseg=n,noverlap=3*n//4,nfft=n,detrend=False,scaling='density',mode='psd')
        p=np.stack([P[(f>=lo)&(f<hi)].mean(0) for lo,hi in BANDS])
        for o in OVERLAPS:
            stride=(100-o)//25; pp=p[:,::stride]
            require(pp.shape[1]==1+(FS-n)//(n*stride//4),'Frame count mismatch')
            result.append(statistics(pp).ravel())
            if details and o==75: trace[n]=(t,db(p[0]),db(p[1]))
    a=np.concatenate(result); require(np.isfinite(a).all(),'Nonfinite features')
    return (a,trace) if details else a

BASE={s:SPECS.index((1024,75,5500,6500,s)) for s in STATS}
OLD={'mean':'temporal_mean_db','median':'temporal_median_db','max':'temporal_max_db','max_minus_median':'transient_db','hard_-120':'persistence','std':'variability_db'}

def sanity():
    rng=np.random.default_rng(42); x=rng.normal(size=FS)*.001
    a=extract(x); assert len(a)==len(SPECS)
    for n in LENGTHS:
        for o in OVERLAPS:
            f,t,P=spectrogram(x,fs=FS,window='hann',nperseg=n,noverlap=n*o//100,nfft=n,detrend=False,scaling='density',mode='psd')
            p=np.stack([P[(f>=lo)&(f<hi)].mean(0) for lo,hi in BANDS]); i=SPECS.index((n,o,*BANDS[0],STATS[0])); np.testing.assert_allclose(a[i:i+len(BANDS)*len(STATS)],statistics(p).ravel(),atol=1e-9,rtol=0)
    p=10**(np.array([[-130.,-120.,-110.],[-110.,-100.,-90.]])/10); v=statistics(p)
    np.testing.assert_allclose(v[:,STATS.index('hard_-120')],[2/3,1]); assert v[1,STATS.index('soft_-120_s2')]>v[0,STATS.index('soft_-120_s2')]
    assert np.isfinite(extract(np.zeros(FS))).all()
    print('Numerical checks (overlap reuse, frame count, persistence, silence): PASS')

def family(stat):
    return 'level' if stat in LEVEL else 'variability' if stat in VAR else 'hard' if stat.startswith('hard') else 'soft'

META=pd.DataFrame([dict(index=j,feature=SNAMES[j],family=family(SPECS[i][-1]),frame=SPECS[i][0],overlap=SPECS[i][1],band=f'{SPECS[i][2]}-{SPECS[i][3]}',statistic=SPECS[i][-1],direction=s) for j,(i,s) in enumerate(SIGNED)])

def orient(X): return X[:,[i for i,s in SIGNED]]*np.array([s for i,s in SIGNED])

def cv(Z,y,g,k,seed):
    n=Z.shape[1]; tp=np.zeros((n,len(LIMITS))); fp=tp.copy(); macro=tp.copy(); ng=0
    for held in fusion.group_folds(y,g,k,seed):
        cal=~held; yy=y[held]; gg=g[held]; groups=[gg==group for group in np.unique(gg[yy])]; ng+=len(groups)
        for j in range(0,n,CHUNK):
            sl=slice(j,j+CHUNK); th=fusion.cutoffs(Z[cal & ~y,sl]); pred=Z[held,sl,None]>th[None,:,:]
            tp[sl]+=pred[yy].sum(0); fp[sl]+=pred[~yy].sum(0)
            for m in groups: macro[sl]+=pred[m].mean(0)
    out=META.loc[META.index.repeat(len(LIMITS))].reset_index(drop=True).copy(); out['limit']=np.tile(LIMITS,n); out['PD']=(tp/y.sum()).ravel(); out['PFA']=(fp/(~y).sum()).ravel(); out['macro_PD']=(macro/ng).ravel(); return out

def choose(tab,fam):
    q=tab if fam=='overall' else tab[tab.family==fam]; good=q[q.PFA<=.05+1e-12]; feasible=not good.empty
    q=good.sort_values(['macro_PD','PD','PFA','index','limit'],ascending=[False,False,True,True,True]) if feasible else q.sort_values(['PFA','macro_PD','PD','index'],ascending=[True,False,False,True]); return dict(q.iloc[0],inner_feasible=feasible)

def nested(Z,y,g,folds):
    pred={f'Selected {m}':np.zeros(len(y),bool) for m in FAMILIES}; rows=[]
    for k,held in enumerate(folds,1):
        cal=~held; tab=cv(Z[cal],y[cal],g[cal],4,100+k)
        for fam in FAMILIES:
            c=choose(tab,fam); j=int(c['index']); th=float(fusion.cutoffs(Z[cal & ~y,j,None],[c['limit']])[0,0]); name=f'Selected {fam}'; pred[name][held]=Z[held,j]>th
            rows.append(dict(outer_fold=k,detector=name,**c,threshold=th,held_PD=pred[name][held&y].mean(),held_PFA=pred[name][held&~y].mean()))
        print(f'Outer fold {k}/{len(folds)} complete',flush=True)
    return pred,pd.DataFrame(rows)

def rank(Z,y):
    rows=[]
    for j in range(Z.shape[1]):
        z=Z[:,j]; r=audit.roc(y,z); th=fusion.cutoffs(z[~y,None],[.05])[0,0]; m=audit.metrics(y,z>th)
        rows.append(dict(AUC=r['auc'],AP=r['ap'],PD5=m['PD'],PFA5=m['PFA'],threshold=th,unique_scores=len(np.unique(z)),drone_at_max=int(np.sum(y&(z==z.max()))),background_at_max=int(np.sum(~y&(z==z.max())))))
    return pd.concat([META,pd.DataFrame(rows)],axis=1).sort_values('AUC',ascending=False)

def plots(full,pred,summary,gt,ct,ranking,X,details,selected):
    from matplotlib.colors import ListedColormap
    names=list(pred); y=full.label.to_numpy()=='drone'
    # Same representative cases; no arbitrary loudness normalization.
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    roles=['A_none','D_most','H only','B00 FP (H/T/fusion)']
    for ax,role in zip(axes.flat,roles):
        r=selected[selected.role==role].iloc[0] if (selected.role==role).any() else selected.iloc[0]
        for n in LENGTHS:
            t,d,_=details[r.filename][n]; ax.plot(t,d,label=f'N={n}',lw=1)
        ax.axhline(-120,ls=':',color='gray'); ax.set(title=Path(r.filename).stem+' '+r.role,xlabel='Time [s]',ylabel='5.5–6.5 kHz PSD [dB re 1/Hz]'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(OUT/'01_frame_length_examples.png',dpi=150)
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for ax,stat in zip(axes.flat,['median','p25','hard_-120','soft_-120_s2']):
        for b in [f'{lo}-{hi}' for lo,hi in BANDS]:
            q=ranking[(ranking.statistic==stat)&(ranking.band==b)&(ranking.overlap==75)&(ranking.direction==1)].set_index('frame').loc[list(LENGTHS)]; ax.plot(LENGTHS,100*q.PD5,'o-',label=b)
        ax.set(xscale='log',xticks=LENGTHS,xticklabels=LENGTHS,ylim=(0,100),title=stat,xlabel='Frame length [samples], overlap 75%',ylabel='Full training PD at ≤5% PFA [%]'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(OUT/'02_frame_length_sweep.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,stat in zip(axes,['hard_-120','soft_-120_s2']):
        z=X[:,BASE[stat]]; 
        for mask,label in [(~y,'Background'),(y,'Drone')]:
            a=np.sort(z[mask]); ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=label)
        t=fusion.cutoffs(z[~y,None],[.05])[0,0]; ax.axvline(t,ls='--',color='black',label='5% calibration cutoff (> rule)'); ax.set(title=stat+' — original band / frame',xlabel='Persistence score',ylabel='Empirical CDF',xlim=(-.02,1.02)); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(OUT/'03_persistence_saturation.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(15,7),layout='constrained')
    for r in summary.itertuples(): axes[0].scatter(100*r.PFA,100*r.PD,label=r.detector,s=60)
    axes[0].axvline(5,ls=':',color='black'); axes[0].set(xlabel='Actual held-out PFA [%]',ylabel='Held-out PD [%]'); axes[0].legend(fontsize=8); axes[0].grid(alpha=.25)
    tab=ct.pivot(index='detector',columns='cohort',values='PD').loc[names,list(fusion.COHORTS)]; counts=ct.pivot(index='detector',columns='cohort',values='detected').loc[names,list(fusion.COHORTS)]
    im=axes[1].imshow(tab,aspect='auto',vmin=0,vmax=1); axes[1].set_xticks(range(4),fusion.COHORTS,rotation=20); axes[1].set_yticks(range(len(names)),names); axes[1].set_title('Fixed cohort recovery counts')
    for i in range(len(names)):
        for j in range(4): axes[1].text(j,i,str(counts.iloc[i,j]),ha='center',va='center',color='black' if tab.iloc[i,j]>.6 else 'white')
    fig.colorbar(im,ax=axes[1]); fig.savefig(OUT/'04_nested_and_cohorts.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(16,9),layout='constrained')
    for ax,mask,title in zip(axes,[y,~y],['Drone decisions','Background decisions']):
        gg=full.group.to_numpy()[mask]; edges=np.r_[0,np.flatnonzero(gg[1:]!=gg[:-1])+1,len(gg)]; mat=np.array([pred[n][mask]==y[mask] for n in names]); ax.imshow(mat,aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap=ListedColormap(['#b84b38','#278369']))
        for k in edges[1:-1]: ax.axvline(k-.5,color='black',lw=.6)
        ax.set_xticks((edges[:-1]+edges[1:]-1)/2,[s.replace('drone_interval_','D').replace('background_block_','B') for s in gg[edges[:-1]]],rotation=45); ax.set_yticks(range(len(names)),[f'{n} ({100*mat[i].mean():.1f}%)' for i,n in enumerate(names)]); ax.set_title(title+' — green correct / red incorrect')
    fig.savefig(OUT/'05_class_decisions.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(15,8),layout='constrained')
    for ax,cls in zip(axes,['drone','background']):
        t=gt[gt.label==cls].pivot(index='detector',columns='group',values='positive_rate').loc[names]; im=ax.imshow(t,aspect='auto',vmin=0,vmax=1); ax.set_yticks(range(len(names)),names); ax.set_xticks(range(len(t.columns)),[s.replace('drone_interval_','D').replace('background_block_','B') for s in t.columns],rotation=40); ax.set_title(cls+(' group PD [%]' if cls=='drone' else ' group PFA [%]'))
        for i in range(len(names)):
            for j in range(len(t.columns)): ax.text(j,i,f'{100*t.iloc[i,j]:.0f}',ha='center',va='center',fontsize=8,color='black' if t.iloc[i,j]>.6 else 'white')
        fig.colorbar(im,ax=ax)
    fig.savefig(OUT/'06_group_rates.png',dpi=150)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--no-show',action='store_true'); a=p.parse_args(); start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); sanity()
    full,_,old,selected=bands.load(); y=full.label.to_numpy()=='drone'; g=full.group.to_numpy(); folds=fusion.group_folds(y,g,5,20261204); expected=np.sum(np.array(folds)*np.arange(1,6)[:,None],axis=0)
    saved=pd.read_csv(fusion.OUT/'per_recording_decisions.csv'); require(saved.filename.is_unique and len(saved)==len(full),'Previous decisions invalid'); saved=full[audit.META+['cohort']].merge(saved,on=audit.META+['cohort'],validate='one_to_one'); require(len(saved)==len(full) and np.array_equal(saved.outer_fold,expected),'Previous fold mismatch'); require(np.array_equal(bands.bool_array(saved.historical_F5_positive),old[:,4]),'Historical decisions mismatch')
    refs={n:bands.bool_array(saved[n]) for n in REFS}; print('Fixed cohorts and previous outer folds verified. Training only.')
    X=np.empty((len(full),len(SPECS))); details={}; ix={v:i for i,v in enumerate(full.filename)}; sel=set(selected.filename)
    order=list(dict.fromkeys(ix[v] for v in selected.filename))+[i for i,v in enumerate(full.filename) if v not in sel]
    for count,i in enumerate(order,1):
        r=full.iloc[i]; path=bands.ROOT/r.filename; info=sf.info(path); require(info.format=='WAV' and info.subtype=='PCM_16' and info.channels==1 and info.frames==FS and info.samplerate==FS,f'Invalid WAV {path}'); x,fs=sf.read(path,dtype='float64')
        if r.filename in sel: X[i],details[r.filename]=extract(x,fs,True)
        else: X[i]=extract(x,fs)
        for stat,col in OLD.items(): require(np.isclose(X[i,BASE[stat]],r[col],atol=1e-7,rtol=0),f'Original feature mismatch {r.filename} {col}')
        if count%250==0 or count==len(full): print(f'Processed {count}/{len(full)}',flush=True)
    print('Original F4–F9 numerical regression: PASS for all clips')
    np.savez_compressed(OUT/'temporal_scores.npz',filename=full.filename.to_numpy(dtype=str),feature=np.array(NAMES),scores=X)
    Z=orient(X); ranking=rank(Z,y); ranking.to_csv(OUT/'feature_ranking.csv',index=False)
    new,choices=nested(Z,y,g,folds); pred={**refs,**new}; summary,gt,ct=fusion.diagnostics(full,y,g,pred,old)
    for tag,n in [('OR3','Selected OR 3'),('W3','Selected weighted 3')]:
        r=refs[n]
        for i,key in enumerate(summary.detector):
            v=pred[key]
            for col,val in [('gained',y&v&~r),('lost',y&~v&r),('new_FP',~y&v&~r),('removed_FP',~y&~v&r)]: summary.loc[i,col+'_vs_'+tag]=int(val.sum())
    summary.to_csv(OUT/'nested_metrics.csv',index=False); gt.to_csv(OUT/'group_rates.csv',index=False); ct.to_csv(OUT/'cohort_recovery.csv',index=False); choices.to_csv(OUT/'outer_selected_rules.csv',index=False)
    df=full[audit.META+['cohort']].copy(); df['outer_fold']=expected
    for n,v in pred.items(): df[n]=v
    df.to_csv(OUT/'per_recording_decisions.csv',index=False); df[y].to_csv(OUT/'drone_decisions.csv',index=False); df[~y].to_csv(OUT/'background_decisions.csv',index=False)
    df[y&(full.cohort=='A_none')&~np.logical_or.reduce(list(new.values()))].to_csv(OUT/'original_failures_missed_by_all_new_selected.csv',index=False)
    search=cv(Z,y,g,5,90210); search.to_csv(OUT/'full_training_cv_search.csv',index=False); configs={}
    for fam in FAMILIES:
        c=choose(search,fam); j=int(c['index']); configs[fam]={**{k:c[k] for k in ('feature','family','frame','overlap','band','statistic','direction','limit','PD','PFA','macro_PD')},'threshold':float(fusion.cutoffs(Z[~y,j,None],[c['limit']])[0,0]),'comparison':'strictly_greater'}
    (OUT/'provisional_configs.json').write_text(json.dumps(configs,indent=2,default=lambda v:v.item()),encoding='utf-8')
    plots(full,pred,summary,gt,ct,ranking,X,details,selected)
    cols=['feature','AUC','PD5','PFA5','unique_scores','drone_at_max','background_at_max']; print('\nTOP 12 BY AUC\n'+ranking[cols].head(12).to_string(index=False,float_format=lambda x:f'{x:.4f}')); print('\nTOP 12 BY TRAINING PD AT 5% PFA\n'+ranking.sort_values(['PD5','AUC'],ascending=False)[cols].head(12).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    base=ranking[ranking.feature.isin([NAMES[BASE[s]]+' (high)' for s in ['median','hard_-120','soft_-120_s2','soft_-120_s5','soft_-110_s2','soft_-110_s5']])]; print('\nPERSISTENCE REGRESSION AND SATURATION\n'+base[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    cols=['detector','PD','PFA','macro_PD','recovered_A','gained_vs_OR3','lost_vs_OR3','new_FP_vs_OR3','removed_FP_vs_OR3']; print('\nNESTED HELD-OUT RESULTS (same outer folds)\n'+summary[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nOUTER SELECTED RULES\n'+choices[['outer_fold','detector','feature','limit','inner_feasible','held_PD','held_PFA']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f'\n{len(SPECS)} raw features, {len(SIGNED)} oriented scores; saved to {OUT}; elapsed {time.perf_counter()-start:.2f} s'); print('Training-development only. No fusion or final threshold changes; validation/test untouched.')
    if not a.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
