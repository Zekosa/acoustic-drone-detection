"""Phase 5.4: frequency-band screening on training data only.
Run from project root, alongside audit_dsp_features.py.
python optimize_frequency_bands.py [--no-show]
No downloads. Original cohort and detector decisions remain unchanged.
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import soundfile as sf
from scipy.signal import periodogram, spectrogram
import audit_dsp_features as audit

OUT = Path('results/frequency_band_optimization')
ROOT = Path('data/itu')
FAIL = Path('results/dsp_failure_analysis')
FS = 22050
EDGES = np.arange(0, 11001, 250)
WIDTHS = (250, 500, 1000, 2000)
METHODS = ('absolute', 'relative', 'median')
COHORTS = ('A_none', 'B_few', 'C_moderate', 'D_most')
BANDS = [(lo, lo+w) for w in WIDTHS for lo in range(0,11000-w+1,250)]
BASE = BANDS.index((5500,6500))
CANDIDATES = [(m, j) for m in METHODS for j,(lo,hi) in enumerate(BANDS)
              if m != 'relative' or (lo >= hi-lo and hi+(hi-lo)<=11000)]
NAMES = [f'{m} {BANDS[j][0]}-{BANDS[j][1]}' for m,j in CANDIDATES]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def db(x):
    return 10*np.log10(np.maximum(x, 1e-30))


def atomic_sums(f, p):
    """Sum bins in half-open 250 Hz bands, avoiding subtracting large sums."""
    idx = np.searchsorted(f, EDGES, side='left')
    counts = np.diff(idx)
    require((counts > 0).all(), 'Empty atomic band')
    sums = np.add.reduceat(p[:idx[-1]], idx[:-1], axis=0)
    return sums, counts


def band_totals(sums, counts):
    """Combine atomic bands into candidate bands; keep true bin counts."""
    values, ns = [], []
    for w in WIDTHS:
        n = w//250
        # All windows of n adjacent atomic bands, sum across last axis.
        values.append(np.lib.stride_tricks.sliding_window_view(sums,n,axis=0).sum(axis=-1))
        ns.append(np.lib.stride_tricks.sliding_window_view(counts,n).sum(axis=-1))
    return np.concatenate(values,axis=0), np.concatenate(ns)


# For relative PSD, both same-width reference flanks must fit the scan.
LEFT = np.array([BANDS.index((lo-(hi-lo),lo)) if lo>=hi-lo else 0 for lo,hi in BANDS])
RIGHT = np.array([BANDS.index((hi,hi+(hi-lo))) if hi+(hi-lo)<=11000 else 0 for lo,hi in BANDS])
VALID_REL = np.array([lo>=hi-lo and hi+(hi-lo)<=11000 for lo,hi in BANDS])


def extract(x, fs=FS):
    require(fs==FS and x.shape==(FS,) and np.isfinite(x).all(), 'Unexpected WAV format or length')
    f,p = periodogram(x,fs=FS,window='hann',detrend=False,scaling='density')
    totals, counts = band_totals(*atomic_sums(f,p))
    absolute = db(totals/counts)
    relative = np.full(len(BANDS),np.nan)
    j = np.flatnonzero(VALID_REL)
    ref = (totals[LEFT[j]]+totals[RIGHT[j]])/(counts[LEFT[j]]+counts[RIGHT[j]])
    relative[j] = absolute[j]-db(ref)
    f,t,S = spectrogram(x,fs=FS,window='hann',nperseg=1024,noverlap=768,
                         nfft=1024,detrend=False,scaling='density',mode='psd')
    require(S.shape==(513,83),'Unexpected STFT dimensions')
    totals,counts = band_totals(*atomic_sums(f,S))
    median = db(np.median(totals/counts[:,None],axis=1))
    return {'absolute':absolute,'relative':relative,'median':median}


def vectorize(values):
    return np.array([values[m][j] for m,j in CANDIDATES])


def sanity():
    rng=np.random.default_rng(42)
    t=np.arange(FS)/FS
    for x in (np.zeros(FS), .1*np.sin(2*np.pi*6000*t)+.01*rng.normal(size=FS),rng.normal(size=FS)*.01):
        result=extract(x)
        f,p=periodogram(x,fs=FS,window='hann',detrend=False,scaling='density')
        fs,_,S=spectrogram(x,fs=FS,window='hann',nperseg=1024,noverlap=768,
                            nfft=1024,detrend=False,scaling='density',mode='psd')
        for j,(lo,hi) in enumerate(BANDS):
            mask=(f>=lo)&(f<hi)
            b=(fs>=lo)&(fs<hi)
            a=db(np.mean(p[mask])); med=db(np.median(np.mean(S[b,:],axis=0)))
            np.testing.assert_allclose(result['absolute'][j],a,atol=1e-9,rtol=0)
            np.testing.assert_allclose(result['median'][j],med,atol=1e-9,rtol=0)
            if VALID_REL[j]:
                w=hi-lo; ref=((f>=lo-w)&(f<lo))|((f>=hi)&(f<hi+w))
                np.testing.assert_allclose(result['relative'][j],a-db(np.mean(p[ref])),atol=1e-9,rtol=0)
    print('Band aggregation numerical checks: PASS')


def bool_array(s):
    z=s.astype(str).str.lower()
    require(z.isin(['true','false','1','0']).all(),'Invalid decision values')
    return z.isin(['true','1']).to_numpy()


def load():
    full,dev=audit.load_data()
    saved=pd.read_csv(audit.OUT/'per_recording_decisions.csv')
    cohorts=pd.read_csv(FAIL/'all_drone_cohorts.csv')
    keys=audit.META
    require(saved.filename.is_unique and cohorts.filename.is_unique,'Duplicate diagnostic IDs')
    cols=[f'F{i}_held_positive' for i in range(1,14)]+['fusion_held_positive']
    full=full.merge(saved[keys+cols],on=keys,validate='one_to_one')
    require(len(full)==3844,'Missing decisions')
    full=full.merge(cohorts[keys+['cohort']],on=keys,how='left',validate='one_to_one')
    full.loc[full.label=='background','cohort']='background'
    y=full.label.to_numpy()=='drone'
    decisions=np.column_stack([bool_array(full[c]) for c in cols])
    expected=np.select([decisions.sum(1)==0,decisions.sum(1)<=3,decisions.sum(1)<=7],COHORTS[:3],default=COHORTS[3])
    require(np.array_equal(expected[y],full.loc[y,'cohort'].to_numpy()),'Fixed cohort membership mismatch')
    require(full.cohort.value_counts().to_dict()=={'C_moderate':1324,'B_few':1311,'background':700,'A_none':489,'D_most':20},'Unexpected cohort counts')
    selected=pd.read_csv(FAIL/'selected_cases.csv')
    require(selected.filename.isin(full.filename).all(),'Selected examples not in training')
    return full,dev,decisions,selected


def read_clip(row):
    path=ROOT/row.filename
    info=sf.info(path)
    require(info.format=='WAV' and info.subtype=='PCM_16' and info.channels==1 and info.frames==FS and info.samplerate==FS, f'Invalid WAV: {path}')
    x,fs=sf.read(path,dtype='float64')
    return extract(x,fs)


def regression(row, values):
    for m,col in [('absolute','target_db'),('relative','ratio_db'),('median','temporal_median_db')]:
        require(np.isclose(values[m][BASE],getattr(row,col),atol=1e-7,rtol=0),f'Original-band regression failed: {row.filename} {col}: {values[m][BASE]} vs {getattr(row,col)}')


def plot_selected(full, selected, X, index):
    bands=[j for j,(lo,hi) in enumerate(BANDS) if hi-lo==1000]
    ids=[CANDIDATES.index(('median',j)) for j in bands]
    centers=np.array([sum(BANDS[j])/2 for j in bands])/1000
    fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True,sharey=True,layout='constrained')
    colors=dict(zip(COHORTS,['#b5473b','#d38a35','#7b9bad','#27866a']))
    for ax,label in zip(axes,['drone','background']):
        for r in selected.drop_duplicates('filename').itertuples():
            i=index[r.filename]
            if full.label.iloc[i]!=label: continue
            cohort=full.cohort.iloc[i]
            ax.plot(centers,X[i,ids],label=f'{Path(r.filename).stem} | {r.role}',
                    color=colors.get(cohort,None),alpha=.85,linewidth=1.3)
        ax.axvline(6,color='black',linestyle=':',label='Original band center')
        ax.set(title=f'{label.capitalize()} selected examples: 1 kHz band median PSD',ylabel='PSD [dB re 1/Hz]')
        ax.grid(alpha=.25); ax.legend(fontsize=7,ncol=2,loc='best')
    axes[-1].set_xlabel('Band center [kHz]')
    fig.savefig(OUT/'01_selected_band_profiles.png',dpi=150)


def metrics(y,p,cohort,groups,old):
    result=audit.metrics(y,p)
    rate=pd.DataFrame({'y':y,'g':groups,'p':p}).groupby(['y','g']).p.mean()
    result['macro_PD']=rate.loc[True].mean(); result['macro_PFA']=rate.loc[False].mean()
    result['worst_group_PD']=rate.loc[True].min(); result['worst_group_PFA']=rate.loc[False].max()
    for c in COHORTS:
        mask=cohort==c
        result[c+'_detected']=int(p[mask].sum())
        result[c+'_PD']=p[mask].mean() if mask.any() else np.nan
    result['new_drones_vs_F5']=int((y&p&~old).sum())
    result['lost_drones_vs_F5']=int((y&~p&old).sum())
    result['new_FP_vs_F5']=int((~y&p&~old).sum())
    result['removed_FP_vs_F5']=int((~y&~p&old).sum())
    return result


def evaluate(full,X,old):
    y=full.label.to_numpy()=='drone'; groups=full.group.to_numpy(); cohort=full.cohort.to_numpy()
    masks=[groups==g for g in np.unique(groups)]
    # Separate held-out predictions per candidate, no held-out labels used for thresholds.
    P=np.zeros(X.shape,dtype=bool); rows=[]; folds=[]
    for k,(m,j) in enumerate(CANDIDATES):
        s=X[:,k]; curve=audit.roc(y,s)
        row=dict(candidate=NAMES[k],method=m,low_hz=BANDS[j][0],high_hz=BANDS[j][1],width_hz=BANDS[j][1]-BANDS[j][0],AUC=curve['auc'],AP=curve['ap'])
        for limit in (.01,.05,.10):
            threshold=audit.threshold_at(curve,limit)
            met=audit.metrics(y,s>=threshold)
            key=str(round(limit*100))
            row['full_PD_'+key]=met['PD']; row['full_PFA_'+key]=met['PFA']
        for mask in masks:
            t=audit.threshold_at(audit.roc(y[~mask],s[~mask]),.05)
            P[mask,k]=s[mask]>=t
            folds.append(dict(candidate=NAMES[k],group=groups[mask][0],threshold=t))
        row.update({'held_'+key:value for key,value in metrics(y,P[:,k],cohort,groups,old).items()})
        rows.append(row)
        if (k+1)%75==0: print('Candidates evaluated:',k+1,'/',len(CANDIDATES),flush=True)
    pd.DataFrame(folds).to_csv(OUT/'fold_thresholds.csv',index=False)
    return pd.DataFrame(rows),P


def shortlist(tab):
    # Predeclared views; no claim that selection on pooled held-out results is unbiased.
    feasible=tab[tab.held_PFA<=.05+1e-12]
    rows=[]
    for label,part,keys in [('best_AUC',tab,['AUC']),('best_full_PD5',tab,['full_PD_5']),
          ('best_held_macro_PD_at_actual_PFA5',feasible,['held_macro_PD','held_PD']),
          ('best_held_clip_PD_at_actual_PFA5',feasible,['held_PD','held_macro_PD']),
          ('best_recovery_at_actual_PFA5',feasible,['held_A_none_detected','held_macro_PD'])]:
        if not part.empty:
            rows.append(dict(selection=label,**part.sort_values(keys,ascending=False,kind='stable').iloc[0].to_dict()))
    # Always include each original band and best AUC for each feature family.
    for m in METHODS:
        part=tab[tab.method==m]
        for label,r in [('original',part[part.candidate==f'{m} 5500-6500'].iloc[0]),('best_AUC',part.sort_values('AUC',ascending=False).iloc[0])]:
            rows.append(dict(selection=f'{m}_{label}',**r.to_dict()))
    return pd.DataFrame(rows)


def plot_sweep(tab):
    fig,axes=plt.subplots(3,3,figsize=(17,10),layout='constrained')
    items=[('AUC','Full-training AUC',0,1),('held_macro_PD','Held-out mean drone-group PD',0,1),('held_PFA','Held-out actual PFA',0,.25)]
    for i,m in enumerate(METHODS):
        part=tab[tab.method==m]
        for j,(col,title,vmin,vmax) in enumerate(items):
            ax=axes[i,j]; z=np.full((4,44),np.nan)
            for r in part.itertuples(): z[WIDTHS.index(r.width_hz),r.low_hz//250]=getattr(r,col)
            im=ax.imshow(z,aspect='auto',origin='lower',extent=(-125,10875,-.5,3.5),vmin=vmin,vmax=vmax,cmap='viridis',interpolation='nearest')
            ax.set(yticks=range(4),yticklabels=WIDTHS,title=f'{m}: {title}',xlabel='Band start [Hz]',ylabel='Width [Hz]')
            ax.scatter([5500],[2],marker='x',color='red',s=50)
            fig.colorbar(im,ax=ax,shrink=.8,extend='max' if col=='held_PFA' else 'neither')
    fig.savefig(OUT/'02_frequency_sweep.png',dpi=150)


def plots_decisions(full,tab,P,short,old_decisions):
    y=full.label.to_numpy()=='drone'; groups=full.group.to_numpy(); cohort=full.cohort.to_numpy()
    names=['Original harmonic','Original fusion 75/25','Original median']
    predictions=[old_decisions[:,9],old_decisions[:,13],old_decisions[:,4]]
    for n in short.candidate.unique():
        if n=='median 5500-6500': continue
        names.append(n); predictions.append(P[:,NAMES.index(n)])
    pred=np.column_stack(predictions)
    overview=[]; group_rows=[]
    for j,n in enumerate(names):
        p=pred[:,j]; overview.append(dict(detector=n,**metrics(y,p,cohort,groups,old_decisions[:,4])))
        for (lab,g),part in full.assign(positive=p).groupby(['label','group']):
            group_rows.append(dict(detector=n,label=lab,group=g,clips=len(part),positive_rate=part.positive.mean()))
    pd.DataFrame(overview).to_csv(OUT/'shortlist_held_out_diagnostics.csv',index=False)
    pd.DataFrame(group_rows).to_csv(OUT/'shortlist_group_rates.csv',index=False)
    df=full[audit.META+['cohort']].copy()
    for j,n in enumerate(names): df[n]=pred[:,j]
    df.to_csv(OUT/'shortlist_decisions.csv',index=False)
    # Separate class panels, with failures isolated and ordered by original group.
    fig,axes=plt.subplots(2,1,figsize=(15,max(7,len(names)*.52)),layout='constrained')
    cmap=ListedColormap(['#bd5143','#27866a'])
    for ax,mask,title in [(axes[0],y,'Drone decisions'),(axes[1],~y,'Background decisions')]:
        ix=np.flatnonzero(mask); ix=ix[np.argsort(groups[ix],kind='stable')]
        correct=(pred[ix,:]==y[ix,None]).T
        ax.imshow(correct,aspect='auto',cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
        changes=np.r_[0,np.flatnonzero(groups[ix][1:]!=groups[ix][:-1])+1,len(ix)]
        for a,b in zip(changes[:-1],changes[1:]): ax.axvline(a-.5,color='black',linewidth=.5)
        ax.set(yticks=range(len(names)),yticklabels=[f'{n} ({correct[j].mean():.1%})' for j,n in enumerate(names)],xticks=[(a+b-1)/2 for a,b in zip(changes[:-1],changes[1:])],xticklabels=[groups[ix[a]].replace('drone_interval_','D').replace('background_block_','B') for a in changes[:-1]],title=title+' — held-out calibration; green correct / red incorrect')
        ax.tick_params(axis='x',rotation=45)
    fig.savefig(OUT/'03_class_decisions.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(15,max(5,len(names)*.45)),layout='constrained')
    z=np.array([[pred[cohort==c,j].mean() for c in COHORTS] for j in range(len(names))])
    im=axes[0].imshow(z,aspect='auto',vmin=0,vmax=1,cmap='viridis')
    for i in range(len(names)):
        for j,c in enumerate(COHORTS): axes[0].text(j,i,f'{pred[cohort==c,i].sum()}/{(cohort==c).sum()}',ha='center',va='center',color='white' if z[i,j]<.55 else 'black',fontsize=8)
    axes[0].set(yticks=range(len(names)),yticklabels=names,xticks=range(4),xticklabels=COHORTS,title='Fixed cohort recovery (detected / total)'); fig.colorbar(im,ax=axes[0],shrink=.8)
    a=axes[1]; ix=np.arange(len(names)); pdv=pred[y].mean(axis=0); pfa=pred[~y].mean(axis=0)
    a.barh(ix-.17,pdv,height=.32,label='Drone detection'); a.barh(ix+.17,pfa,height=.32,label='Background false positives'); a.axvline(.05,color='black',linestyle=':'); a.set(yticks=ix,yticklabels=names,xlim=(0,1),title='Actual held-out rates',xlabel='Fraction'); a.invert_yaxis(); a.legend(fontsize=8)
    fig.savefig(OUT/'04_cohort_recovery.png',dpi=150)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--no-show',action='store_true'); parser.add_argument('--self-test',action='store_true'); args=parser.parse_args()
    sanity()
    if args.self_test: return
    start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
    full,dev,old,selected=load()
    print(f'{len(BANDS)} bands; {len(CANDIDATES)} candidate statistics; {len(full)} training clips')
    print('Fixed diagnostic cohorts verified. No validation/test audio or features read.')
    X=np.full((len(full),len(CANDIDATES)),np.nan); index={n:i for i,n in enumerate(full.filename)}
    # Process the selected examples first, then verify every remaining clip.
    for n in selected.filename.unique():
        i=index[n]; row=full.iloc[i]; value=read_clip(row); regression(row,value); X[i]=vectorize(value)
    plot_selected(full,selected,X,index)
    print('Selected-case scan saved; processing remaining training recordings...',flush=True)
    for i,row in enumerate(full.itertuples(index=False)):
        if not np.isfinite(X[i]).all():
            value=read_clip(row); regression(row,value); X[i]=vectorize(value)
        if (i+1)%250==0: print('Audio processed:',i+1,'/',len(full),flush=True)
    require(np.isfinite(X).all(),'Missing candidate scores')
    print('Original F2/F3/F5 band regression: PASS for all clips')
    # Preserve the stored reference scores exactly for the three baseline candidates.
    # Floating-point summation order can change ties in an otherwise equivalent ROC.
    for m,col in [('absolute','target_db'),('relative','ratio_db'),('median','temporal_median_db')]:
        X[:,NAMES.index(f'{m} 5500-6500')]=full[col].to_numpy(float)
    np.savez_compressed(OUT/'band_scores.npz',scores=X,filename=full.filename.to_numpy(dtype=str),candidate=np.array(NAMES))
    tab,P=evaluate(full,X,old[:,4]); tab.to_csv(OUT/'all_band_metrics.csv',index=False)
    for m,k in [('absolute',1),('relative',2),('median',4)]:
        require(np.array_equal(P[:,NAMES.index(f'{m} 5500-6500')],old[:,k]),f'Original held-out decision regression mismatch: {m}')
    print('Original held-out decision regression: PASS')
    short=shortlist(tab); short.to_csv(OUT/'shortlist.csv',index=False)
    cols=['candidate','AUC','full_PD_5','held_PD','held_PFA','held_macro_PD','held_A_none_detected','held_lost_drones_vs_F5','held_new_FP_vs_F5']
    print('\nTOP 10 BY FULL TRAINING AUC\n'+tab.nlargest(10,'AUC')[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nSHORTLIST (exploratory)\n'+short[['selection']+cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nCandidates with actual pooled held-out PFA <=5%:',int((tab.held_PFA<=.05+1e-12).sum()))
    plot_sweep(tab); plots_decisions(full,tab,P,short,old)
    print('\nSaved to',OUT,'; elapsed seconds:',round(time.perf_counter()-start,2))
    print('Training screening only: selected winners are not independently validated.')
    if not args.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
