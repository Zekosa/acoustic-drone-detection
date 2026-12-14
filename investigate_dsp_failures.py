"""Phase 5.3: training-only acoustic failure and disagreement diagnostics.
Run from project root, alongside audit_dsp_features.py. No downloads.
python investigate_dsp_failures.py [--no-show]
python investigate_dsp_failures.py --listen failed_vs_broad
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import periodogram, spectrogram
from scipy.ndimage import median_filter
import audit_dsp_features as audit

OUT = Path('results/dsp_failure_analysis')
ROOT = Path('data/itu')
FS = 22050
NAMES = audit.NAMES
KEYS = [n.split()[0] if n != audit.FUSION else 'fusion' for n in NAMES]
CORE = ['F1', 'F5', 'F10']
BINS = ['A_none', 'B_few', 'C_moderate', 'D_most']
COLORS = ['#b5473b', '#d38a35', '#7b9bad', '#27866a']
FEATURES = audit.COLS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def db(x):
    return 10*np.log10(np.maximum(x, 1e-30))


def as_bool(series):
    values = series.astype(str).str.lower()
    require(values.isin(['true', 'false', '1', '0']).all(), 'Invalid saved decision values')
    return values.isin(['true', '1']).to_numpy()


def load():
    full, _ = audit.load_data()
    saved = pd.read_csv(audit.OUT/'per_recording_decisions.csv')
    folds = pd.read_csv(audit.OUT/'fold_thresholds.csv')
    require(len(saved)==len(full) and saved.filename.is_unique, 'Unexpected saved decisions')
    decision_cols = [k+'_held_positive' for k in KEYS]
    full = full.merge(saved[audit.META+decision_cols+['held_correct_detector_count']],
                      on=audit.META, validate='one_to_one')
    require(len(full)==3844, 'Decision metadata mismatch')
    y = full.label.to_numpy()=='drone'
    p = np.column_stack([as_bool(full[c]) for c in decision_cols])
    correct = p == y[:,None]
    require(np.array_equal(correct.sum(1), full.held_correct_detector_count.to_numpy()), 'Saved counts mismatch')
    # Reconstruct held-out scores and verify every decision using the exact audit rules.
    raw_scores = np.empty(p.shape, float)
    thresholds = np.empty(p.shape, float)
    for group in full.group.unique():
        mask = full.group.to_numpy()==group
        cal, held = full.loc[~mask], full.loc[mask]
        params = audit.robust_parameters(cal)
        sc = audit.get_scores(cal, params)
        sh = audit.get_scores(held, params)
        for j,name in enumerate(NAMES):
            t = audit.threshold_at(audit.roc(y[~mask], sc[name]), .05)
            saved_t = folds.loc[(folds.group==group)&(folds.detector==name)&np.isclose(folds.PFA_limit,.05),'threshold']
            require(len(saved_t)==1 and np.isclose(t,saved_t.iloc[0],rtol=0,atol=1e-10), 'Fold threshold mismatch: '+group+' '+name)
            raw_scores[mask,j] = sh[name]
            thresholds[mask,j] = t
            require(np.array_equal(sh[name]>=t, p[mask,j]), 'Held decision mismatch: '+group+' '+name)
    for j,k in enumerate(KEYS):
        full[k+'_positive'] = p[:,j]
    full['positive_count'] = p.sum(1)
    full['core_positive_count'] = full[[k+'_positive' for k in CORE]].sum(axis=1)
    full['cohort'] = np.select([full.positive_count==0, full.positive_count<=3, full.positive_count<=7],BINS[:3],default=BINS[3])
    full.loc[~y,'cohort'] = 'background'
    print('Dataset, regression, saved decisions and held-out thresholds: PASS')
    return full, raw_scores, thresholds


def save_cohorts(full):
    drones = full[full.label=='drone'].copy()
    drones.to_csv(OUT/'all_drone_cohorts.csv',index=False)
    counts = drones.groupby('cohort').size().reindex(BINS,fill_value=0)
    summary = pd.DataFrame({'clips':counts,'fraction':counts/len(drones)})
    summary.to_csv(OUT/'cohort_counts.csv')
    print('\nDRONE DETECTION COVERAGE (held-out calibration)\n'+summary.to_string())
    print('\nCORE DETECTOR COVERAGE (RMS, temporal median, harmonic)')
    print(drones.core_positive_count.value_counts().sort_index().to_string())
    group_counts = pd.crosstab(drones.group,drones.cohort).reindex(columns=BINS,fill_value=0)
    group_counts.to_csv(OUT/'cohorts_by_source_group.csv')
    print('\nCOMPLETE FAILURE COUNTS BY SOURCE GROUP')
    print(group_counts['A_none'].sort_values(ascending=False).to_string())
    for b in BINS:
        drones[drones.cohort==b].to_csv(OUT/(b+'.csv'),index=False)
    # Raw feature medians; also group-equal medians to expose large-group weighting.
    drones.groupby('cohort')[FEATURES].median().reindex(BINS).to_csv(OUT/'cohort_feature_medians.csv')
    drones.groupby(['cohort','group'])[FEATURES].median().groupby('cohort').median().reindex(BINS).to_csv(OUT/'cohort_group_equal_feature_medians.csv')
    # Separate background error counts (number of positive decisions).
    bg = full[full.label=='background']
    bg.to_csv(OUT/'background_error_counts.csv',index=False)
    fig,axes = plt.subplots(2,2,figsize=(14,9),layout='constrained')
    ax=axes[0,0]; ax.bar(range(15),drones.positive_count.value_counts().reindex(range(15),fill_value=0))
    ax.set(title='Drone clips by number of successful detectors',xlabel='Detectors positive (out of 14)',ylabel='Clips',xticks=range(15))
    ax=axes[0,1]; ax.bar(BINS,counts,color=COLORS)
    for i,c in enumerate(counts): ax.text(i,c,str(c),ha='center',va='bottom')
    ax.set(title='Difficulty cohorts',ylabel='Clips'); ax.tick_params(axis='x',rotation=15)
    ax=axes[1,0]; fractions=group_counts.div(group_counts.sum(axis=1),axis=0)
    fractions.plot.bar(stacked=True,ax=ax,color=COLORS,width=.85)
    ax.set(title='Coverage within each drone source group',ylabel='Fraction of clips',xlabel='Source group',ylim=(0,1))
    ax.set_xticklabels([g.replace('drone_interval_','D') for g in fractions.index],rotation=45)
    ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
    ax=axes[1,1]; ax.bar(range(15),bg.positive_count.value_counts().reindex(range(15),fill_value=0))
    ax.set(title='Background clips by number of false positives',xlabel='Detectors positive (out of 14)',ylabel='Clips',xticks=range(15))
    fig.savefig(OUT/'coverage_overview.png',dpi=150)
    return drones


def representative(part, primary='rms_dbfs'):
    """Deterministic median-like example; not a statistical sample."""
    if part.empty: return None
    centre = part[primary].median()
    return part.assign(_distance=(part[primary]-centre).abs()).sort_values(['_distance','filename']).index[0]


def select_cases(full,drones):
    cases=[]
    def add(idx,sheet,role):
        if idx is not None: cases.append(dict(index=int(idx),sheet=sheet,role=role))
    for b in BINS:
        part=drones[drones.cohort==b]
        # Up to two distinct source groups, chosen by cohort population.
        groups=part.groupby('group').size().sort_values(ascending=False,kind='stable').index[:2]
        sheet='failed_vs_broad' if b in ('A_none','D_most') else 'few_vs_moderate'
        for g in groups:
            add(representative(part[part.group==g]),sheet,b)
        if part.empty: print('Empty cohort:',b,'(not forced)')
    # Disagreement comparison: same source group where both exclusive cases exist.
    h=drones.F10_positive; t=drones.F5_positive
    hp=drones[h&~t]; tp=drones[t&~h]
    counts=pd.concat([hp.groupby('group').size().rename('H_only'),tp.groupby('group').size().rename('T_only')],axis=1).fillna(0)
    counts['pair_support']=counts[['H_only','T_only']].min(axis=1)
    counts.sort_values('pair_support',ascending=False).to_csv(OUT/'harmonic_temporal_disagreement_by_group.csv')
    shared=counts[counts.pair_support>0].sort_values('pair_support',ascending=False,kind='stable').index[:2]
    if len(shared):
        for g in shared:
            add(representative(hp[hp.group==g]),'harmonic_vs_temporal','H only')
            add(representative(tp[tp.group==g]),'harmonic_vs_temporal','T only')
    else:
        print('No same-group H-only/T-only pair; using cross-group examples, not matched.')
        add(representative(hp),'harmonic_vs_temporal','H only (unmatched)')
        add(representative(tp),'harmonic_vs_temporal','T only (unmatched)')
    # Targeted group cases based on observed group-dependent outcomes.
    special=[('07','All missed',lambda p:p.positive_count==0),
             ('14','RMS only vs H/T',lambda p:p.F1_positive & ~p.F5_positive & ~p.F10_positive),
             ('15','H only',lambda p:p.F10_positive & ~p.F5_positive),
             ('22','T only',lambda p:p.F5_positive & ~p.F10_positive),
             ('33','T only',lambda p:p.F5_positive & ~p.F10_positive)]
    for suffix,role,condition in special:
        part=drones[drones.group=='drone_interval_'+suffix]
        chosen=part[condition(part)]
        if chosen.empty:
            if not part.empty: add(representative(part),'drone_groups','D'+suffix+' fallback (not desired outcome)')
        else: add(representative(chosen),'drone_groups','D'+suffix+' '+role)
    # In each hard background group compare any false positive among H/T/fusion
    # with a clip rejected by all three. No presumption about the sound source.
    bg=full[full.label=='background']
    for suffix in ('00','01','02'):
        part=bg[bg.group=='background_block_'+suffix]
        false=part[['F5_positive','F10_positive','fusion_positive']].any(axis=1)
        add(representative(part[false]),'background_pairs','B'+suffix+' FP (H/T/fusion)')
        add(representative(part[~false]),'background_pairs','B'+suffix+' rejected (H/T/fusion)')
    return pd.DataFrame(cases,columns=['index','sheet','role'])


def audio(x):
    f,p=periodogram(x,fs=FS,window='hann',detrend=False,scaling='density')
    def stft(L):
        return spectrogram(x,fs=FS,window='hann',nperseg=L,noverlap=3*L//4,nfft=L,detrend=False,scaling='density',mode='psd')
    fs,ts,S=stft(1024); fl,tl,U=stft(4096)
    contrast=db(U)-db(median_filter(U,size=(15,1),mode='nearest'))
    target=(fs>=5500)&(fs<6500)
    return f,db(p),fs,ts,db(S),fl,tl,contrast,db(np.mean(S[target,:],axis=0))


def plot_sheet(full,selected,sheet):
    n=len(selected)
    if not n: return
    fig,axes=plt.subplots(n,5,figsize=(21,max(3.2,2.7*n)),squeeze=False,layout='constrained')
    for i,case in enumerate(selected.itertuples(index=False)):
        row=full.loc[case.index]
        path=ROOT/row.filename
        x,fs=sf.read(path,dtype='float64')
        require(fs==FS and x.shape==(FS,) and np.isfinite(x).all(),'Invalid WAV: '+str(path))
        f,P,fs,ts,S,fl,tl,C,trace=audio(x)
        ax=axes[i,0]; ax.plot(np.arange(len(x))/FS,x,lw=.6)
        ax.set(title=f'{case.role}\n{Path(row.filename).name} | {row.group}\n{row.positive_count}/14 positive; RMS {row.rms_dbfs:.1f} dBFS',xlabel='Time [s]',ylabel='Amplitude',xlim=(0,1)); ax.grid(alpha=.2)
        ax=axes[i,1]; ax.plot(f,P,lw=.55); ax.axvspan(5500,6500,color='orange',alpha=.18); ax.axvspan(80,1500,color='green',alpha=.08)
        ax.set(title='Whole-clip PSD',xlabel='Frequency [Hz]',ylabel='dB re 1/Hz',xlim=(0,FS/2),ylim=(-155,-25)); ax.grid(alpha=.2)
        ax=axes[i,2]; im1=ax.pcolormesh(ts,fs,S,shading='auto',vmin=-140,vmax=-50,cmap='viridis'); ax.set(title='Full-band STFT (1024)',xlabel='Time [s]',ylabel='Frequency [Hz]',xlim=(0,1),ylim=(0,FS/2))
        ax=axes[i,3]; im2=ax.pcolormesh(tl,fl,C,shading='auto',vmin=0,vmax=20,cmap='viridis'); ax.set(title='Local contrast (4096)',xlabel='Time [s]',ylabel='Frequency [Hz]',xlim=(0,1),ylim=(0,1500))
        ax=axes[i,4]; ax.plot(ts,trace,lw=1.1); ax.axhline(-120,color='red',ls='--',label='F8 frame cutoff'); ax.axhline(row.temporal_median_db,color='green',ls=':',label='Median')
        ax.set(title=f'5.5–6.5 kHz frame PSD\nH={row.harmonic_score:.2f} dB; T={row.temporal_median_db:.1f} dB',xlabel='Time [s]',ylabel='dB re 1/Hz',xlim=(0,1),ylim=(-145,-40)); ax.grid(alpha=.2)
        if i==0: ax.legend(fontsize=7)
    fig.colorbar(im1,ax=axes[:,2].tolist(),label='PSD [dB re 1/Hz]',shrink=.8)
    fig.colorbar(im2,ax=axes[:,3].tolist(),label='Contrast [dB]',shrink=.8)
    fig.suptitle(sheet.replace('_',' ').title()+' | selected training examples; waveform axes autoscaled')
    fig.savefig(OUT/(sheet+'.png'),dpi=140)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-show',action='store_true')
    parser.add_argument('--listen',metavar='SHEET',help='Play saved cases from a named figure (Windows)')
    args=parser.parse_args()
    if args.listen:
        import winsound
        selected=pd.read_csv(OUT/'selected_cases.csv')
        selected=selected[selected.sheet==args.listen]
        require(len(selected)>0,'No saved cases for this sheet')
        for row in selected.itertuples(index=False):
            input(f'Enter to hear {row.role}: {row.filename}')
            winsound.PlaySound(str((ROOT/row.filename).resolve()),winsound.SND_FILENAME)
        return
    full,scores,thresholds=load()
    OUT.mkdir(parents=True,exist_ok=True)
    drones=save_cohorts(full)
    selected=select_cases(full,drones)
    cases=selected.merge(full,left_on='index',right_index=True,validate='many_to_one')
    cases.to_csv(OUT/'selected_cases.csv',index=False)
    margins=[]
    for case in selected.itertuples(index=False):
        row=full.loc[case.index]
        for j,name in enumerate(NAMES):
            margins.append(dict(sheet=case.sheet,role=case.role,filename=row.filename,group=row.group,detector=name,
                oriented_score=scores[case.index,j],threshold=thresholds[case.index,j],
                signed_margin=scores[case.index,j]-thresholds[case.index,j],positive=bool(row[KEYS[j]+'_positive'])))
    pd.DataFrame(margins).to_csv(OUT/'selected_detector_margins.csv',index=False)
    print('\nSELECTED AUDIO CASES')
    print(cases[['sheet','role','filename','group','positive_count','F1_positive','F5_positive','F10_positive','rms_dbfs','temporal_median_db','harmonic_score']].round(3).to_string(index=False))
    for sheet in selected.sheet.unique():
        plot_sheet(full,selected[selected.sheet==sheet],sheet)
    print('\nSelected case entries:',len(selected),'Unique audio clips:',cases.filename.nunique())
    print('Saved to',OUT)
    print('No validation or test audio or feature files accessed. No classifier parameters changed.')
    if args.no_show: plt.close('all')
    else: plt.show()


if __name__=='__main__':
    main()
