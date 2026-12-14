"""Training-only DSP experiment: quality-aware frame aggregation.

Place in the acoustic-drone-dsp repository root. No reference files are changed.
Run: python investigate_interference_mitigation.py
      python investigate_interference_mitigation.py --self-test

Each fixed score is calibrated on the other outer training groups, then applied
once to the held-out groups. This is exploratory development, not independent
validation. No per-clip V1 decision or label is used to calculate a new score.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'results/dsp_reference_v1/final_dsp_fusion/outer_decisions.csv'
TRAIN = ROOT / 'data/training_features.csv'
AUDIO = ROOT / 'data/itu'
OUT = ROOT / 'results/interference_mitigation'
FS, N, HOP = 22050, 1024, 256
EPS = 1e-20
BANDS = {'mid': (1500, 2500), 'high': (4500, 6500)}
LIMITS = (0.04, 0.05)


def db(p):
    return 10 * np.log10(np.maximum(p, EPS))


def frame_spectra(x):
    frames = sliding_window_view(np.asarray(x, dtype=float), N)[::HOP]
    f, p = periodogram(frames, fs=FS, window='hann', detrend=False,
                       scaling='density', axis=-1)
    return f, p


def scores(x, details=False):
    f, p = frame_spectra(x)
    df = f[1] - f[0]
    total = p.sum(axis=1) * df
    low = p[:, f < 500].sum(axis=1) * df
    rest = p[:, f >= 500].sum(axis=1) * df
    # Stable sorting resolves equal-quality frames reproducibly.
    order = np.argsort(low, kind='stable')
    k50 = int(np.ceil(len(order) * 0.50))
    k75 = int(np.ceil(len(order) * 0.75))
    keep = {'all': np.arange(len(order)), 'quiet50': order[:k50],
            'quiet75': order[:k75]}
    out = {}
    traces = {'time': (np.arange(len(order))*HOP + (N-1)/2)/FS,
              'low_db': db(low), 'total_db': db(total), 'keep': keep}
    for name, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f < hi)
        bp = p[:, mask].sum(axis=1) * df
        # Power density, same units for all temporal summaries in this band.
        density = p[:, mask].mean(axis=1)
        absolute = db(density)
        relative_full = db(bp / np.maximum(total, EPS))
        # Removing low frequencies from the denominator is a spectral
        # normalization, NOT a measurement of SNR or a waveform filter.
        relative_rest = db(bp / np.maximum(rest, EPS))
        traces[name] = absolute
        for method, ix in keep.items():
            out[f'{name}_absolute_{method}'] = float(np.median(absolute[ix]))
            out[f'{name}_relative_full_{method}'] = float(np.median(relative_full[ix]))
            out[f'{name}_relative_above500_{method}'] = float(np.median(relative_rest[ix]))
    return (out, traces) if details else out


def cutoff(bg, limit):
    """Strict > threshold; at most floor(limit*n) calibration positives."""
    bg = np.sort(np.asarray(bg, dtype=float))
    if not len(bg) or not np.isfinite(bg).all() or not 0 <= limit < 1:
        raise ValueError('Invalid calibration data')
    k = int(np.floor(limit * len(bg) + 1e-10))
    t = float(bg[len(bg)-k-1])
    assert np.count_nonzero(bg > t) <= k
    return t


def self_test():
    t = np.arange(FS)/FS
    signal = 0.01*np.sin(2*np.pi*2000*t) + 0.003*np.sin(2*np.pi*5500*t)
    # Add a low-frequency component during the second half of a clip.
    mix = signal + 0.2*np.sin(2*np.pi*100*t)*(t >= .5)
    a, tr = scores(mix, True)
    b = scores(0.5*mix)
    assert len(tr['keep']['quiet50']) == int(np.ceil(len(tr['time'])/2))
    assert np.median(tr['low_db'][tr['keep']['quiet50']]) < np.median(tr['low_db'])
    assert np.isclose(b['mid_absolute_all'] - a['mid_absolute_all'], -6.0206, atol=1e-4)
    for key in a:
        if 'relative' in key:
            assert np.isclose(a[key], b[key], atol=1e-5), key
    assert a['mid_relative_above500_all'] >= a['mid_relative_full_all']
    assert all(np.isfinite(list(scores(np.zeros(FS)).values())))
    assert cutoff([0, 1, 2, 3], .25) == 2
    assert cutoff([0, 1, 3, 3], .25) == 3
    assert cutoff([0, 1, 2, 3], 0) == 3
    print('Numerical checks (gain, frame selection, silence, strict threshold, ties): PASS')


def bool_column(s):
    m = s.astype(str).str.strip().str.lower().map(
        {'true': True, 'false': False, '1': True, '0': False,
         '1.0': True, '0.0': False})
    if m.isna().any():
        raise ValueError('Unexpected saved decision values')
    return m.to_numpy(dtype=bool)


def load_inputs():
    d = pd.read_csv(REFERENCE)
    train = pd.read_csv(TRAIN)
    keys = ['filename', 'label', 'group']
    assert len(d) == len(train) == 3844
    assert not d.filename.duplicated().any() and not train.filename.duplicated().any()
    assert set(d[keys].itertuples(index=False, name=None)) == set(train[keys].itertuples(index=False, name=None))
    assert d.label.value_counts().to_dict() == {'drone': 3144, 'background': 700}
    fold_col = next((c for c in ('outer_fold', 'fold', 'fold_id') if c in d.columns), None)
    if fold_col is None:
        raise ValueError(f'No outer-fold column found in frozen decisions: {list(d.columns)}')
    d['outer_fold'] = d[fold_col]
    assert d.outer_fold.notna().all()
    assert d.outer_fold.nunique() == 5 and d.group.nunique() == 30
    assert d.groupby('group').outer_fold.nunique().eq(1).all()
    assert d.groupby('outer_fold').group.nunique().sort_values().tolist() == [4, 5, 7, 7, 7]
    y = d.label.eq('drone').to_numpy()
    v1 = bool_column(d['Overall'])
    assert (int((y & v1).sum()), int((y & ~v1).sum()), int((~y & v1).sum()), int((~y & ~v1).sum())) == (2989, 155, 30, 670)
    print('Training IDs, saved folds and frozen V1 decisions: PASS')
    return d, y, v1


def read_audio(name):
    path = (AUDIO / name).resolve()
    assert path.is_relative_to(AUDIO.resolve())
    x, fs = sf.read(path, dtype='float64')
    assert fs == FS and x.shape == (FS,) and np.isfinite(x).all(), name
    return x


def summarize(name, pred, d, y, v1):
    group_rates = pd.DataFrame({'group': d.group, 'label': d.label, 'positive': pred}).groupby(['label','group']).positive.mean()
    return dict(detector=name, PD=pred[y].mean(), PFA=pred[~y].mean(),
                macro_PD=group_rates.loc['drone'].mean(),
                macro_PFA=group_rates.loc['background'].mean(),
                worst_group_PD=group_rates.loc['drone'].min(),
                TP=int((y & pred).sum()), FP=int((~y & pred).sum()),
                recovered_V1_FN=int((y & ~v1 & pred).sum()),
                lost_V1_TP=int((y & v1 & ~pred).sum()),
                new_FP_vs_V1=int((~y & ~v1 & pred).sum()),
                removed_FP_vs_V1=int((~y & v1 & ~pred).sum()))


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, bbox_inches='tight')


def main():
    self_test()
    if '--self-test' in sys.argv:
        return
    d, y, v1 = load_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(d.filename, 1):
        rows.append(scores(read_audio(name)))
        if i % 500 == 0 or i == len(d):
            print(f'Processed {i}/{len(d)}')
    s = pd.DataFrame(rows)
    assert np.isfinite(s.to_numpy()).all()
    pd.concat([d[['filename','label','group','outer_fold']], s], axis=1).to_csv(OUT/'scores.csv', index=False)
    fold = d.outer_fold.to_numpy()
    results = [summarize('V1 frozen', v1, d, y, v1)]
    preds = {'V1 frozen': v1}
    thresholds = []
    for limit in LIMITS:
        for col in s.columns:
            values = s[col].to_numpy()
            pred = np.zeros(len(d), dtype=bool)
            for k in sorted(np.unique(fold)):
                test = fold == k
                calib = ~test & ~y
                th = cutoff(values[calib], limit)
                pred[test] = values[test] > th
                thresholds.append(dict(feature=col, limit=limit, outer_fold=k,
                                       threshold=th, calibration_PFA=(values[calib]>th).mean(),
                                       held_PD=pred[test & y].mean(), held_PFA=pred[test & ~y].mean()))
            key = f'{col} @ {limit:.0%}'
            preds[key] = pred
            results.append(summarize(key, pred, d, y, v1))
    table = pd.DataFrame(results)
    table.to_csv(OUT/'heldout_metrics.csv', index=False)
    pd.DataFrame(thresholds).to_csv(OUT/'fold_thresholds.csv', index=False)
    pd.concat([d[['filename','label','group','outer_fold']],pd.DataFrame(preds)],axis=1).to_csv(OUT/'per_recording_decisions.csv',index=False)
    print('\nFIXED CANDIDATES (held-out group calibration; exploratory)')
    print(table.sort_values('PD',ascending=False).round(4).to_string(index=False))

    # Paired comparison of gating against the corresponding ungated score.
    paired=[]
    for limit in LIMITS:
        suffix=f' @ {limit:.0%}'
        for col in s.columns:
            if col.endswith('_all'): continue
            base=col.rsplit('_',1)[0]+'_all'
            a,b=preds[base+suffix],preds[col+suffix]
            paired.append(dict(candidate=col,baseline=base,limit=limit,
                               delta_PD=b[y].mean()-a[y].mean(),delta_PFA=b[~y].mean()-a[~y].mean(),
                               drone_gained=int((y & b & ~a).sum()),drone_lost=int((y & a & ~b).sum()),
                               background_FP_added=int((~y & b & ~a).sum()),background_FP_removed=int((~y & a & ~b).sum())))
    paired=pd.DataFrame(paired)
    paired.to_csv(OUT/'paired_gating_effects.csv',index=False)
    print('\nPAIRED GATING EFFECTS (vs same score, no gating)')
    print(paired.round(4).to_string(index=False))

    # Keep comparisons fixed; choosing the strongest result after viewing this
    # table is exploratory, and cannot be reported as independent performance.
    chosen=['V1 frozen']+[f'{band}_{method} @ 5%' for band in BANDS for method in
            ('absolute_all','absolute_quiet50','absolute_quiet75','relative_full_all',
             'relative_above500_all','relative_above500_quiet50')]
    groups=pd.DataFrame({k:preds[k] for k in chosen}).assign(label=d.label,group=d.group).groupby(['label','group']).mean()
    groups.to_csv(OUT/'group_rates.csv')
    fig,ax=plt.subplots(figsize=(11,6))
    sub=table[table.detector!='V1 frozen']
    for band in BANDS:
        q=sub[sub.detector.str.startswith(band)]
        ax.scatter(100*q.PFA,100*q.PD,label=band,alpha=.7)
    ax.scatter(100*table.iloc[0].PFA,100*table.iloc[0].PD,marker='*',s=180,label='Frozen V1')
    ax.axvline(5,ls='--',color='black'); ax.set(xlabel='Held-out PFA [%]',ylabel='Held-out PD [%]',title='Fixed preprocessing candidates (both calibration limits)');ax.grid(alpha=.25);ax.legend()
    save_figure(fig,'01_operating_points.png')

    fig,axes=plt.subplots(1,2,figsize=(15,7))
    show=table.set_index('detector').loc[chosen]
    axes[0].barh(chosen,show.recovered_V1_FN);axes[0].set(title='Recovered V1 misses (of 155)',xlabel='Clips');axes[0].invert_yaxis()
    axes[1].barh(chosen,show.lost_V1_TP);axes[1].set(title='Previously detected clips lost (of 2,989)',xlabel='Clips');axes[1].invert_yaxis()
    save_figure(fig,'02_reference_tradeoff.png')

    fig,axes=plt.subplots(2,1,figsize=(16,10))
    for ax,label in zip(axes,['drone','background']):
        g=groups.loc[label].T; im=ax.imshow(g,aspect='auto',vmin=0,vmax=1,cmap='viridis')
        ax.set_yticks(range(len(g)),g.index,fontsize=7);ax.set_xticks(range(len(g.columns)),[v.replace('drone_interval_','D').replace('background_block_','B') for v in g.columns],rotation=45)
        for i in range(len(g)):
            for j in range(len(g.columns)):
                v=g.iloc[i,j];ax.text(j,i,f'{100*v:.0f}',ha='center',va='center',fontsize=7,color='black' if v>.65 else 'white')
        ax.set_title('Drone group PD [%]' if label=='drone' else 'Background group PFA [%]');fig.colorbar(im,ax=ax)
    save_figure(fig,'03_group_rates.png')

    # Same preselected real clips from earlier failure investigation.
    case_names=['drone_3294.wav','drone_3563.wav','drone_2815.wav','drone_2840.wav','background_0403.wav','background_0421.wav']
    cases=d[d.filename.map(lambda v: Path(v).name in case_names)]
    assert len(cases)==len(case_names)
    fig,axes=plt.subplots(len(cases),2,figsize=(13,2.4*len(cases)),squeeze=False)
    for (idx,row),ax in zip(cases.iterrows(),axes):
        _,tr=scores(read_audio(row.filename),True); tm=tr['time'];ix=tr['keep']['quiet50']
        ax[0].plot(tm,tr['low_db'],label='Below 500 Hz');ax[0].scatter(tm[ix],tr['low_db'][ix],s=9,label='Quietest half');ax[0].set_ylabel('Power [dB]');ax[0].set_title(f'{Path(row.filename).name} | V1 '+('correct' if y[idx]==v1[idx] else 'error'));ax[0].legend(fontsize=8)
        for band in BANDS: ax[1].plot(tm,tr[band],label=band)
        ax[1].scatter(tm[ix],tr['mid'][ix],s=8,label='Kept mid frames');ax[1].set_ylabel('PSD [dB re 1/Hz]');ax[1].legend(fontsize=8)
        for a in ax: a.set_xlabel('Time [s]');a.grid(alpha=.2)
    save_figure(fig,'04_frame_selection.png')
    print(f'\nSaved to {OUT}')
    print('Training-development only. Fixed V1 untouched; no fusion changes; validation/test untouched.')
    plt.show()


if __name__ == '__main__':
    main()
