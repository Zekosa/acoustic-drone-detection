"""Training-only diagnostic of the final nested DSP fusion experiment.
Run from the acoustic-drone-dsp repository root. No fitting or threshold changes.
"""
from pathlib import Path
import re
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, spectrogram
from scipy.io import wavfile

ROOT = Path.cwd()
SRC = ROOT / 'results' / 'final_dsp_fusion'
OUT = ROOT / 'results' / 'final_dsp_failure_analysis'
TRAIN = ROOT / 'data' / 'training_features.csv'
EXPECTED = {'ACF': (2768, 32), 'Harmonic': (2550, 28),
            'Temporal': (2045, 27), 'Overall': (2989, 30)}


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


def binary(s):
    """Accept only genuine binary decision columns, never continuous scores."""
    v = s.astype(str).str.strip().str.lower()
    v = v.map({'true': 1, 'false': 0, '1': 1, '0': 0,
               '1.0': 1, '0.0': 0, 'drone': 1, 'background': 0,
               'positive': 1, 'negative': 0})
    return None if v.isna().any() else v.astype(bool).to_numpy()


def key(s):
    return s.astype(str).str.replace('\\', '/', regex=False).str.rsplit('/', n=1).str[-1]


def find_col(df, names):
    for name in names:
        match = [c for c in df.columns if norm(c) == norm(name)]
        if len(match) == 1:
            return match[0]
    return None


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def main():
    meta = pd.read_csv(TRAIN)
    require({'filename', 'label', 'group'} <= set(meta), 'Training metadata schema differs.')
    require(len(meta) == 3844 and meta.group.nunique() == 30, 'Training size/group count mismatch.')
    require(meta.label.value_counts().to_dict() == {'drone': 3144, 'background': 700}, 'Training class count mismatch.')
    meta['_key'] = key(meta.filename)
    require(meta._key.is_unique, 'Duplicate training basenames.')
    meta = meta.set_index('_key', drop=False)
    truth = meta.label.eq('drone').to_numpy()

    def extract(path):
        raw = pd.read_csv(path)
        idcol = find_col(raw, ['filename', 'file', 'clip', 'recording', 'path'])
        if idcol is None:
            return None
        raw['_key'] = key(raw[idcol])
        # Accept a wide table, or a long table with detector names and decisions.
        if raw._key.is_unique:
            if set(raw._key) != set(meta.index):
                return None
            wide = raw.set_index('_key').reindex(meta.index)
        else:
            detector = find_col(raw, ['detector', 'model', 'rule_name', 'method'])
            if detector is None or set(raw._key) != set(meta.index):
                return None
            if raw.duplicated(['_key', detector]).any():
                return None
            parts = []
            for col in raw.columns:
                if col in [idcol, detector, '_key'] or binary(raw[col]) is None:
                    continue
                p = raw.pivot(index='_key', columns=detector, values=col)
                p.columns = [f'{d} {col}' for d in p.columns]
                parts.append(p)
            if not parts:
                return None
            wide = pd.concat(parts, axis=1).reindex(meta.index)
        matches = {}
        for name, (tp, fp) in EXPECTED.items():
            possible = []
            for c in wide.columns:
                # Name and expected confusion counts must BOTH match.
                if norm(name) not in norm(c):
                    continue
                if name == 'ACF' and any(x in norm(c) for x in ['naive', 'harmonic', 'aht']):
                    continue
                if name == 'Harmonic' and any(x in norm(c) for x in ['naive', 'acf', 'aht']):
                    continue
                b = binary(wide[c])
                if b is not None and (int((b & truth).sum()), int((b & ~truth).sum())) == (tp, fp):
                    possible.append((c, b))
            if not possible:
                return None
            if not all(np.array_equal(possible[0][1], p[1]) for p in possible):
                raise ValueError(f'Ambiguous decision columns for {name} in {path}: {[p[0] for p in possible]}')
            matches[name] = possible[0]
        return matches

    files = sorted(SRC.glob('*.csv'), key=lambda p: ('decision' not in p.name.lower(), p.name))
    require(bool(files), f'No CSV files in {SRC}. Run the final fusion script first.')
    found = None
    for p in files:
        matches = extract(p)
        if matches is not None:
            found = (p, matches)
            break
    if found is None:
        print('Could not identify all four decision columns safely. Available CSV schemas:')
        for p in files:
            print(p.name, list(pd.read_csv(p, nrows=0).columns))
        raise SystemExit('Send these schemas before proceeding; no results written.')
    path, matches = found
    df = meta.copy().reset_index(drop=True)
    for name, (col, b) in matches.items():
        df[name] = b
        print(f'{name}: {col}')
    print('Decision source:', path.relative_to(ROOT))
    df['error'] = df.Overall != df.label.eq('drone')
    df['pattern'] = [''.join(str(int(v)) for v in x) for x in df[['ACF','Harmonic','Temporal']].to_numpy()]
    df['positive_count'] = df[['ACF','Harmonic','Temporal']].sum(axis=1)
    fn = df[df.error & df.label.eq('drone')].copy()
    fp = df[df.error & df.label.eq('background')].copy()
    require((len(fn),len(fp)) == (155,30), 'Final confusion matrix regression failed.')
    OUT.mkdir(parents=True, exist_ok=True)
    fn.to_csv(OUT/'false_negatives.csv', index=False)
    fp.to_csv(OUT/'false_positives.csv', index=False)
    print('\nFINAL CONFUSION REGRESSION: PASS (155 FN, 30 FP)')
    print('\nCOMPONENT DECISION PATTERNS (A,H,T; 1 = positive)')
    pattern = df.groupby(['label','pattern']).agg(clips=('error','size'), errors=('error','sum')).reset_index()
    pattern['error_rate'] = pattern.errors / pattern.clips
    print(pattern.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
    pattern.to_csv(OUT/'component_patterns.csv', index=False)
    print('\nFAILURE TYPE COUNTS')
    print('FN with no individual positive:', int((fn.positive_count==0).sum()))
    print('FN with at least one individual positive:', int((fn.positive_count>0).sum()))
    print('FP with no individual positive:', int((fp.positive_count==0).sum()))
    print('FP with at least one individual positive:', int((fp.positive_count>0).sum()))
    groups = df.groupby(['label','group']).agg(clips=('error','size'), errors=('error','sum')).reset_index()
    groups['error_rate'] = groups.errors / groups.clips
    groups = groups.sort_values(['label','errors'], ascending=[True,False])
    groups.to_csv(OUT/'group_errors.csv', index=False)
    print('\nGROUP ERRORS (FN for drone, FP for background)')
    print(groups.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
    print('\nORIGINAL FEATURE MEDIANS BY CLASS AND FUSION ERROR')
    cols = [c for c in ['rms_dbfs','target_db','ratio_db','temporal_median_db','harmonic_score','autocorr_strength'] if c in df]
    if cols:
        stat = df.groupby(['label','error'])[cols].median()
        print(stat.to_string(float_format=lambda x:f'{x:.3f}'))
        stat.to_csv(OUT/'original_feature_medians.csv')
    # Diagnostic controls: same group, same class, nearest RMS. Not matched SNR.
    require('rms_dbfs' in df and np.isfinite(df.rms_dbfs).all(), 'RMS metadata missing/nonfinite.')
    pairs=[]
    for label in ['drone','background']:
        subset = groups[(groups.label==label)&(groups.errors>0)]
        for _, g in subset.head(3).iterrows():
            same = df[(df.label==label)&(df.group==g.group)]
            errors = same[same.error]
            controls = same[~same.error]
            e = errors.loc[(errors.rms_dbfs-errors.rms_dbfs.median()).abs().idxmin()]
            pairs.append({'pair':f'{label}_{g.group}', 'role':'FN' if label=='drone' else 'FP', **e.to_dict()})
            if not controls.empty:
                c = controls.loc[(controls.rms_dbfs-e.rms_dbfs).abs().idxmin()]
                pairs.append({'pair':f'{label}_{g.group}', 'role':'TP' if label=='drone' else 'TN', **c.to_dict()})
            else:
                print(f'No correct same-group control for {g.group}.')
    cases=pd.DataFrame(pairs)
    cases.to_csv(OUT/'selected_pairs.csv',index=False)
    print('\nSELECTED AUDIO (same source group, approximately RMS matched)')
    print(cases[['pair','role','filename','rms_dbfs','pattern']].to_string(index=False))

    fig,axes=plt.subplots(2,2,figsize=(15,8),layout='constrained')
    for i,label in enumerate(['drone','background']):
        g=groups[groups.label==label].sort_values('error_rate',ascending=False)
        names=g.group.str.replace('drone_interval_','D',regex=False).str.replace('background_block_','B',regex=False)
        axes[i,0].bar(names,g.errors)
        axes[i,0].set(title=f'{label}: error counts',ylabel='Clips')
        axes[i,1].bar(names,100*g.error_rate)
        axes[i,1].set(title=f'{label}: error fraction by group',ylabel='Error rate [%]',ylim=(0,100))
        for ax in axes[i]: ax.tick_params(axis='x',rotation=45)
    fig.savefig(OUT/'group_errors.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,label in zip(axes,['drone','background']):
        p=pattern[pattern.label==label].set_index('pattern').reindex([''.join(x) for x in itertools.product('01',repeat=3)]).fillna(0)
        ax.bar(p.index,p.clips-p.errors,label='Correct')
        ax.bar(p.index,p.errors,bottom=p.clips-p.errors,label='Fusion error')
        ax.set(title=label,xlabel='Individual decisions (ACF, Harmonic, Temporal)',ylabel='Clips')
        ax.legend()
    fig.savefig(OUT/'component_patterns.png',dpi=150)

    def load_audio(filename):
        rel=Path(str(filename).replace('\\','/'))
        # Only selected, training-verified filenames are opened.
        paths=[ROOT/'data'/'itu'/rel, ROOT/'data'/rel, ROOT/rel,
               ROOT/'data'/'itu'/'audio'/rel.parent.name/rel.name]
        for p in paths:
            if p.is_file():
                fs,x=wavfile.read(p)
                require(fs==22050 and x.ndim==1 and len(x)==fs and x.dtype==np.int16,f'Unexpected audio format: {p}')
                return fs,x.astype(float)/32768
        raise FileNotFoundError(f'{filename}: tried {paths}. Set your training audio root in load_audio().')

    for pair,rows in cases.groupby('pair',sort=False):
        loaded=[]
        for _,r in rows.iterrows():
            try:
                fs,x=load_audio(r.filename)
            except FileNotFoundError as e:
                print(e); continue
            f,p=welch(x,fs=fs,window='hann',nperseg=2048,noverlap=1024,detrend=False)
            sf,st,sp=spectrogram(x,fs=fs,window='hann',nperseg=1024,noverlap=768,detrend=False,scaling='density',mode='psd')
            loaded.append((r,fs,x,f,10*np.log10(np.maximum(p,1e-20)),sf,st,10*np.log10(np.maximum(sp,1e-20))))
        if not loaded: continue
        fig,axes=plt.subplots(len(loaded),3,figsize=(14,3.7*len(loaded)),squeeze=False,layout='constrained')
        amp=max(np.max(np.abs(v[2])) for v in loaded)*1.05+1e-9
        for i,(r,fs,x,f,p,sf,st,sp) in enumerate(loaded):
            axes[i,0].plot(np.arange(len(x))/fs,x,lw=.6)
            axes[i,0].set(title=f'{r.role}: {Path(r.filename).name}\nRMS {r.rms_dbfs:.1f} dBFS | AHT={r.pattern}',xlabel='Time [s]',ylabel='Amplitude',ylim=(-amp,amp))
            axes[i,1].plot(f,p,lw=.8)
            axes[i,1].set(title='Welch PSD',xlabel='Frequency [Hz]',ylabel='dB re 1/Hz',xlim=(0,11025),ylim=(-150,-40))
            im=axes[i,2].pcolormesh(st,sf,sp,shading='auto',vmin=-140,vmax=-50)
            axes[i,2].set(title='Spectrogram',xlabel='Time [s]',ylabel='Frequency [Hz]',ylim=(0,8000))
        fig.colorbar(im,ax=axes[:,2],label='PSD [dB re 1/Hz]')
        fig.suptitle(pair+' | common axes within pair')
        fig.savefig(OUT/f'{pair}.png',dpi=150)
    print('\nSaved to',OUT.relative_to(ROOT))
    print('Training-only descriptive analysis. No detector refit or threshold changes.')
    plt.show()

if __name__=='__main__':
    main()
