"""Consolidate the acoustic drone DSP reference pipeline and build training features.
Run from the project root: python build_training_features.py
Optional: python build_training_features.py --check-only
"""
from pathlib import Path
import argparse
import hashlib
import time
import json
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import periodogram, spectrogram, correlate, find_peaks, butter, sosfiltfilt
from scipy.ndimage import median_filter, maximum_filter1d

ROOT = Path('data/itu')
REPO = 'imm61/itu-aris-lab-acoustic-drone-dataset'
REVISION = 'c17df31a416412b245f371f127716de3db679c0f'
FS = 22050
L = 4096
HOP = 1024
F0 = np.arange(80, 351, 2)
SOS = butter(4, [80, 1500], btype='bandpass', fs=FS, output='sos')
FEATURES = ['rms_dbfs', 'target_db', 'ratio_db', 'temporal_mean_db',
            'temporal_median_db', 'temporal_max_db', 'transient_db',
            'persistence', 'variability_db', 'harmonic_score',
            'autocorr_strength', 'periodicity_persistence', 'frequency_stability']
# reference_db is an auxiliary diagnostic, not one of the 13 detector features.
NUMERIC = FEATURES + ['reference_db']
META = ['filename', 'label', 'group']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-30))


def stft_psd(x, length, hop):
    return spectrogram(x, fs=FS, window='hann', nperseg=length,
                       noverlap=length-hop, nfft=length, detrend=False,
                       scaling='density', mode='psd')


def autocorrelation(frame):
    frame = frame - np.mean(frame)
    n = len(frame)
    min_lag = int(np.ceil(FS / 350))
    max_lag = int(np.floor(FS / 80))
    corr = correlate(frame, frame, mode='full', method='fft')
    corr = corr[n-1:n+max_lag+1]
    lags = np.arange(len(corr))
    energy = np.concatenate(([0.0], np.cumsum(frame**2)))
    denominator = np.sqrt(np.maximum(energy[n-lags] * (energy[n]-energy[lags]), 0))
    rho = np.divide(corr, denominator, out=np.zeros_like(corr), where=denominator > 1e-30)
    rho = np.clip(rho, -1, 1)
    peaks, _ = find_peaks(rho)
    peaks = peaks[(peaks >= min_lag) & (peaks <= max_lag) & (rho[peaks] > 0)]
    if not len(peaks):
        return 0.0, np.nan
    lag = peaks[np.argmax(rho[peaks])]
    return rho[lag], FS / lag


def extract_features(x, fs=FS):
    """One 1-second mono normalized waveform -> 13 features + diagnostic."""
    x = np.asarray(x, dtype=np.float64)
    require(fs == FS and x.shape == (FS,), 'Expected 22050 mono samples at 22050 Hz')
    require(np.isfinite(x).all(), 'Non-finite audio')

    # F1-F3: energy and whole-recording PSD
    rms = np.sqrt(np.mean(x**2))
    rms_dbfs = 20 * np.log10(max(rms, 1e-6))
    f, p = periodogram(x, fs=FS, window='hann', detrend=False, scaling='density')
    target = (f >= 5500) & (f < 6500)
    ref = ((f >= 4500) & (f < 5500)) | ((f >= 6500) & (f < 7500))
    target_db = db(np.mean(p[target]))
    reference_db = db(np.mean(p[ref]))

    # F4-F9: temporal PSD
    f, _, S = stft_psd(x, 1024, 256)
    require(S.shape == (513, 83), 'Unexpected short STFT dimensions')
    target = (f >= 5500) & (f < 6500)
    power = np.mean(S[target, :], axis=0)
    frame_db = db(power)
    mean_db = db(np.mean(power))
    median_db = db(np.median(power))
    max_db = db(np.max(power))

    # F10: harmonic score
    f, _, S = stft_psd(x, L, HOP)
    require(S.shape == (2049, 18), 'Unexpected long STFT dimensions')
    reference = median_filter(S, size=(15, 1), mode='nearest')
    contrast = db(S) - db(reference)
    local_peak = maximum_filter1d(contrast, size=3, axis=0)
    harmonics = F0[:, None] * np.arange(1, 5)[None, :]
    bins = np.rint(harmonics / (f[1]-f[0])).astype(int)
    scores = np.mean(local_peak[bins, :], axis=1)
    harmonic_score = np.median(np.max(scores, axis=0))

    # F11-F13: normalized autocorrelation features
    filtered = sosfiltfilt(SOS, x)
    starts = np.arange(0, len(x)-L+1, HOP)
    pairs = np.array([autocorrelation(filtered[s:s+L]) for s in starts])
    strengths, frequencies = pairs.T
    reliable = (strengths >= 0.5) & np.isfinite(frequencies)
    stability = 0.0
    if np.any(reliable):
        centre = np.median(frequencies[reliable])
        stable = reliable & (np.abs(frequencies-centre) <= 0.1*centre)
        stability = np.mean(stable)

    result = dict(
        rms_dbfs=rms_dbfs, target_db=target_db, ratio_db=target_db-reference_db,
        temporal_mean_db=mean_db, temporal_median_db=median_db,
        temporal_max_db=max_db, transient_db=max_db-median_db,
        persistence=np.mean(frame_db >= -120), variability_db=np.std(frame_db),
        harmonic_score=harmonic_score, autocorr_strength=np.median(strengths),
        periodicity_persistence=np.mean(reliable), frequency_stability=stability,
        reference_db=reference_db,
    )
    require(np.isfinite(list(result.values())).all(), 'Non-finite feature')
    return {k: float(v) for k, v in result.items()}


def self_test():
    silence = extract_features(np.zeros(FS))
    assert silence['rms_dbfs'] == -120
    assert silence['target_db'] == -300
    assert silence['harmonic_score'] == 0
    assert silence['autocorr_strength'] == 0
    assert silence['frequency_stability'] == 0
    t = np.arange(FS)/FS
    tone = 0.2*np.cos(2*np.pi*1000*t)
    assert np.isclose(extract_features(tone)['rms_dbfs'], 20*np.log10(0.2/np.sqrt(2)))
    strength, f0 = autocorrelation(np.cos(2*np.pi*FS/100*np.arange(L)/FS))
    assert strength > 0.999 and 80 <= f0 <= 350
    x = 0.02*np.random.default_rng(42).standard_normal(FS) + 0.05*np.cos(2*np.pi*200*t)
    a, b = extract_features(x), extract_features(0.5*x)
    for key in ['rms_dbfs', 'target_db', 'temporal_median_db']:
        assert np.isclose(b[key]-a[key], 20*np.log10(0.5), atol=1e-8)
    for key in ['ratio_db', 'harmonic_score', 'autocorr_strength']:
        assert np.isclose(a[key], b[key], atol=1e-8)
    print('Synthetic sanity checks: PASS')


def load_checksums():
    checksums = {}
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            digest, name = line.strip().split(maxsplit=1)
            name = name.lstrip('*').removeprefix('./')
            checksums[name] = digest.lower()
    return checksums


def process_file(row, checksums):
    name = row['filename']
    path = ROOT/name
    require(name in checksums, f'Missing published checksum: {name}')
    require(path.is_file(), f'Missing WAV: {path}')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == checksums[name], f'SHA-256 mismatch: {name}')
    info = sf.info(path)
    require(info.samplerate == FS and info.frames == FS and info.channels == 1
            and info.subtype == 'PCM_16' and info.format == 'WAV', f'Invalid WAV format: {name}')
    x, fs = sf.read(path, dtype='float64')
    return {**{k: row[k] for k in META}, **extract_features(x, fs)}


def verify_reference(train, checksums):
    old = pd.read_csv('data/periodicity_features.csv')
    require(len(old) == 200 and old.filename.is_unique, 'Expected 200 unique reference clips')
    require(set(META+NUMERIC).issubset(old.columns), 'Missing reference columns')
    require(old.label.value_counts().to_dict() == {'drone':100, 'background':100}, 'Unexpected reference labels')
    joined = old[META].merge(train[META], on=META, how='inner', validate='one_to_one')
    require(len(joined) == len(old), 'Reference metadata does not match training manifest')
    computed = []
    for i, row in enumerate(old.to_dict('records'), 1):
        computed.append(process_file(row, checksums))
        if i % 50 == 0:
            print(f'Regression verification: {i}/200', flush=True)
    new = pd.DataFrame(computed)
    errors = (new[NUMERIC]-old[NUMERIC]).abs().max()
    print('\nMaximum absolute error by feature:')
    print(errors.to_string())
    if not np.allclose(new[NUMERIC], old[NUMERIC], rtol=0, atol=1e-7):
        raise RuntimeError('Regression check FAILED. Full extraction stopped. Preserve old files and inspect differences.')
    print('Regression verification: PASS (all 200 clips, 14 numeric columns)')
    return old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Verify previous 200 clips, then stop')
    args = parser.parse_args()
    start = time.perf_counter()
    self_test()
    manifest = pd.read_csv('data/manifest.csv')
    require(len(manifest) == 5491 and manifest.filename.is_unique, 'Unexpected manifest size/duplicates')
    require(not manifest[META+['partition']].isna().any().any(), 'Missing metadata')
    require(manifest.partition.value_counts().to_dict() == {'train':3844, 'val':823, 'test':824}, 'Unexpected partition counts')
    groups = {p:set(manifest.loc[manifest.partition == p, 'group']) for p in ['train','val','test']}
    require(not (groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']), 'Group leakage across partitions')
    train = manifest.loc[manifest.partition == 'train'].copy()
    require(train.label.value_counts().to_dict() == {'drone':3144,'background':700}, 'Unexpected training labels')
    print('\nPartition and group counts:')
    print(manifest.groupby('partition').agg(clips=('filename','size'), groups=('group','nunique')).to_string())
    print('\nTraining class distribution:')
    print(train.label.value_counts().to_string())
    checksums = load_checksums()
    old = verify_reference(train, checksums)
    original_names = {'drone_1992.wav','drone_3262.wav','drone_4246.wav','drone_4265.wav','drone_4268.wav',
                      'background_0156.wav','background_0159.wav','background_0422.wav','background_0547.wav','background_0751.wav'}
    original = train[train.filename.map(lambda p: Path(p).name in original_names)]
    print('\nOriginal 10 / development 200 audit:')
    print('Original clips found:', len(original))
    print('Shared filenames:', len(set(original.filename) & set(old.filename)))
    print('Shared groups:', sorted(set(original.group) & set(old.group)))
    if args.check_only:
        return

    from huggingface_hub import snapshot_download
    print('\nDownloading pinned training files only...', flush=True)
    snapshot_download(repo_id=REPO, repo_type='dataset', revision=REVISION,
                      local_dir=ROOT, allow_patterns=['SHA256SUMS']+train.filename.tolist(), max_workers=8)
    checksums = load_checksums()
    require(set(train.filename).issubset(checksums), 'Incomplete checksums for training files')
    print('\nProcessing full training partition...', flush=True)
    rows = []
    processing_start = time.perf_counter()
    for i, row in enumerate(train.to_dict('records'), 1):
        rows.append(process_file(row, checksums))
        if i % 100 == 0 or i == len(train):
            print(f'Processed and verified: {i}/{len(train)}', flush=True)
    elapsed = time.perf_counter()-processing_start
    df = pd.DataFrame(rows)[META+NUMERIC]
    require(len(df) == 3844 and df.filename.is_unique, 'Invalid output rows')
    require(np.isfinite(df[NUMERIC].to_numpy()).all(), 'Invalid feature matrix')
    # Confirm same reference values after the full run as well.
    aligned = df.set_index('filename').loc[old.filename]
    require(np.allclose(aligned[NUMERIC].to_numpy(), old[NUMERIC].to_numpy(), rtol=0, atol=1e-7), 'Full-run regression mismatch')
    destination = Path('data/training_features.csv')
    temp = destination.with_suffix('.csv.tmp')
    df.to_csv(temp, index=False)
    temp.replace(destination)
    output = Path('results'); output.mkdir(exist_ok=True)
    df.groupby(['label','group']).size().rename('clips').to_csv(output/'training_group_counts.csv')
    metadata = {'revision':REVISION, 'clips':len(df), 'features':FEATURES, 'auxiliary':['reference_db'],
                'groups':int(df.group.nunique()), 'processing_seconds':elapsed,
                'regression_atol':1e-7, 'regression_clips':len(old)}
    (output/'training_pipeline_summary.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('\nFULL TRAINING PIPELINE: PASS')
    print('Verified WAV files:', len(df))
    print('Training groups:', df.group.nunique())
    print('Detection feature matrix:', df[FEATURES].shape)
    print('Complete CSV shape:', df.shape)
    print('Class counts:', df.label.value_counts().to_dict())
    print(f'Processing time: {elapsed:.2f} s ({elapsed/len(df)*1000:.2f} ms/clip, including I/O and checksums)')
    print(f'Total script time: {time.perf_counter()-start:.2f} s')
    print('Saved:', destination)
    print('Validation/test recordings were not processed.')


if __name__ == '__main__':
    main()
