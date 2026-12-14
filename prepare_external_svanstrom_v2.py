"""Audit and prepare Svanstrom external audio; no model access or tuning.
Run from repository root. Optional --source PATH for an existing audio download.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

REPO = 'DroneDetectionThesis/Drone-detection-dataset'
REV = 'v1.0.0'
API = 'https://api.github.com/repos/' + REPO
RAW = 'https://raw.githubusercontent.com/' + REPO
FS = 22050
DURATION_TOLERANCE_S = 0.010  # at most 10 ms; never silently accept larger deviations
PAT = re.compile(r'(DRONE|BACKGROUND|HELICOPTER)_(\d+)\.wav', re.I)
CLASSES = ('drone', 'background', 'helicopter')
ROOT = Path('data/external/svanstrom')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def fetch(url):
    req = Request(url, headers={'User-Agent': 'acoustic-dataset-audit/1.0'})
    with urlopen(req, timeout=90) as r:
        return r.read()


def identity(name):
    m = PAT.fullmatch(Path(name).name)
    require(m is not None, f'Unexpected file: {name}')
    return m[1].lower(), int(m[2])


def check_inventory(items):
    ids = [identity(n) for n in items]
    require(len(ids) == len(set(ids)) == 90, f'Expected 90 unique recording IDs, got {len(ids)} / {len(set(ids))}')
    require(Counter(c for c, _ in ids) == Counter({c: 30 for c in CLASSES}), 'Unexpected class counts')


def obtain(source):
    """Return original paths and provenance. Never download video files."""
    if source:
        paths = sorted(p for p in source.rglob('*') if p.is_file() and PAT.fullmatch(p.name))
        check_inventory(paths)
        return paths, {'mode': 'local', 'source': str(source.resolve()), 'revision_verified': False}
    # Resolve release tag to immutable commit, then enumerate its tree.
    commit = json.loads(fetch(f'{API}/commits/{REV}'))['sha']
    tree = json.loads(fetch(f'{API}/git/trees/{commit}?recursive=1'))
    require(not tree.get('truncated'), 'Repository listing truncated; use --source with local audio')
    entries = [e for e in tree['tree'] if e['type'] == 'blob' and PAT.fullmatch(Path(e['path']).name)]
    check_inventory([e['path'] for e in entries])
    dest = ROOT / 'originals' / commit
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, e in enumerate(sorted(entries, key=lambda x: x['path']), 1):
        p = dest / Path(e['path']).name
        if p.exists() and git_blob(p.read_bytes()) == e['sha']:
            data = p.read_bytes()
        else:
            data = fetch(f'{RAW}/{commit}/{quote(e["path"], safe="/")}')
            require(git_blob(data) == e['sha'], f'Git blob mismatch: {p.name}')
            p.write_bytes(data)
        require(data[:4] in (b'RIFF', b'RF64', b'RIFX'), f'Not WAV data: {p.name}; possible LFS pointer')
        paths.append(p)
        if i % 10 == 0 or i == len(entries):
            print(f'Audio download/verification {i}/{len(entries)}', flush=True)
    return paths, {'mode': 'github', 'repo': REPO, 'requested_revision': REV, 'commit': commit, 'revision_verified': True}


def prepare_array(rate, x):
    require(rate == 44100, f'Expected 44100 Hz; got {rate}')
    require(x.ndim in (1, 2), f'Unexpected shape {x.shape}')
    expected = 10 * rate
    delta = len(x) - expected
    require(abs(delta) <= round(DURATION_TOLERANCE_S * rate),
            f'Expected 10 s within {DURATION_TOLERANCE_S*1000:g} ms; got {len(x)/rate:.6f} s ({delta:+d} samples)')
    dtype = x.dtype
    if dtype.kind == 'i':
        y = x.astype(np.float64) / (2 ** (dtype.itemsize * 8 - 1))
    elif dtype == np.uint8:
        y = (x.astype(np.float64) - 128) / 128
    elif dtype.kind == 'f':
        y = x.astype(np.float64)
    else:
        raise ValueError(f'Unsupported audio dtype {dtype}')
    require(np.isfinite(y).all(), 'Non-finite source audio')
    require(np.max(np.abs(y)) <= 1.0, 'Source floating PCM outside [-1,1]')
    channels = 1 if y.ndim == 1 else y.shape[1]
    mono = y if channels == 1 and y.ndim == 1 else y.mean(axis=1)
    # Validate the original signal before modifying only its duration.
    source_rms = float(np.sqrt(np.mean(mono ** 2)))
    if delta > 0:
        mono = mono[:expected]
    elif delta < 0:
        mono = np.pad(mono, (0, -delta), mode='constant')
    z = resample_poly(mono, 1, 2)
    require(z.shape == (10 * FS,), 'Resampling length mismatch')
    quant = np.rint(z * 32768)
    clipped = int(np.count_nonzero((quant < -32768) | (quant > 32767)))
    pcm = np.clip(quant, -32768, 32767).astype(np.int16)
    return pcm, channels, clipped, source_rms


def db(x):
    return 20 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64)**2))), 1e-12))


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields if fields is not None else list(rows[0])); w.writeheader(); w.writerows(rows)


def duplicate_identity(index, digest, cls, group, kind):
    """Return canonical group for a duplicate; reject contradictory labels."""
    prior = index.get(digest)
    if prior is None:
        return None
    prior_cls, prior_group = prior
    require(prior_cls == cls,
            f'Conflicting labels for identical {kind}: {prior_group} and {group}. '
            'Resolve dataset annotation before evaluation.')
    return prior_group


def run(source):
    out = ROOT / 'prepared_v1'
    require(not out.exists(), f'{out} already exists. Preserve it; do not overwrite a frozen preparation.')
    paths, provenance = obtain(source)
    ROOT.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='prepare_', dir=ROOT))
    recordings, rows = [], []
    source_index, pcm_index = {}, {}
    duplicates, window_duplicates = [], []
    window_index = {}
    try:
        for p in sorted(paths, key=identity):
            cls, num = identity(p)
            group = f'svanstrom_{cls}_{num:03d}'
            source_hash = sha(p.read_bytes())
            rate, x = wavfile.read(p)
            try:
                pcm, channels, clipped, rms = prepare_array(rate, x)
            except ValueError as exc:
                raise ValueError(f'{p.name}: {exc}') from exc
            delta = len(x) - 10 * rate
            if delta:
                print(f'Duration adjustment {p.name}: {delta:+d} source samples; '
                      f'trim={max(delta, 0)}, zero_pad={max(-delta, 0)}', flush=True)
            pcm_hash = sha(pcm.astype('<i2', copy=False).tobytes())
            same_source = duplicate_identity(source_index, source_hash, cls, group, 'source bytes')
            same_pcm = duplicate_identity(pcm_index, pcm_hash, cls, group, 'prepared 10s PCM')
            require(not (same_source and same_pcm and same_source != same_pcm),
                    'Inconsistent canonical duplicate identity')
            canonical = same_source or same_pcm or group
            reason = 'source_bytes' if same_source else ('prepared_pcm' if same_pcm else '')
            source_index[source_hash] = (cls, canonical)
            pcm_index[pcm_hash] = (cls, canonical)
            recordings.append(dict(group=group, included=int(not reason), canonical_group=canonical,
                                   duplicate_reason=reason, prepared_pcm_sha256=pcm_hash, source_file=p.name, source_path=str(p), source_sha256=source_hash, label=cls, rate=rate, channels=channels, dtype=str(x.dtype), samples=len(x), duration_s=len(x)/rate, trimmed_source_samples=max(delta, 0), padded_source_samples=max(-delta, 0), source_mono_rms=rms, quantization_clipped_samples=clipped))
            if reason:
                duplicates.append(dict(group=group, source_file=p.name, label=cls,
                                       canonical_group=canonical, reason=reason,
                                       source_sha256=source_hash, prepared_pcm_sha256=pcm_hash))
                print(f'Duplicate excluded: {p.name} -> {canonical} ({reason})', flush=True)
                continue
            for k in range(10):
                chunk = pcm[k*FS:(k+1)*FS]
                rel = Path('audio') / cls / f'{group}_{k:02d}.wav'
                target = stage / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                wavfile.write(target, FS, chunk)
                rr, xx = wavfile.read(target)
                require(rr == FS and xx.dtype == np.int16 and np.array_equal(xx, chunk), 'WAV round-trip mismatch')
                window_hash = sha(target.read_bytes())
                if window_hash in window_index:
                    first = window_index[window_hash]
                    window_duplicates.append(dict(filename=rel.as_posix(), label=cls, group=group,
                                                  first_filename=first['filename'], first_label=first['label'],
                                                  first_group=first['group'], sha256=window_hash,
                                                  label_conflict=int(first['label'] != cls)))
                else:
                    window_index[window_hash] = dict(filename=rel.as_posix(), label=cls, group=group)
                rows.append(dict(filename=rel.as_posix(), label=cls, binary_label=int(cls == 'drone'), group=group, partition='external_test', source_file=p.name, source_sha256=source_hash, start_s=k, end_s=k+1, sha256=window_hash, rms_dbfs=round(float(db(chunk.astype(np.float64)/32768)),6), peak=float(np.max(np.abs(chunk.astype(np.float64)))/32768)))
        kept = [r for r in recordings if r['included']]
        kept_counts = Counter(r['label'] for r in kept)
        require(len(recordings) == 90 and len(kept) + len(duplicates) == 90, 'Source inventory mismatch')
        require(all(kept_counts[c] > 0 for c in CLASSES), 'A class has no unique recordings')
        require(Counter(r['label'] for r in rows) == Counter({c:10*kept_counts[c] for c in CLASSES}), 'Unexpected segment counts')
        require(len({r['group'] for r in rows}) == len(kept), 'Group count mismatch')
        require(len({r['prepared_pcm_sha256'] for r in kept}) == len(kept), 'Duplicate prepared recordings retained')
        require(not any(r['label_conflict'] for r in window_duplicates),
                'Identical prepared 1s windows with conflicting labels; inspect source annotations before evaluation.')
        write_csv(stage/'recordings.csv', recordings)
        write_csv(stage/'manifest.csv', rows)
        write_csv(stage/'duplicates.csv', duplicates, fields=['group','source_file','label','canonical_group','reason','source_sha256','prepared_pcm_sha256'])
        write_csv(stage/'duplicate_windows.csv', window_duplicates, fields=['filename','label','group','first_filename','first_label','first_group','sha256','label_conflict'])
        metadata = {'source': provenance, 'doi': '10.5281/zenodo.5500576', 'duration_tolerance_s': DURATION_TOLERANCE_S, 'preprocessing': 'PCM full-scale conversion; channel mean; trim excess or zero-pad missing tail samples within duration tolerance; scipy resample_poly(1,2) on full recording; round/saturate to int16; non-overlapping 1s windows', 'source_count': len(recordings), 'included_source_count': len(kept), 'duplicate_source_count': len(duplicates), 'included_class_counts': dict(kept_counts), 'window_count': len(rows), 'duplicate_window_count': len(window_duplicates), 'duplicates_sha256': sha((stage/'duplicates.csv').read_bytes()), 'duplicate_windows_sha256': sha((stage/'duplicate_windows.csv').read_bytes()), 'duplicate_policy': 'Keep first same-class recording in sorted class/ID order; exclude identical source bytes or identical prepared full-recording PCM; reject conflicting labels; report repeated one-second windows without dropping them to preserve recording timelines.', 'manifest_sha256': sha((stage/'manifest.csv').read_bytes()), 'recordings_sha256': sha((stage/'recordings.csv').read_bytes()), 'script_sha256': sha(Path(__file__).read_bytes()), 'numpy': np.__version__, 'scipy': __import__('scipy').__version__, 'ground_truth': 'Source filename class inherited by windows; not independently annotated per second.', 'group_caveat': 'One group per source file; underlying sessions may be shared.'}
        (stage/'provenance.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print('\nEXTERNAL AUDIO AUDIT: PASS')
    print(json.dumps(provenance, indent=2))
    for cls in CLASSES:
        subset = [r for r in rows if r['label'] == cls]
        v = [r['rms_dbfs'] for r in subset]
        print(f'{cls:12s} recordings={kept_counts[cls]} windows={len(subset)} RMS dBFS p10/50/90={np.percentile(v,[10,50,90]).round(2)}')
    print('Source recordings:', len(recordings), '| unique retained:', len(kept), '| duplicates excluded:', len(duplicates))
    print('Original rate/channels/dtype:', Counter((r['rate'],r['channels'],r['dtype']) for r in recordings))
    print('Duration adjusted recordings:', sum(bool(r['trimmed_source_samples'] or r['padded_source_samples']) for r in recordings))
    print('Total trimmed / padded source samples:', sum(r['trimmed_source_samples'] for r in recordings), '/', sum(r['padded_source_samples'] for r in recordings))
    print('Quantization clipped samples:', sum(r['quantization_clipped_samples'] for r in recordings))
    print('Duplicate prepared waveform hashes:', len(rows)-len({r['sha256'] for r in rows}))
    print('Manifest SHA256:', metadata['manifest_sha256'])
    print('Saved:', out.resolve(), '\nNo ITU data, checkpoints, model inference or tuning accessed.')


def self_test():
    t = np.arange(441000)/44100
    a = (0.25*32768*np.sin(2*np.pi*440*t)).astype(np.int16)
    z, ch, clip, rms = prepare_array(44100, np.column_stack((a,a)))
    require(ch==2 and clip==0 and len(z)==220500, 'Shape/gain test failed')
    require(abs(db(z.astype(float)/32768)-20*np.log10(0.25/np.sqrt(2)))<0.03, 'Gain changed')
    high = (0.25*32768*np.sin(2*np.pi*15000*t)).astype(np.int16)
    q, *_ = prepare_array(44100,high)
    require(db(q[100:-100].astype(float)/32768)<-55,'Anti-alias test failed')
    require(not np.any(prepare_array(44100,np.zeros_like(a))[0]),'Silence failed')
    base, *_ = prepare_array(44100, a)
    extra, *_ = prepare_array(44100, np.r_[a, np.int16([123, -456])])
    require(np.array_equal(base, extra), 'Extra-sample trimming failed')
    short, *_ = prepare_array(44100, a[:-2])
    expected_short, *_ = prepare_array(44100, np.pad(a[:-2], (0, 2)))
    require(np.array_equal(short, expected_short), 'Short-file padding failed')
    for wrong in (a[:-442], np.pad(a, (0, 442))):
        try:
            prepare_array(44100, wrong)
        except ValueError:
            pass
        else:
            raise AssertionError('Excessive duration discrepancy accepted')
    check_inventory([f'{c}_{i:03d}.wav' for c in CLASSES for i in range(1,31)])
    index = {'hash': ('background', 'svanstrom_background_001')}
    require(duplicate_identity(index, 'new', 'background', 'other', 'source') is None, 'Novel hash test failed')
    require(duplicate_identity(index, 'hash', 'background', 'other', 'source') == 'svanstrom_background_001', 'Duplicate test failed')
    try:
        duplicate_identity(index, 'hash', 'drone', 'other', 'source')
    except ValueError:
        pass
    else:
        raise AssertionError('Conflicting label duplicate accepted')
    print('External preparation checks (shape, gain, anti-alias, silence, duration tolerance, inventory, duplicate policy): PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Local directory containing the original 90 WAV files')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test()
    if not args.self_test:
        run(args.source)
