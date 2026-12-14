"""Extract frozen DSP inputs on validation only. Run from repository root.
python extract_validation_features.py [--check-only] [--offline]
No validation evaluation, model fitting, threshold tuning or test audio access.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import pandas as pd
import soundfile as sf
import build_training_features as base
import optimize_autocorrelation_features as acf
import optimize_harmonic_features as harmonic
import optimize_temporal_features as temporal
import investigate_interference_mitigation as mitigation
import investigate_residual_errors as audit
import optimize_final_dsp_fusion as fusion
import freeze_dsp_candidates as freeze
import optimize_conditional_fusion as conditional

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'results/dsp_validation_freeze/frozen_candidates.json'
OUT = ROOT / 'results/dsp_validation_features'
EXPECTED_HASH = '5e76cb776bc0f586825bb862ca01a0187b33000c6f68c47504b59aae0784d46d'
META = ['filename', 'label', 'group', 'partition']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hashes(config):
    require(digest(CONFIG) == EXPECTED_HASH, 'Frozen configuration hash mismatch; stop, do not refit.')
    for name, value in config['inputs_sha256'].items():
        p = ROOT / name
        require(p.is_file() and digest(p) == value, f'Frozen input changed/missing: {name}')


def feature_plan(config):
    wanted = sorted({n for k in audit.FAMILIES for n in config['base'][k]['features']})
    plan = {}
    for name in wanted:
        hits = [(module, i) for module in (acf, harmonic, temporal)
                for i, original in enumerate(module.NAMES)
                if fusion.clean(original) == fusion.clean(name)]
        require(len(hits) == 1, f'Unknown/ambiguous frozen feature: {name}')
        plan[name] = hits[0]
    return plan


def extract(x, plan):
    # Use the exact development implementations; no alternative algorithms.
    arrays = {module: module.extract(x) for module in (acf, harmonic, temporal)
              if any(m is module for m, i in plan.values())}
    raw = {name: float(arrays[module][i]) for name, (module, i) in plan.items()}
    extra = mitigation.scores(x)
    prep = {name: float(extra[name]) for name in audit.CANDIDATES}
    require(np.isfinite(list(raw.values()) + list(prep.values())).all(), 'Nonfinite scores')
    return raw, prep


def read_verified(name, checksums):
    path = (ROOT / 'data/itu' / name).resolve()
    require(path.is_relative_to((ROOT/'data/itu').resolve()), f'Unsafe path: {name}')
    require(name in checksums and path.is_file(), f'Missing checksum or WAV: {name}')
    require(digest(path) == checksums[name], f'Checksum mismatch: {name}')
    info = sf.info(path)
    require((info.samplerate, info.frames, info.channels, info.subtype, info.format) ==
            (base.FS, base.FS, 1, 'PCM_16', 'WAV'), f'Invalid WAV format: {name}')
    x, fs = sf.read(path, dtype='float64')
    require(fs == base.FS and x.shape == (base.FS,) and np.isfinite(x).all(), name)
    return x


def manifest():
    d = pd.read_csv(ROOT/'data/manifest.csv')
    require(set(META).issubset(d) and not d[META].isna().any().any(), 'Invalid metadata')
    require(d.filename.is_unique and d.filename.map(fusion.basename).is_unique, 'Duplicate IDs')
    require(d.partition.value_counts().to_dict() == {'train':3844, 'val':823, 'test':824}, 'Partition mismatch')
    expected = {'train':(3144,700,30), 'val':(673,150,12), 'test':(674,150,13)}
    for split,(nd,nb,ng) in expected.items():
        z = d[d.partition.eq(split)]
        require(z.label.value_counts().to_dict()=={'drone':nd,'background':nb} and z.group.nunique()==ng, f'Split mismatch: {split}')
    require(d.groupby('group').partition.nunique().eq(1).all(), 'Group leakage')
    require(d.groupby('group').label.nunique().eq(1).all(), 'Mixed group labels')
    return d


def training_regression(train, config, plan, checksums):
    ids = train.filename.map(fusion.basename).tolist()
    require(len(ids)==3844 and len(set(ids))==len(ids), 'Training IDs invalid')
    raw = {}
    for module, folder in [(acf,'autocorrelation_optimization'), (harmonic,'harmonic_optimization'), (temporal,'temporal_optimization')]:
        names = [name for name,(m,i) in plan.items() if m is module]
        if names:
            raw.update(fusion.read_archive(ROOT/'results'/folder, ids, names))
    saved = pd.read_csv(audit.MIT/'scores.csv')
    saved = audit.align(train,saved,keys=audit.KEYS[:3])
    prep = {k:saved[k].to_numpy(float) for k in audit.CANDIDATES}
    # Verify the full frozen model against the apparent full-training diagnostics.
    margins = freeze.margins(raw,prep,np.arange(len(train)),config['base'])
    y = train.label.eq('drone').to_numpy()
    diag = pd.read_csv(CONFIG.parent/'training_diagnostics.csv')
    diag = diag[diag.split.eq('apparent_full_training')].set_index('candidate')
    for name, spec in config['candidates'].items():
        p = conditional.predict(margins,spec['recovery'],spec['rejection'])
        actual = fusion.metrics(p,y,train.group.to_numpy())
        for k in ('TP','FP','PD','PFA','macro_PD','worst_PD'):
            require(np.isclose(actual[k],diag.loc[name,k],rtol=0,atol=1e-10), f'Frozen regression failed: {name}/{k}')
    print('Frozen apparent-training decision counts and rates: PASS')
    # Audio regression: one deterministic clip from each training group (30).
    idx = [int(v[0]) for v in train.groupby('group',sort=True).indices.values()]
    worst = 0.
    for i in idx:
        r,p = extract(read_verified(train.iloc[i].filename,checksums),plan)
        for key,val in {**r,**p}.items():
            expected = (raw if key in raw else prep)[key][i]
            worst = max(worst,abs(val-expected))
            require(np.isclose(val,expected,rtol=0,atol=1e-7),f'Audio regression failed: {train.iloc[i].filename}/{key}: {val} vs {expected}')
    print(f'Training audio regression: PASS ({len(idx)} clips / all 30 groups; max absolute error {worst:.3g})')
    return worst


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-only',action='store_true',help='Run regression checks without validation audio')
    ap.add_argument('--offline',action='store_true',help='Require all validation WAVs to exist locally')
    args=ap.parse_args()
    os.chdir(ROOT)
    start=time.perf_counter()
    require(args.check_only or not OUT.exists(), f'Output exists: {OUT}; preserve previous extraction.')
    config=json.loads(CONFIG.read_text(encoding='utf-8'))
    verify_hashes(config)
    # Snapshot all project-root Python source hashes, including imported helpers.
    sources={str(p.relative_to(ROOT)):digest(p) for p in ROOT.glob('*.py')}
    manifest_hash=digest(ROOT/'data/manifest.csv')
    d=manifest()
    train=d[d.partition.eq('train')].reset_index(drop=True)
    val=d[d.partition.eq('val')].reset_index(drop=True)
    plan=feature_plan(config)
    print('Frozen config hash and input hashes: PASS')
    print('Manifest and source-group separation: PASS')
    print('Frozen raw inputs:')
    for name in plan: print(' ',name)
    print('Preprocessing inputs:',', '.join(audit.CANDIDATES))
    checksums=base.load_checksums()
    checksum_hash=digest(ROOT/'data/itu/SHA256SUMS')
    err=training_regression(train,config,plan,checksums)
    if args.check_only:
        print('CHECK ONLY: no validation/test audio accessed.')
        return
    missing=[name for name in val.filename if not (ROOT/'data/itu'/name).is_file()]
    if missing:
        require(not args.offline,'Missing validation WAV files in offline mode')
        from huggingface_hub import snapshot_download
        print(f'Downloading {len(missing)} missing validation WAVs from pinned revision only.',flush=True)
        snapshot_download(repo_id=base.REPO,repo_type='dataset',revision=base.REVISION,
                          local_dir=ROOT/'data/itu',allow_patterns=missing,max_workers=8)
    require(set(val.filename).issubset(checksums),'Missing validation checksums')
    rows=[]
    for i,row in enumerate(val[META].to_dict('records'),1):
        x=read_verified(row['filename'],checksums)
        raw,prep=extract(x,plan)
        rows.append({**row,**raw,**prep})
        if i%50==0 or i==len(val): print(f'Validation extracted: {i}/{len(val)}',flush=True)
    df=pd.DataFrame(rows)
    names=list(plan)+audit.CANDIDATES
    require(df[META].equals(val[META]) and np.isfinite(df[names].to_numpy(float)).all(),'Invalid validation output')
    verify_hashes(config)
    require(all(digest(ROOT/p)==h for p,h in sources.items()),'Source files changed')
    require(digest(ROOT/'data/manifest.csv')==manifest_hash and digest(ROOT/'data/itu/SHA256SUMS')==checksum_hash,'Dataset metadata changed')
    OUT.mkdir(parents=True,exist_ok=False)
    df.to_csv(OUT/'validation_features.csv',index=False,float_format='%.17g')
    np.savez_compressed(OUT/'validation_scores.npz',filename=df.filename.to_numpy(dtype=str),feature=np.array(names,dtype=str),scores=df[names].to_numpy(float))
    provenance=dict(config_sha256=EXPECTED_HASH,revision=base.REVISION,manifest_sha256=manifest_hash,checksums_sha256=checksum_hash,source_sha256=sources,training_regression_clips=30,training_max_abs_error=err,partition='val',clips=len(df),groups=int(df.group.nunique()),feature_names=names,output_sha256={p.name:digest(p) for p in OUT.iterdir()})
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False),encoding='utf-8')
    print('\nVALIDATION FEATURE EXTRACTION: PASS')
    print(f'Clips: {len(df)}; groups: {df.group.nunique()}; numeric features: {len(names)}')
    print('Class counts:',df.label.value_counts().to_dict())
    print('Config SHA256:',EXPECTED_HASH)
    print('Saved:',OUT)
    print(f'Elapsed: {time.perf_counter()-start:.2f} s')
    print('Frozen inputs unchanged. No validation thresholds fitted or performance evaluated. Test audio untouched.')


if __name__=='__main__':
    main()
