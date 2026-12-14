"""Freeze the validation-selected Recovery4 DSP reference, without fitting.
Run from the repository root: python finalize_validated_dsp.py [--self-test]
Reads existing train/validation artifacts; never opens test audio or features.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import evaluate_frozen_dsp_validation as ev
import extract_validation_features as ex
import investigate_residual_errors as audit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/dsp_validated_reference'
EXPECTED = {'V1': (653,20,2,148), 'Recovery4': (659,14,2,148),
            'Both4_primary': (659,14,2,148), 'Both5_exploratory': (658,15,2,148)}
GATE = 'Temporal>0 & mid_relative_above500_all>0'
PRE = 'mid_relative_above500_all'

# This deliberately compact, NumPy-only decision stage consumes *extracted*
# feature vectors. It is not a new feature extractor or a raw-audio deployment.
RUNTIME = '''"""Frozen Recovery4 decision stage; NumPy only. No fitting."""
import numpy as np


def margin(features, spec):
    if 'features' not in spec:
        score = np.asarray(features[spec['input_name']], dtype=float)
    else:
        x = np.column_stack([np.asarray(features[n], dtype=float) for n in spec['features']])
        x = (x - np.array(spec['center'])) / np.array(spec['scale'])
        family = spec['family']
        w = np.array(spec['weights_or_offset'])
        if family == 'AH OR':
            score = np.max(x, axis=1)
        elif family == 'AH AND':
            score = np.min(x, axis=1)
        elif family == 'AHT hybrid':
            score = np.maximum(x[:, :2] @ w[:2], x[:, 2] + w[2])
        elif family in ('ACF', 'Harmonic', 'Temporal', 'AH weighted', 'AHT weighted'):
            score = x @ w
        else:
            raise ValueError(f'Unsupported rule: {family}')
    return (score - spec['threshold']) / spec['margin_scale']


def predict(features, model):
    """Return boolean drone decisions for equally sized 1-D feature arrays."""
    if model['recovery'] != 'Temporal>0 & mid_relative_above500_all>0' or model['rejection'] != 'none':
        raise ValueError('Unexpected frozen recovery rule')
    x = {n: np.asarray(features[n], dtype=float) for n in model['required_features']}
    if any(v.ndim != 1 or not np.isfinite(v).all() for v in x.values()) or len({len(v) for v in x.values()}) != 1:
        raise ValueError('Invalid feature vectors')
    b = model['base']
    v = margin(x, b['Overall'])
    t = margin(x, b['Temporal'])
    p = margin(x, b['mid_relative_above500_all'])
    if not all(np.isfinite(a).all() for a in (v,t,p)):
        raise ValueError('Nonfinite margins')
    return (v > 0) | ((t > 0) & (p > 0))
'''


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_model(cfg):
    gate = cfg['candidates']['Recovery4']
    require(gate['recovery'] == GATE and gate['rejection'] == 'none', 'Unexpected selected gate')
    b = {k: dict(cfg['base'][k]) for k in ('Overall','Temporal',PRE)}
    b[PRE]['input_name'] = PRE
    features = sorted({n for k in ('Overall','Temporal') for n in b[k]['features']} | {PRE})
    return dict(model_name='DSP Recovery4',version='validated_v1',
                configuration_sha256=ex.EXPECTED_HASH,
                sample_rate_hz=22050, clip_samples=22050,
                required_features=features,base=b,recovery=GATE,rejection='none',
                decision='Overall_margin > 0 OR (Temporal_margin > 0 AND preprocessing_margin > 0)',
                note='Score-level export only; use original DSP extraction functions. No refit.')


def runtime_functions():
    ns={}; exec(compile(RUNTIME,'recovery4_inference.py','exec'),ns)
    return ns


def self_test():
    rng=np.random.default_rng(42); n=100
    raw={k:rng.normal(size=n) for k in ('a','h','t')}
    prep={k:rng.normal(size=n) for k in audit.CANDIDATES}
    b={k:dict(family=k,features=[v],weights_or_offset=[1.],center=[0.1],scale=[2.],threshold=.2,margin_scale=.7)
       for k,v in zip(audit.FAMILIES[:3],['a','h','t'])}
    b['Overall']=dict(family='AHT weighted',features=['a','h','t'],weights_or_offset=[.5,.25,.25],center=[0.]*3,scale=[1.]*3,threshold=.2,margin_scale=.8)
    b.update({k:dict(threshold=.1,margin_scale=.8) for k in prep})
    cfg=dict(base=b,candidates={k:dict(recovery=r,rejection=j) for k,r,j in zip(ev.NAMES,['none',GATE,GATE,'near 2 & Temporal>0'],['none','none','none','near 0.25 & A,H<=0'])})
    model=export_model(cfg); ns=runtime_functions()
    for family,weights in [('AHT weighted',[.5,.25,.25]),('AHT hybrid',[.5,.5,-1]),('AH OR',[]),('AH AND',[]),('AH weighted',[.5,.5])]:
        c=cfg['base']['Overall']; c['family']=family; c['weights_or_offset']=weights
        c['features']=['a','h'] if family.startswith('AH ') else ['a','h','t']
        c['center']=[0.]*len(c['features']); c['scale']=[1.]*len(c['features'])
        _,p=ev.predict_all(cfg,raw,prep)
        model=export_model(cfg)
        require(np.array_equal(ns['predict']({**raw,**prep},model),p['Recovery4']),f'Runtime mismatch: {family}')
    # Strict inequalities: exact equality is negative; two positive recovery
    # margins rescue a negative base, even far below threshold.
    toy=dict(required_features=['v','t','p'],recovery=GATE,rejection='none',base={
        k:dict(input_name=i,threshold=0.,margin_scale=1.) for k,i in [('Overall','v'),('Temporal','t'),(PRE,'p')]})
    require(ns['predict']({'v':[0,-10,1,-1], 't':[0,1,-1,1], 'p':[1,1,-1,0]},toy).tolist()==[False,True,True,False],'Gate equality failure')
    print('Compact inference numerical tests (fusion variants, strict ties, recovery): PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    self_test()
    if args.self_test: return
    require(not OUT.exists(),f'{OUT} exists; preserve the first reference.')
    cfg,d,raw,prep,diag,files=ev.load_inputs()
    selection_path=ev.OUT/'validation_selection.json'
    sel=json.loads(selection_path.read_text(encoding='utf-8'))
    require(sel['selected_candidate']=='Recovery4' and sel['config_sha256']==ex.EXPECTED_HASH and sel['partition']=='val','Selection mismatch')
    require(sel['selected_frozen_gate']==cfg['candidates']['Recovery4'],'Selected gate mismatch')
    for name,value in sel['input_hashes'].items():
        require(digest(ROOT/name)==value,f'Evaluation input changed: {name}')
    m,p=ev.predict_all(cfg,raw,prep); s,g=ev.summarize(d,p)
    require(ev.select(s)=='Recovery4','Original selection not reproduced')
    saved=pd.read_csv(ev.OUT/'validation_metrics.csv').set_index('candidate')
    original=pd.read_csv(ev.OUT/'per_recording_decisions.csv')
    require(original[ev.META].equals(d[ev.META]),'Saved validation IDs changed')
    for row in s.itertuples():
        n=row.candidate; counts=tuple(int(getattr(row,k)) for k in ('TP','FN','FP','TN'))
        require(counts==EXPECTED[n],f'Reported validation counts changed: {n}')
        require(tuple(int(saved.loc[n,k]) for k in ('TP','FN','FP','TN'))==counts,f'Saved metric mismatch: {n}')
        require(np.array_equal(audit.binary(original[n]),p[n]),f'Saved decisions mismatch: {n}')
        for k in ('PD','PFA','BA','macro_PD','worst_PD','accuracy'):
            require(np.isclose(float(saved.loc[n,k]),getattr(row,k),rtol=0,atol=1e-12),f'Metric mismatch: {n}/{k}')
    model=export_model(cfg)
    independent=runtime_functions()['predict']({**raw,**prep},model)
    require(np.array_equal(independent,p['Recovery4']),'Compact inference differs from original')
    print('Original validation selection and all 823 decisions: PASS')
    print('Compact Recovery4 decision stage parity: PASS (823/823)')
    # Preserve the small reports and exact configuration. Source/data artifacts
    # remain in their original locations, with hashes for reproducibility.
    snapshot=[ev.CONFIG,ev.CONFIG.parent/'training_diagnostics.csv',ev.FEATURES/'provenance.json',
              *[ev.OUT/n for n in ('validation_selection.json','validation_metrics.csv','group_metrics.csv','continuous_score_metrics.csv','per_recording_decisions.csv','01_operating_points_roc.png','02_confusion_matrices.png','03_group_performance.png','04_class_decisions.png')]]
    source_names=('build_training_features.py','optimize_autocorrelation_features.py','optimize_harmonic_features.py','optimize_temporal_features.py','investigate_interference_mitigation.py','investigate_residual_errors.py','optimize_final_dsp_fusion.py','optimize_conditional_fusion.py','freeze_dsp_candidates.py','extract_validation_features.py','evaluate_frozen_dsp_validation.py','finalize_validated_dsp.py')
    snapshot += [ROOT/n for n in source_names]
    before={str(f.relative_to(ROOT)):digest(f) for f in snapshot}
    ev.verify(files)
    r=s.set_index('candidate').loc['Recovery4']
    report=dict(selected_candidate='Recovery4',partition='val',config_sha256=ex.EXPECTED_HASH,
                selection_status='validation-selected; final test pending',
                validation_metrics={k:(int(r[k]) if k in ('TP','FN','FP','TN') else float(r[k])) for k in ('TP','FN','FP','TN','PD','PFA','BA','accuracy','macro_PD','worst_PD')},
                v1_fusion_auc=float(ev.auc(d.label.eq('drone').to_numpy(),m['Overall'])),
                validation_groups=12,background_groups=3,
                limitations='Same campaign; overlapping clips within groups; no external or final test result. Recovery4 is binary; no AUC assigned to it.',
                original_artifacts_sha256=before,
                original_input_hashes={str(k.relative_to(ROOT)):v for k,v in files.items()})
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        stage=Path(tmp)/'reference'; stage.mkdir()
        for f in snapshot:
            dest=stage/'snapshot'/f.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(f,dest)
            require(digest(dest)==before[str(f.relative_to(ROOT))],f'Copy mismatch: {f}')
        (stage/'recovery4_model.json').write_text(json.dumps(model,indent=2,allow_nan=False),encoding='utf-8')
        (stage/'recovery4_inference.py').write_text(RUNTIME,encoding='utf-8')
        (stage/'reference_manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        hashes={str(f.relative_to(stage)).replace('\\','/'):digest(f) for f in sorted(stage.rglob('*')) if f.is_file()}
        (stage/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
        ev.verify(files); ex.verify_hashes(cfg)
        require(all(digest(ROOT/n)==h for n,h in before.items()),'Source artifact changed during freeze')
        require(not OUT.exists(),'Reference directory unexpectedly exists')
        stage.rename(OUT)
    print('\nVALIDATED DSP REFERENCE: Recovery4')
    print(f'PD: {100*r.PD:.4f}% | PFA: {100*r.PFA:.4f}% | BA: {100*r.BA:.4f}%')
    print('Required raw score inputs:',len(model['required_features']))
    for name in model['required_features']: print(' ',name)
    print('Reference model SHA256:',digest(OUT/'recovery4_model.json'))
    print('Saved:',OUT)
    print('No fitting, threshold changes, audio processing, or test data evaluation. Original V1 and validation results unchanged.')


if __name__=='__main__': main()
