"""Freeze train-only DSP candidates for subsequent untouched validation.
Run from repo root: python freeze_dsp_candidates.py
Requires earlier fusion, conditional fusion, residual audit and mitigation scripts.
No audio, validation/test features or labels, or original frozen files are modified.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import optimize_final_dsp_fusion as fusion
import investigate_residual_errors as audit
import optimize_conditional_fusion as conditional

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/dsp_validation_freeze'
SPECS = [('V1', None, None), ('Recovery4', 'recovery', .04),
         ('Both4_primary', 'both', .04), ('Both5_exploratory', 'both', .05)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fit(raw, prep, y, tr, configs):
    fitted = {}
    for key in audit.FAMILIES:
        c = configs[key]
        names = c['features']
        x = np.column_stack([raw[n][tr] for n in names])
        center, scale = fusion.scale_fit(x)
        rule = (c['family'], tuple(range(len(names))), tuple(c['weights_or_offset']))
        s = fusion.rule_score((x-center)/scale, rule)
        cutoff = fusion.calibrate(s, y[tr], c['calibration_limit'])
        fitted[key] = dict(family=rule[0], features=names, weights_or_offset=list(rule[2]),
                           center=center.tolist(), scale=scale.tolist(), threshold=float(cutoff),
                           margin_scale=float(audit.positive_scale(s[~y[tr]])),
                           calibration_limit=c['calibration_limit'])
    for key in audit.CANDIDATES:
        bg = prep[key][tr][~y[tr]]
        fitted[key] = dict(threshold=float(fusion.calibrate(bg, np.zeros(len(bg), bool), .04)),
                           margin_scale=float(audit.positive_scale(bg)), calibration_limit=.04)
    return fitted


def margins(raw, prep, idx, fitted):
    m = {}
    for key in audit.FAMILIES:
        c = fitted[key]
        x = np.column_stack([raw[n][idx] for n in c['features']])
        rule = (c['family'], tuple(range(x.shape[1])), tuple(c['weights_or_offset']))
        s = fusion.rule_score((x-np.array(c['center']))/np.array(c['scale']), rule)
        m[key] = (s-c['threshold'])/c['margin_scale']
    for key in audit.CANDIDATES:
        c = fitted[key]
        m[key] = (prep[key][idx]-c['threshold'])/c['margin_scale']
    require(all(np.isfinite(v).all() for v in m.values()), 'Nonfinite margins')
    return m


def self_test():
    conditional.self_test()
    rng = np.random.default_rng(42)
    y = np.tile([False, True], 30)
    raw = {'a': rng.normal(size=60)+2*y, 'h': rng.normal(size=60)+2*y}
    prep = {k: rng.normal(size=60)+y for k in audit.CANDIDATES}
    cfg = {k: dict(family=k, features=['a'], weights_or_offset=[1.], calibration_limit=.05)
           for k in audit.FAMILIES}
    cfg['Overall'].update(family='AH weighted', features=['a','h'], weights_or_offset=[.5,.5])
    tr = np.arange(40); te = np.arange(40,60)
    f = fit(raw,prep,y,tr,cfg)
    m = margins(raw,prep,te,f)
    # Holdout values cannot affect fitting.
    raw2 = {k:v.copy() for k,v in raw.items()}; raw2['a'][te] += 1000
    assert fit(raw2,prep,y,tr,cfg) == f
    assert np.array_equal(conditional.predict(m,'none','none'),m['Overall']>0)
    assert np.array_equal(m['Overall'],margins(raw,prep,te,json.loads(json.dumps(f)))['Overall'])
    print('Freeze numerical checks (no holdout fit, serialization, base decision): PASS')


def main():
    self_test()
    if '--self-test' in sys.argv:
        return
    require(not OUT.exists(), f'{OUT} already exists. Preserve it; do not overwrite a freeze.')
    ref = audit.REF/'outer_decisions.csv'
    cfgpath = audit.REF/'provisional_refits.json'
    if not cfgpath.exists():
        cfgpath = audit.LIVE/'provisional_refits.json'
        print('Using original live provisional refit JSON (not present in V1 snapshot).')
    trainpath = ROOT/'data/training_features.csv'
    mit = audit.MIT/'scores.csv'
    archive_folders = {
        'autocorrelation_optimization': ('wave ',),
        'harmonic_optimization': ('mean8 ',),
        'temporal_optimization': ('hard_', 'median ')}
    archive_paths = [ROOT/'results'/folder/(folder.split('_')[0]+'_scores.npz') for folder in archive_folders]
    # Hash input scores and exact source code used to reproduce this step.
    inputs = [ref,cfgpath,trainpath,mit,*archive_paths,Path(__file__),Path(fusion.__file__),
              Path(audit.__file__),Path(conditional.__file__)]
    before = {str(p.relative_to(ROOT)):audit.digest(p) for p in inputs}
    d = pd.read_csv(ref)
    trdata = audit.align(d,pd.read_csv(trainpath),audit.KEYS[:3])
    if 'partition' in trdata:
        require(set(trdata.partition)=={'train'}, 'Nontraining records')
    require(len(d)==3844 and d.filename.is_unique and d.group.nunique()==30, 'Invalid train reference')
    require(d.label.value_counts().to_dict()=={'drone':3144,'background':700}, 'Class counts differ')
    y=d.label.eq('drone').to_numpy(); groups=d.group.to_numpy(); folds=d.outer_fold.to_numpy(int)
    require(d.groupby('group').outer_fold.nunique().eq(1).all() and set(folds)==set(range(1,6)), 'Invalid groups')
    require([d.loc[folds==f,'group'].nunique() for f in range(1,6)]==[5,7,7,7,4], 'Fold mismatch')
    base=audit.binary(d.Overall)
    require(((base&y).sum(),(base&~y).sum())==(2989,30), 'Frozen V1 mismatch')
    configs=json.loads(cfgpath.read_text(encoding='utf-8'))
    wanted=set(n for k in audit.FAMILIES for n in configs[k]['features'])
    ids=d.filename.map(fusion.basename).tolist(); raw={}
    require(len(set(ids))==len(ids), 'Duplicate basenames')
    for folder,prefix in archive_folders.items():
        names=sorted(n for n in wanted if n.startswith(prefix))
        if names:
            raw.update(fusion.read_archive(ROOT/'results'/folder,ids,names))
    require(set(raw)==wanted,'Missing required scores')
    p=audit.align(d,pd.read_csv(mit)); prep={k:p[k].to_numpy(float) for k in audit.CANDIDATES}
    require(all(np.isfinite(v).all() for v in prep.values()), 'Invalid preprocessing scores')
    idx=np.arange(len(d)); full=fit(raw,prep,y,idx,configs)
    for k in audit.FAMILIES:
        for field in ('center','scale','threshold'):
            require(np.allclose(full[k][field],configs[k][field],rtol=1e-9,atol=1e-9),f'Provisional refit mismatch {k}/{field}')
    print('Full-training V1 provisional parameter regression: PASS')
    # Freeze base structure first; cross-fit only scalers and thresholds. These
    # margins are for gate selection, not independent performance estimation.
    keys=audit.FAMILIES+audit.CANDIDATES
    cross={k:np.full(len(d),np.nan) for k in keys}
    for f in range(1,6):
        tr=idx[folds!=f]; te=idx[folds==f]
        require(not(set(groups[tr]) & set(groups[te])),'Group leakage')
        fm=margins(raw,prep,te,fit(raw,prep,y,tr,configs))
        for k in keys: cross[k][te]=fm[k]
    require(all(np.isfinite(v).all() for v in cross.values()),'Missing crossfit values')
    allm=margins(raw,prep,idx,full)
    candidates={}; rows=[]
    for name,mode,limit in SPECS:
        gate={'recovery':'none','rejection':'none'} if mode is None else conditional.select(cross,y,groups,mode,limit)
        candidates[name]=dict(recovery=gate['recovery'],rejection=gate['rejection'],gate_selection_limit=limit,
                              gate_selection_feasible=gate.get('inner_feasible'))
        a=conditional.predict(cross,gate['recovery'],gate['rejection'])
        b=conditional.predict(allm,gate['recovery'],gate['rejection'])
        for split,pred in [('crossfit_gate_selection',a),('apparent_full_training',b)]:
            rows.append(dict(candidate=name,split=split,**fusion.metrics(pred,y,groups)))
    protocol=dict(note='Training-selected fixed base structures and gates; not independent CV or validation.',
                  base=full,candidates=candidates,inputs_sha256=before,
                  validation_selection='Require observed validation PFA <= 0.05; maximize PD, then macro_PD, then minimize PFA, then favor V1 on exact ties. If none meets PFA constraint, report failure; no automatic tuning.',
                  test_policy='Test is untouched until validation selection; no refit or threshold adjustment before test.',
                  primary_development_candidate='Both4_primary',
                  exploratory_challenger='Both5_exploratory')
    require(all(audit.digest(ROOT/p)==h for p,h in before.items()),'Input changed unexpectedly')
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'frozen_candidates.json').write_text(json.dumps(protocol,indent=2,allow_nan=False),encoding='utf-8')
    pd.DataFrame(rows).to_csv(OUT/'training_diagnostics.csv',index=False)
    print('\nFROZEN GATES (training selection only)')
    for k,v in candidates.items(): print(k, json.dumps(v))
    print('\nTRAINING DIAGNOSTICS (not independent)')
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print('\nCONFIG SHA256:',audit.digest(OUT/'frozen_candidates.json'))
    print('Saved:',OUT)
    print('No validation/test/audio read. V1 snapshot unchanged. Ready for validation feature extraction.')


if __name__=='__main__':
    main()
