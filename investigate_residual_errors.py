"""Read-only training-development audit of DSP reference V1.
Run from repo root: python investigate_residual_errors.py [--no-show]
Requires existing fusion and interference mitigation results; no audio read.
No classifier fitting/selection or threshold modification. Descriptive only.
"""
from pathlib import Path
import ast
import hashlib
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optimize_final_dsp_fusion as fusion

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'results/dsp_reference_v1/final_dsp_fusion'
LIVE = ROOT / 'results/final_dsp_fusion'
MIT = ROOT / 'results/interference_mitigation'
OUT = ROOT / 'results/residual_error_analysis'
KEYS = ['filename', 'label', 'group', 'outer_fold']
FAMILIES = ['ACF', 'Harmonic', 'Temporal', 'Overall']
CANDIDATES = ['mid_relative_above500_quiet50', 'mid_relative_above500_quiet75',
              'mid_relative_above500_all', 'high_absolute_all']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def binary(s):
    v = s.astype(str).str.strip().str.lower().map({'true': True, 'false': False,
        '1': True, '0': False, '1.0': True, '0.0': False})
    require(v.notna().all(), 'Invalid Boolean values')
    return v.to_numpy(bool)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def align(d, source, keys=KEYS):
    require(not source.filename.duplicated().any(), 'Duplicate source filenames')
    require(len(source) == len(d) and set(source.filename) == set(d.filename), 'IDs differ')
    source = source.set_index('filename').loc[d.filename].reset_index()
    for key in keys:
        require(np.array_equal(source[key].to_numpy(), d[key].to_numpy()), f'Mismatch: {key}')
    return source


def parse_rule(text):
    family, rest = text.split(': ', 1)
    if ' weights/offset=' in rest:
        rest, weights = rest.rsplit(' weights/offset=', 1)
        weights = tuple(ast.literal_eval(weights))
    else:
        weights = () if family in ('AH OR', 'AH AND') else (1.,)
    names = rest.split(' | ')
    return family, names, weights


def positive_scale(values):
    a, b = np.quantile(values, [.25, .75])
    if b-a > 1e-12:
        return b-a
    sd = np.std(values)
    return sd if sd > 1e-12 else 1.


def reconstruct(d, choices, raw):
    y = d.label.eq('drone').to_numpy(); fold = d.outer_fold.to_numpy()
    result = {}
    for detector in FAMILIES:
        margins = np.full(len(d), np.nan); scaled = margins.copy()
        for f in sorted(set(fold)):
            tr = fold != f; te = ~tr
            row = choices[(choices.detector == detector) & (choices.outer_fold == f)]
            require(len(row) == 1, f'Missing or duplicate rule: {detector}, fold {f}')
            row = row.iloc[0]
            family, names, weights = parse_rule(row.rule)
            X = np.column_stack([raw[n] for n in names])
            center, scale = fusion.scale_fit(X[tr])
            rule = (family, tuple(range(len(names))), weights)
            train_score = fusion.rule_score((X[tr]-center)/scale, rule)
            test_score = fusion.rule_score((X[te]-center)/scale, rule)
            cutoff = fusion.calibrate(train_score, y[tr], float(row.calibration_limit))
            require(np.isclose(cutoff, float(row.threshold), atol=1e-10, rtol=1e-10),
                    f'Threshold regression failed: {detector}, fold {f}')
            margins[te] = test_score - cutoff
            scaled[te] = margins[te] / positive_scale(train_score[~y[tr]])
        require(np.isfinite(scaled).all(), 'Nonfinite margins')
        require(np.array_equal(margins > 0, binary(d[detector])), f'Decision regression failed: {detector}')
        result[detector + '_margin'] = margins
        result[detector + '_scaled_margin'] = scaled
    return pd.DataFrame(result)


def cdf(ax, x, label):
    x = np.sort(np.asarray(x))
    if len(x):
        ax.step(x, np.arange(1, len(x)+1)/len(x), where='post', label=f'{label} ({len(x)})')


def self_test():
    assert parse_rule('ACF: x') == ('ACF', ['x'], (1.,))
    assert parse_rule('AH OR: a | b') == ('AH OR', ['a','b'], ())
    assert parse_rule('AHT hybrid: a | b | c weights/offset=(0.5, 0.5, -1.0)')[2] == (.5,.5,-1.)
    assert positive_scale(np.ones(8)) == 1.
    # Synthetic fold reconstruction with four identical component rules.
    rows = pd.DataFrame({'label':['background','background','drone','drone']*2,
                         'outer_fold':[1]*4+[2]*4})
    x = np.array([0.,1.,2.,3.]*2); choices = []
    for name in FAMILIES:
        rows[name] = x > 1
        c,s = fusion.scale_fit(x[:4,None]); score = ((x[:4,None]-c)/s).ravel()
        cut = fusion.calibrate(score, np.array([False,False,True,True]), .05)
        for f in (1,2):
            choices.append(dict(detector=name,outer_fold=f,rule='ACF: x',calibration_limit=.05,threshold=cut))
    r = reconstruct(rows,pd.DataFrame(choices),{'x':x})
    assert np.array_equal(r.Overall_margin > 0, x > 1)
    print('Numerical checks (rule parsing, scaling, reconstruction): PASS')


def main():
    self_test()
    if '--self-test' in sys.argv:
        return
    ref_file = REF / 'outer_decisions.csv'
    rule_file = REF / 'outer_selected_rules.csv'
    if not rule_file.exists():
        rule_file = LIVE / 'outer_selected_rules.csv'
        print('Frozen rule CSV unavailable; using live saved rules subject to exact regression.')
    inputs = [ref_file, rule_file, ROOT/'data/training_features.csv', MIT/'scores.csv',
              MIT/'fold_thresholds.csv', MIT/'per_recording_decisions.csv']
    before = {p:digest(p) for p in inputs}
    d = pd.read_csv(ref_file)
    require(len(d)==3844 and d.label.value_counts().to_dict()=={'drone':3144,'background':700}, 'Wrong dataset')
    require(d.filename.is_unique and d.group.nunique()==30 and set(d.outer_fold)==set(range(1,6)), 'Wrong IDs/groups/folds')
    require(d.groupby('group').outer_fold.nunique().eq(1).all(), 'Group split leakage')
    train = pd.read_csv(inputs[2]); align(d,train,KEYS[:3])
    if 'partition' in train:
        require(set(train.partition)=={'train'}, 'Non-training input')
    y=d.label.eq('drone').to_numpy(); v=binary(d.Overall); fold=d.outer_fold.to_numpy()
    require(((y&v).sum(),(y&~v).sum(),(~y&v).sum(),(~y&~v).sum())==(2989,155,30,670), 'Frozen confusion mismatch')
    choices=pd.read_csv(rule_file)
    requested=set()
    for text in choices.loc[choices.detector.isin(FAMILIES),'rule']:
        requested.update(parse_rule(text)[1])
    ids=d.filename.map(fusion.basename).tolist()
    require(len(set(ids))==len(ids),'Duplicate basenames')
    raw={}
    for folder,prefix in [('autocorrelation_optimization','wave '),('harmonic_optimization','mean8 '),('temporal_optimization',None)]:
        names=sorted(n for n in requested if (n.startswith(prefix) if prefix else n.startswith(('hard_','median '))))
        if names:
            raw.update(fusion.read_archive(ROOT/'results'/folder,ids,names))
    require(set(raw)==requested,'Unknown required feature: '+str(requested-set(raw)))
    margins=reconstruct(d,choices,raw)
    print('Frozen threshold and decision reconstruction: PASS for all four detectors, all clips')
    s=align(d,pd.read_csv(MIT/'scores.csv')); p=align(d,pd.read_csv(MIT/'per_recording_decisions.csv'))
    th=pd.read_csv(MIT/'fold_thresholds.csv')
    require(np.array_equal(binary(p['V1 frozen']),v),'Mitigation reference differs')
    outcome=np.select([y&v,y&~v,~y&v],['TP','FN','FP'],default='TN')
    m=margins.Overall_scaled_margin.to_numpy(); fn=y&~v; fp=~y&v; tn=~y&~v
    table=pd.concat([d[KEYS+['cohort']],margins],axis=1); table['outcome']=outcome
    table['component_pattern']=[''.join(map(str,row)) for row in np.column_stack([binary(d[n]) for n in FAMILIES[:3]]).astype(int)]
    # Predefined descriptive distance bins in calibration-background IQR units.
    bins=[-1e-15,.10,.25,.50,1.,2.,np.inf]
    table['distance_bin']=pd.cut(np.abs(m),bins=bins,include_lowest=True)
    summary=pd.crosstab(table.outcome,table.distance_bin,dropna=False).reindex(['TP','FN','TN','FP'])
    print('\nABSOLUTE DISTANCE FROM V1 BOUNDARY (calibration background IQR units)')
    print(summary.to_string())
    print('\nERROR DISTANCE QUANTILES')
    print(table.assign(distance=np.abs(m)).groupby('outcome').distance.quantile([.1,.25,.5,.75,.9]).unstack().round(4).to_string())
    print('\nFN COMPONENT MARGINS BY SOURCE GROUP (median; each component in its own background IQR units)')
    print(table.loc[fn].groupby('group')[[n+'_scaled_margin' for n in FAMILIES]].median().round(4).to_string())
    candidate_rows=[]; candidate_margins={}
    for feature in CANDIDATES:
        score=s[feature].to_numpy(float); require(np.isfinite(score).all(),'Invalid candidate scores')
        for limit in (.04,.05):
            q=np.full(len(d),np.nan)
            for f in range(1,6):
                te=fold==f; calib=~te&~y
                row=th[(th.feature==feature)&np.isclose(th.limit,limit)&(th.outer_fold==f)]
                require(len(row)==1,'Candidate threshold missing')
                cutoff=float(row.threshold.iloc[0]); expected=fusion.calibrate(score[calib],y[calib],limit)
                require(np.isclose(cutoff,expected,rtol=1e-10,atol=1e-10),'Candidate threshold mismatch')
                q[te]=(score[te]-cutoff)/positive_scale(score[calib])
            key=f'{feature} @ {limit:.0%}'
            require(np.array_equal(q>0,binary(p[key])),'Candidate decision regression failed: '+key)
            candidate_margins[key]=q; table[key+'_scaled_margin']=q
            recovered=int((fn&(q>0)).sum()); added=int((tn&(q>0)).sum())
            candidate_rows.append(dict(candidate=key,recovered_FN=recovered,new_FP=added,
                recovery_pct=100*recovered/155,additional_FPR_pct=100*added/670,
                hypothetical_OR_PD=(2989+recovered)/3144,hypothetical_OR_PFA=(30+added)/700))
    print('\nCONDITIONAL PREPROCESSING EVIDENCE (V1 negatives only; saved thresholds)')
    audit=pd.DataFrame(candidate_rows); print(audit.round(4).to_string(index=False))
    print('\nAt 5% pooled PFA, the descriptive V1 count has room for only 5 extra FP if none are removed.')
    # Fixed offsets ONLY for sensitivity illustration, not selecting or calibrating a new rule.
    offsets=np.array([-1.,-.5,-.25,-.10,0.,.10,.25,.5,1.])
    sweep=[]
    for t in offsets:
        vhat=m>t
        sweep.append(dict(offset=t,PD=vhat[y].mean(),PFA=vhat[~y].mean(),
                          recovered_FN=int((vhat&fn).sum()),lost_TP=int((~vhat&y&v).sum()),
                          new_FP=int((vhat&tn).sum()),removed_FP=int((~vhat&fp).sum())))
    sweep=pd.DataFrame(sweep); print('\nDESCRIPTIVE BOUNDARY SENSITIVITY (not new thresholds)'); print(sweep.round(4).to_string(index=False))
    OUT.mkdir(parents=True,exist_ok=True)
    table.to_csv(OUT/'per_clip_margins.csv',index=False); summary.to_csv(OUT/'distance_bins.csv')
    audit.to_csv(OUT/'conditional_candidates.csv',index=False); sweep.to_csv(OUT/'boundary_sensitivity.csv',index=False)
    table.loc[fn].sort_values('Overall_scaled_margin',ascending=False).to_csv(OUT/'missed_drone_margins.csv',index=False)
    table.loc[fp].sort_values('Overall_scaled_margin').to_csv(OUT/'false_alarm_margins.csv',index=False)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(OUT/name,dpi=150,bbox_inches='tight')
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for mask,name in [(y&v,'TP'),(fn,'FN')]: cdf(ax[0],m[mask],name)
    for mask,name in [(tn,'TN'),(fp,'FP')]: cdf(ax[1],m[mask],name)
    for a,title in zip(ax,['Drone clips','Background clips']):
        a.axvline(0,color='k',ls='--'); a.set(title=title,xlabel='Signed V1 margin / calibration background IQR',ylabel='Empirical CDF'); a.legend(); a.grid(alpha=.2)
    save(fig,'01_margin_cdf.png')
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for a,mask,title in [(ax[0],fn,'155 missed drones'),(ax[1],fp,'30 false alarms')]:
        a.boxplot([margins.loc[mask,n+'_scaled_margin'].to_numpy() for n in FAMILIES]); a.set_xticks(range(1,5),FAMILIES)
        a.axhline(0,color='k',ls='--'); a.set(title=title,ylabel='Signed component margin / calibration background IQR'); a.grid(alpha=.2)
    save(fig,'02_component_margins.png')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for a,feature in zip(axes.ravel(),CANDIDATES):
        q=candidate_margins[feature+' @ 5%']; a.scatter(m[tn],q[tn],s=9,alpha=.3,label='TN'); a.scatter(m[fn],q[fn],s=14,alpha=.65,label='FN')
        a.axhline(0,color='k',ls='--'); a.set(title=feature,xlabel='V1 margin (scaled)',ylabel='Candidate margin (scaled)'); a.legend(); a.grid(alpha=.2)
    save(fig,'03_conditional_evidence.png')
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(100*sweep.PFA,100*sweep.PD,'o-'); ax.axvline(5,color='k',ls='--')
    for row in sweep.itertuples(): ax.annotate(f'{row.offset:+g}',(100*row.PFA,100*row.PD),xytext=(4,4),textcoords='offset points')
    ax.set(title='Descriptive V1 boundary sensitivity (offset labels)',xlabel='Pooled PFA [%]',ylabel='Pooled PD [%]'); ax.grid(alpha=.2); save(fig,'04_boundary_sensitivity.png')
    require(all(digest(p)==h for p,h in before.items()),'Input changed unexpectedly')
    print('\nSaved to',OUT); print('Input hashes unchanged. Training-development only; no audio, validation/test, or new thresholds fitted.')
    if '--no-show' not in sys.argv: plt.show()
    else: plt.close('all')


if __name__=='__main__':
    main()
