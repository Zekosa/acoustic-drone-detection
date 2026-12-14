"""Evaluate frozen DSP designs on the training partition only.
Run from project root: python evaluate_full_training.py
No additional packages or audio downloads required.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NAMES = ['RMS', 'Temporal median', 'Harmonic', 'Fusion 75/25']
COLS = ['rms_dbfs', 'temporal_median_db', 'harmonic_score']
LIMITS = [0.01, 0.05, 0.10]
OUT = Path('results/full_training')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def robust_parameters(df):
    params = {}
    for col in ['harmonic_score', 'temporal_median_db']:
        x = df[col].to_numpy(dtype=float)
        q25, q75 = np.percentile(x, [25, 75])
        require(q75 > q25, f'Zero IQR for {col}')
        params[col] = (float(np.median(x)), float(q75-q25))
    return params


def scores_for(df, params):
    h = df['harmonic_score'].to_numpy(dtype=float)
    t = df['temporal_median_db'].to_numpy(dtype=float)
    hm, hi = params['harmonic_score']
    tm, ti = params['temporal_median_db']
    return dict(zip(NAMES, [df['rms_dbfs'].to_numpy(dtype=float), t, h,
                            0.75*(h-hm)/hi + 0.25*(t-tm)/ti]))


def roc(y, scores):
    # Group equal scores before computing rates; no arbitrary tie breaking.
    require(np.isfinite(scores).all(), 'Nonfinite scores')
    require(y.any() and (~y).any(), 'ROC requires both classes')
    order = np.argsort(-scores, kind='stable')
    s, truth = scores[order], y[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = np.r_[0, np.cumsum(truth)[ends]]
    fp = np.r_[0, ends+1-np.cumsum(truth)[ends]]
    thresholds = np.r_[np.inf, s[ends]]
    pdv, pfa = tp/y.sum(), fp/(~y).sum()
    precision = np.divide(tp, tp+fp, out=np.ones(len(tp), dtype=float), where=(tp+fp)>0)
    auc = np.trapezoid(pdv, pfa)
    ap = np.sum(np.diff(pdv)*precision[1:])
    return thresholds, pdv, pfa, precision, auc, ap


def operating_point(curve, limit):
    thresholds, pdv, pfa = curve[:3]
    valid = np.flatnonzero(pfa <= limit + 1e-12)
    # First maximum gives the highest threshold among ties.
    idx = valid[np.argmax(pdv[valid])]
    return float(thresholds[idx])


def metrics(y, pred):
    tp = int(np.sum(y & pred)); fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred)); tn = int(np.sum(~y & ~pred))
    pdv, pfa = tp/(tp+fn), fp/(fp+tn)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, PD=pdv, PFA=pfa,
                balanced_accuracy=(pdv+1-pfa)/2,
                precision=tp/(tp+fp) if tp+fp else np.nan,
                accuracy=(tp+tn)/len(y))


def group_rates(df, predictions, detector, mode):
    rows = []
    for (label, group), part in df.assign(pred=predictions).groupby(['label','group']):
        rows.append(dict(mode=mode, detector=detector, label=label, group=group,
                         clips=len(part), positive_predictions=int(part.pred.sum()),
                         positive_rate=float(part.pred.mean())))
    return rows


def add_macro(row, groups):
    g = pd.DataFrame(groups)
    row['macro_group_PD'] = g.loc[g.label == 'drone', 'positive_rate'].mean()
    row['macro_group_PFA'] = g.loc[g.label == 'background', 'positive_rate'].mean()
    return row


def sanity_checks():
    y = np.array([True, True, False, False])
    for s, expected in [(np.array([3,2,1,0]),1), (np.zeros(4),.5), (np.array([0,1,2,3]),0)]:
        assert np.isclose(roc(y,s)[4], expected)
    assert np.isclose(roc(y,np.zeros(4))[5], .5)
    assert np.isinf(operating_point(roc(y,np.zeros(4)), .05))
    assert metrics(y, np.ones(4,dtype=bool))['balanced_accuracy'] == .5


def main():
    sanity_checks()
    full = pd.read_csv('data/training_features.csv')
    dev = pd.read_csv('data/periodicity_features.csv')
    manifest = pd.read_csv('data/manifest.csv')
    train = manifest.loc[manifest.partition == 'train', ['filename','label','group']]
    require(len(full)==3844 and full.filename.is_unique, 'Unexpected training size or duplicates')
    require(full.label.value_counts().to_dict()=={'drone':3144,'background':700}, 'Unexpected classes')
    require(full.group.nunique()==30, 'Expected 30 training groups')
    require(not full[['filename','label','group']+COLS].isna().any().any(), 'Missing metadata/features')
    joined = full.merge(train, on=['filename','label','group'], validate='one_to_one')
    require(len(joined)==len(full)==len(train), 'Training metadata mismatch')
    require(len(dev)==200 and dev.filename.is_unique, 'Unexpected development subset')
    require(dev.label.value_counts().to_dict()=={'drone':100,'background':100}, 'Unexpected development labels')
    check = dev.merge(full, on=['filename','label','group'], suffixes=('_old','_new'), validate='one_to_one')
    require(len(check)==200, 'Development subset mismatch')
    for col in COLS:
        require(np.allclose(check[col+'_old'],check[col+'_new'],rtol=0,atol=1e-7), f'Regression mismatch: {col}')
    OUT.mkdir(parents=True, exist_ok=True)
    y = full.label.to_numpy()=='drone'
    yd = dev.label.to_numpy()=='drone'
    params = robust_parameters(dev)
    scores = scores_for(full, params)
    dev_scores = scores_for(dev, params)
    dev_curves = {name:roc(yd,s) for name,s in dev_scores.items()}
    print('Dataset and regression checks: PASS')
    print(f'Training: {len(full)} clips; {full.group.nunique()} groups')
    print('Frozen fusion normalization:', params)
    print('Validation/test feature files not read.')
    summaries, ops, groups, frozen, logo = [], [], [], [], []
    fig, axes = plt.subplots(1,3,figsize=(17,5.5))
    for name in NAMES:
        s = scores[name]
        curve = roc(y,s)
        th,pdv,pfa,prec,auc,ap = curve
        summaries.append(dict(detector=name, dev_AUC=dev_curves[name][4], full_AUC=auc, full_AP=ap))
        line, = axes[0].plot(pfa,pdv,label=f'{name}: {auc:.3f}')
        axes[1].plot(pfa,pdv,color=line.get_color(),label=name)
        axes[2].step(pdv,prec,where='pre',color=line.get_color(),label=f'{name}: {ap:.3f}')
        for limit in LIMITS:
            threshold=operating_point(curve,limit)
            pred=s>=threshold
            ops.append(dict(detector=name, PFA_limit=limit, threshold=threshold, **metrics(y,pred)))
            if limit==0.05:
                m=metrics(y,pred)
                axes[1].scatter(m['PFA'],m['PD'],color=line.get_color(),s=35)
                groups.extend(group_rates(full,pred,name,'full_training_fit_5pct'))
        # Freeze the original development-set threshold and scaler.
        threshold=operating_point(dev_curves[name],.05)
        pred=s>=threshold
        g=group_rates(full,pred,name,'frozen_dev_5pct')
        groups.extend(g)
        frozen.append(add_macro(dict(detector=name, threshold=threshold, **metrics(y,pred)),g))
    # Leave-one-group-out calibration: no held-out group's samples used in
    # scaler or threshold fitting for that fold. Designs remain exploratory.
    for name in NAMES:
        predictions=np.zeros(len(full),dtype=bool)
        for group in full.group.unique():
            hold=full.group.to_numpy()==group
            calibration=full.loc[~hold]
            held=full.loc[hold]
            p=robust_parameters(calibration)
            s_cal=scores_for(calibration,p)[name]
            yc=y[~hold]
            threshold=operating_point(roc(yc,s_cal),.05)
            predictions[hold]=scores_for(held,p)[name]>=threshold
        g=group_rates(full,predictions,name,'leave_one_group_out_5pct')
        groups.extend(g)
        logo.append(add_macro(dict(detector=name, **metrics(y,predictions)),g))
    tables=[('full_training_ranking',summaries),('full_training_operating_points',ops),
            ('frozen_development_thresholds',frozen),('group_held_out_calibration',logo)]
    for title,rows in tables:
        table=pd.DataFrame(rows)
        table.to_csv(OUT/f'{title}.csv',index=False)
        print('\n'+title.upper())
        print(table.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    gd=pd.DataFrame(groups)
    gd.to_csv(OUT/'group_metrics.csv',index=False)
    print('\nGroup counts by class:')
    print(full.groupby('label').group.nunique().to_string())
    axes[0].plot([0,1],[0,1],'k:',label='Chance')
    axes[0].set(xlabel='False-positive rate',ylabel='Detection rate',title='Full training ROC',xlim=(0,1),ylim=(0,1.02))
    axes[1].axvline(.05,color='gray',linestyle=':')
    axes[1].set(xlabel='False-positive rate',ylabel='Detection rate',title='Low false-positive region',xlim=(0,.15),ylim=(0,1.02))
    axes[2].axhline(y.mean(),color='gray',linestyle=':',label=f'Prevalence {y.mean():.3f}')
    axes[2].set(xlabel='Recall',ylabel='Precision',title='Full training precision-recall',xlim=(0,1),ylim=(0,1.02))
    for ax in axes:
        ax.grid(alpha=.3); ax.legend(fontsize=8,loc='best')
    fig.tight_layout(); fig.savefig(OUT/'roc_pr_comparison.png',dpi=150)
    # Group-level positive rates from held-out calibration, separated by class.
    group_df=gd[gd['mode']=='leave_one_group_out_5pct']
    fig2,ax2=plt.subplots(2,1,figsize=(15,9),layout='constrained')
    for ax,label,title in zip(ax2,['drone','background'],['Drone groups: detection rate','Background groups: false-positive rate']):
        piv=group_df[group_df.label==label].pivot(index='group',columns='detector',values='positive_rate').reindex(columns=NAMES)
        piv.plot.bar(ax=ax,width=.8)
        ax.set_title(title+' (held-out group calibration)'); ax.set_ylabel('Rate'); ax.set_ylim(0,1.03)
        ax.tick_params(axis='x',rotation=35,labelsize=8); ax.grid(axis='y',alpha=.3)
        if label=='background': ax.axhline(.05,color='black',linestyle=':')
    fig2.savefig(OUT/'group_performance.png',dpi=150)
    print('\nSaved results to', OUT)
    print('All results are training-development measurements, not final test results.')
    plt.show()


if __name__=='__main__':
    main()
