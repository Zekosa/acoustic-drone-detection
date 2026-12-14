"""Phase 5.2: audit all 13 DSP features on training data only.
Run from project root: python audit_dsp_features.py [--no-show]
Requires numpy, pandas, matplotlib. Does not read WAVs or validation/test features.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

OUT = Path('results/dsp_audit')
META = ['filename', 'label', 'group']
# Sign preserves the originally hypothesized drone direction.
SPECS = [
    ('F1 RMS', 'rms_dbfs', 1),
    ('F2 Absolute PSD', 'target_db', 1),
    ('F3 Relative PSD', 'ratio_db', 1),
    ('F4 Temporal mean', 'temporal_mean_db', 1),
    ('F5 Temporal median', 'temporal_median_db', 1),
    ('F6 Temporal maximum', 'temporal_max_db', 1),
    ('F7 Low transient dominance', 'transient_db', -1),
    ('F8 Persistence', 'persistence', 1),
    ('F9 Low temporal variability', 'variability_db', -1),
    ('F10 Harmonic score', 'harmonic_score', 1),
    ('F11 Autocorrelation', 'autocorr_strength', 1),
    ('F12 Periodicity persistence', 'periodicity_persistence', 1),
    ('F13 Frequency stability', 'frequency_stability', 1),
]
FUSION = 'Fusion 75/25'
NAMES = [x[0] for x in SPECS] + [FUSION]
LIMITS = (0.01, 0.05, 0.10)
COLS = [x[1] for x in SPECS]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def roc(y, score):
    require(y.any() and (~y).any(), 'ROC needs both classes')
    require(np.isfinite(score).all(), 'Nonfinite scores')
    order = np.argsort(-score, kind='stable')
    s, truth = score[order], y[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = np.r_[0, np.cumsum(truth)[ends]]
    fp = np.r_[0, ends+1-np.cumsum(truth)[ends]]
    pdv, pfa = tp/y.sum(), fp/(~y).sum()
    precision = np.divide(tp, tp+fp, out=np.ones(len(tp), float), where=(tp+fp)>0)
    auc = np.trapezoid(pdv, pfa)
    ap = np.sum(np.diff(pdv)*precision[1:])
    return dict(thresholds=np.r_[np.inf,s[ends]], pd=pdv, pfa=pfa,
                precision=precision, auc=auc, ap=ap)


def threshold_at(curve, limit):
    valid = np.flatnonzero(curve['pfa'] <= limit + 1e-12)
    best = valid[np.argmax(curve['pd'][valid])]
    return float(curve['thresholds'][best])


def metrics(y, pred):
    tp, fp = int(np.sum(y & pred)), int(np.sum(~y & pred))
    fn, tn = int(np.sum(y & ~pred)), int(np.sum(~y & ~pred))
    pdv, pfa = tp/(tp+fn), fp/(fp+tn)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, PD=pdv, PFA=pfa,
                balanced_accuracy=(pdv+1-pfa)/2,
                precision=tp/(tp+fp) if tp+fp else np.nan,
                accuracy=(tp+tn)/len(y))


def robust_parameters(df):
    out = {}
    for col in ('harmonic_score', 'temporal_median_db'):
        x = df[col].to_numpy(float)
        q25, q75 = np.percentile(x, [25,75])
        require(q75>q25, 'Zero IQR for '+col)
        out[col] = (float(np.median(x)), float(q75-q25))
    return out


def get_scores(df, params):
    scores = {name: sign*df[col].to_numpy(float) for name,col,sign in SPECS}
    hm, hi = params['harmonic_score']; tm, ti = params['temporal_median_db']
    scores[FUSION] = .75*(df.harmonic_score.to_numpy(float)-hm)/hi + .25*(df.temporal_median_db.to_numpy(float)-tm)/ti
    return scores


def group_rows(df, pred, name, mode, limit):
    rows = []
    for (label,group), part in df.assign(pred=pred).groupby(['label','group'],sort=True):
        rows.append(dict(detector=name, mode=mode, PFA_limit=limit, label=label, group=group,
                         clips=len(part), positive_predictions=int(part.pred.sum()),
                         positive_rate=float(part.pred.mean())))
    return rows


def add_macro(row, groups):
    g = pd.DataFrame(groups)
    row['macro_group_PD'] = g.loc[g.label=='drone','positive_rate'].mean()
    row['macro_group_PFA'] = g.loc[g.label=='background','positive_rate'].mean()
    return row


def save_table(name, rows, display=False):
    table = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    table.to_csv(OUT/f'{name}.csv', index=False)
    if display:
        print('\n'+name.upper())
        print(table.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    return table


def sanity_checks():
    y = np.array([True,True,False,False])
    for s, expected in [(np.array([3,2,1,0]),1), (np.zeros(4),.5), (np.array([0,1,2,3]),0)]:
        assert np.isclose(roc(y,s)['auc'],expected)
        assert np.isclose(roc(y,s)['auc']+roc(y,-s)['auc'],1)
    assert np.isinf(threshold_at(roc(y,np.zeros(4)),.05))
    assert metrics(y,np.ones(4,bool))['balanced_accuracy']==.5


def load_data():
    full = pd.read_csv('data/training_features.csv')
    dev = pd.read_csv('data/periodicity_features.csv')
    manifest = pd.read_csv('data/manifest.csv')
    train = manifest.loc[manifest.partition=='train', META]
    require(len(full)==3844 and full.filename.is_unique,'Unexpected full training size or duplicate filename')
    require(full.label.value_counts().to_dict()=={'drone':3144,'background':700},'Unexpected labels')
    require(full.groupby('label').group.nunique().to_dict()=={'drone':16,'background':14},'Unexpected groups')
    require(full.groupby('group').label.nunique().max()==1,'Mixed-label source group')
    require(not full[META+COLS].isna().any().any(),'Missing training values')
    require(np.isfinite(full[COLS].to_numpy(float)).all(),'Nonfinite training features')
    require(len(full.merge(train,on=META,validate='one_to_one'))==len(full)==len(train),'Manifest mismatch')
    require(len(dev)==200 and dev.filename.is_unique,'Unexpected development subset')
    require(dev.label.value_counts().to_dict()=={'drone':100,'background':100},'Unexpected development classes')
    check=dev.merge(full,on=META,suffixes=('_old','_new'),validate='one_to_one')
    require(len(check)==200,'Development metadata mismatch')
    for col in COLS:
        require(np.allclose(check[col+'_old'],check[col+'_new'],rtol=0,atol=1e-7),'Regression mismatch: '+col)
    return full.sort_values(['label','group','filename']).reset_index(drop=True),dev


def plot_curves(curves,y):
    fig,axes=plt.subplots(1,3,figsize=(18,6),layout='constrained')
    colors=plt.get_cmap('tab20').colors
    for i,name in enumerate(NAMES):
        c=curves[name]; color=colors[i]; style='--' if name==FUSION else '-'
        for ax in axes[:2]:
            ax.plot(c['pfa'],c['pd'],color=color,linestyle=style,label=f"{name}: {c['auc']:.3f}")
        axes[2].step(c['pd'],c['precision'],where='pre',color=color,linestyle=style,label=f"{name}: {c['ap']:.3f}")
    axes[0].plot([0,1],[0,1],'k:',label='Chance')
    axes[0].set(title='Training ROC - original score directions',xlim=(0,1),ylim=(0,1.02))
    axes[1].axvline(.05,color='gray',linestyle=':')
    axes[1].set(title='Low false-positive region',xlim=(0,.15),ylim=(0,1.02))
    axes[2].axhline(y.mean(),color='gray',linestyle=':',label=f'Prevalence {y.mean():.3f}')
    axes[2].set(title='Training precision-recall',xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision')
    for ax in axes[:2]: ax.set(xlabel='False-positive rate',ylabel='Detection rate')
    for ax in axes: ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,loc='lower right'); axes[2].legend(fontsize=7,loc='lower left')
    fig.savefig(OUT/'all_features_roc_pr.png',dpi=150)


def plot_distributions(y,scores,thresholds):
    fig,axes=plt.subplots(4,4,figsize=(17,12),layout='constrained')
    for ax,name in zip(axes.flat,NAMES):
        s=scores[name]
        for mask,label in [(~y,'Background'),(y,'Drone')]:
            v=np.sort(s[mask]); ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=label)
        t=thresholds[name]
        if np.isfinite(t): ax.axvline(t,color='black',linestyle='--',label='5% PFA cutoff')
        else: ax.text(.05,.9,'No finite cutoff selected',transform=ax.transAxes,fontsize=8)
        ax.set(title=name,xlabel='Oriented score',ylabel='Empirical CDF',ylim=(0,1.02))
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    for ax in list(axes.flat)[len(NAMES):]: ax.axis('off')
    fig.suptitle('Class-specific score distributions - full training thresholds')
    fig.savefig(OUT/'class_feature_distributions.png',dpi=150)


def plot_decision_maps(df,pred_fit,pred_held):
    # Each column is one real recording. Order is by group and filename, not elapsed time.
    cmap=ListedColormap(['#c55343','#25866a']); norm=BoundaryNorm([-.5,.5,1.5],2)
    for label in ('drone','background'):
        mask=df.label.to_numpy()==label
        groups=df.loc[mask,'group'].to_numpy(); n=len(groups)
        starts=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1]; ends=np.r_[starts[1:],n]
        mids=(starts+ends-1)/2
        fig,axes=plt.subplots(2,1,figsize=(22,10),sharex=True,layout='constrained')
        for ax,pred,title in zip(axes,[pred_fit,pred_held],['Full-training fitted threshold','Held-out group calibration']):
            p=np.vstack([pred[name][mask] for name in NAMES]); correct=p if label=='drone' else ~p
            ax.imshow(correct.astype(int),aspect='auto',interpolation='nearest',cmap=cmap,norm=norm,extent=(-.5,n-.5,len(NAMES)-.5,-.5))
            ax.set_yticks(range(len(NAMES)),[f'{name} ({correct[i].mean():.1%} correct)' for i,name in enumerate(NAMES)],fontsize=9)
            for k in starts[1:]: ax.axvline(k-.5,color='black',linewidth=.65)
            ax.set_title(title+' - target PFA 5% in calibration')
        axes[-1].set_xticks(mids,[g.replace('drone_interval_','D').replace('background_block_','B') for g in groups[starts]],rotation=45,fontsize=9)
        axes[-1].set_xlabel('Recording groups (clips ordered by filename within each group; not a time axis)')
        axes[0].legend(handles=[Patch(color=cmap(1),label='Correct'),Patch(color=cmap(0),label='Incorrect')],loc='upper right',bbox_to_anchor=(1,1.18),ncol=2)
        fig.suptitle(f'{label.title()} decision map | {n:,} recordings | 14 detectors')
        fig.savefig(OUT/f'{label}_decision_map.png',dpi=220)


def plot_group_rates(groups):
    g=groups[(groups['mode']=='held_out') & (groups.PFA_limit==.05)]
    fig,axes=plt.subplots(2,1,figsize=(17,11),layout='constrained')
    for ax,label,title in zip(axes,['drone','background'],['Drone group detection rate','Background group false-positive rate']):
        p=g[g.label==label].pivot(index='detector',columns='group',values='positive_rate').reindex(NAMES)
        im=ax.imshow(p,aspect='auto',vmin=0,vmax=1,cmap='viridis')
        ax.set_yticks(range(len(NAMES)),NAMES,fontsize=8)
        ax.set_xticks(range(len(p.columns)),[s.replace('drone_interval_','D').replace('background_block_','B') for s in p.columns],rotation=35)
        for i in range(len(p)):
            for j in range(len(p.columns)):
                v=p.iloc[i,j]; ax.text(j,i,f'{v*100:.0f}',ha='center',va='center',fontsize=7,color='black' if v>.6 else 'white')
        ax.set_title(title+' (%) - held-out calibration, target PFA 5%')
        fig.colorbar(im,ax=ax,label='Positive prediction rate')
    fig.savefig(OUT/'group_performance.png',dpi=160)


def complementarity(df,pred):
    y=df.label.to_numpy()=='drone'
    matrices={}
    fig,axes=plt.subplots(1,2,figsize=(18,9),layout='constrained')
    for ax,mask,label in zip(axes,[y,~y],['drone','background']):
        p=np.vstack([pred[n][mask] for n in NAMES]).astype(int)
        # Rows: detector A; columns: detector B. Count positives by B only.
        exclusive=(1-p)@p.T
        mat=pd.DataFrame(exclusive,index=NAMES,columns=NAMES)
        mat.to_csv(OUT/f'{label}_complementarity.csv')
        matrices[label]=mat
        im=ax.imshow(exclusive,cmap='viridis',aspect='equal')
        ax.set_xticks(range(len(NAMES)),NAMES,rotation=90,fontsize=8)
        ax.set_yticks(range(len(NAMES)),NAMES,fontsize=8)
        for i in range(len(NAMES)):
            for j in range(len(NAMES)):
                v=exclusive[i,j]; ax.text(j,i,str(v),ha='center',va='center',fontsize=6,color='black' if v>exclusive.max()*.65 else 'white')
        ax.set_title('Additional detections' if label=='drone' else 'Additional false positives')
        ax.set(xlabel='Add detector B (OR)',ylabel='Existing detector A')
        fig.colorbar(im,ax=ax,shrink=.75,label='Clips positive only under B')
    fig.suptitle('Complementarity at held-out calibrated thresholds (target 5% PFA)')
    fig.savefig(OUT/'complementarity.png',dpi=150)
    return matrices


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-show',action='store_true',help='Save figures without opening windows')
    args=parser.parse_args()
    sanity_checks(); full,dev=load_data(); OUT.mkdir(parents=True,exist_ok=True)
    y=full.label.to_numpy()=='drone'; yd=dev.label.to_numpy()=='drone'
    params=robust_parameters(dev); scores=get_scores(full,params); dev_scores=get_scores(dev,params)
    print('Dataset and all 13 feature regression checks: PASS')
    print(f'Training clips: {len(full)}; groups: {full.group.nunique()}')
    print('Validation/test feature files and audio not read.')
    curves={n:roc(y,s) for n,s in scores.items()}
    ranking=[]; ops=[]; reverse_ops=[]; groups=[]; held_ops=[]; thresholds={}; pred_fit={}; pred_held={}; fold_rows=[]
    for name in NAMES:
        c=curves[name]; d=roc(yd,dev_scores[name]); rev=roc(y,-scores[name]) if name!=FUSION else None
        row=dict(detector=name,dev_AUC=d['auc'],full_AUC=c['auc'],full_AP=c['ap'],reverse_AUC=rev['auc'] if rev else np.nan)
        for limit in LIMITS:
            t=threshold_at(c,limit); pred=scores[name]>=t; m=metrics(y,pred)
            ops.append(dict(detector=name,PFA_limit=limit,threshold=t,**m))
            row[f'PD_at_{int(limit*100)}pct']=m['PD']
            if rev:
                rt=threshold_at(rev,limit)
                reverse_ops.append(dict(detector=name,PFA_limit=limit,reversed_score_threshold=rt,**metrics(y,-scores[name]>=rt)))
                row[f'reverse_PD_at_{int(limit*100)}pct']=metrics(y,-scores[name]>=rt)['PD']
            if limit==.05:
                thresholds[name]=t; pred_fit[name]=pred
                groups.extend(group_rows(full,pred,name,'full_fit',limit))
        ranking.append(row)
    # Each fold excludes the entire target source group. Preserve individual feature signs.
    # Fusion weights stay fixed; fit normalization only on calibration groups.
    held={limit:{n:np.zeros(len(full),bool) for n in NAMES} for limit in LIMITS}
    for group in full.group.unique():
        mask=full.group.to_numpy()==group
        cal=full.loc[~mask]; test=full.loc[mask]; yc=y[~mask]
        p=robust_parameters(cal); sc=get_scores(cal,p); sh=get_scores(test,p)
        for name in NAMES:
            c=roc(yc,sc[name])
            for limit in LIMITS:
                t=threshold_at(c,limit); held[limit][name][mask]=sh[name]>=t
                fold_rows.append(dict(group=group,detector=name,PFA_limit=limit,threshold=t))
    for limit in LIMITS:
        for name in NAMES:
            pred=held[limit][name]; g=group_rows(full,pred,name,'held_out',limit); groups.extend(g)
            held_ops.append(add_macro(dict(detector=name,PFA_limit=limit,**metrics(y,pred)),g))
    pred_held=held[.05]
    rank=pd.DataFrame(ranking).sort_values('full_AUC',ascending=False)
    save_table('feature_ranking',rank,True)
    save_table('full_training_operating_points',ops)
    save_table('reversed_direction_operating_points',reverse_ops)
    held_table=save_table('held_out_operating_points',held_ops)
    print('\nHELD-OUT GROUP CALIBRATION (target 5% PFA)')
    print(held_table[held_table.PFA_limit==.05][['detector','PD','PFA','macro_group_PD','macro_group_PFA','balanced_accuracy']].sort_values('macro_group_PD',ascending=False).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    gd=save_table('group_metrics',groups); save_table('fold_thresholds',fold_rows)
    for label,part in [('all',full),('drone',full[full.label=='drone']),('background',full[full.label=='background'])]:
        part[COLS].corr().to_csv(OUT/f'correlation_{label}.csv')
    # Per-recording scores and decisions at both full-fit and held-out thresholds.
    decisions=full[META].copy()
    for name in NAMES:
        key=name.split()[0] if name!=FUSION else 'fusion'
        decisions[key+'_full_score']=scores[name]
        decisions[key+'_full_positive']=pred_fit[name]
        decisions[key+'_held_positive']=pred_held[name]
    correct=np.vstack([pred_held[n]==y for n in NAMES])
    decisions['held_correct_detector_count']=correct.sum(axis=0)
    decisions.to_csv(OUT/'per_recording_decisions.csv',index=False)
    for label in ('drone','background'):
        d=decisions[decisions.label==label]
        d.to_csv(OUT/f'{label}_decisions.csv',index=False)
        d[d.held_correct_detector_count==0].to_csv(OUT/f'{label}_failed_by_all.csv',index=False)
        print(f'{label}: all {len(NAMES)} detectors wrong on {int((d.held_correct_detector_count==0).sum())} / {len(d)} clips (held-out calibration)')
    plot_curves(curves,y); plot_distributions(y,scores,thresholds)
    plot_decision_maps(full,pred_fit,pred_held); plot_group_rates(gd)
    mats=complementarity(full,pred_held)
    print('\nCOMPLEMENTARITY: add B to F10 Harmonic score with OR (held-out thresholds, not recalibrated)')
    print(pd.DataFrame({'extra_drones':mats['drone'].loc['F10 Harmonic score'],'extra_false_positives':mats['background'].loc['F10 Harmonic score']}).to_string())
    print('\nSaved results to',OUT)
    print('Training-development audit only; reversed score directions are exploratory, not independently validated.')
    if not args.no_show: plt.show()
    else: plt.close('all')


if __name__=='__main__':
    main()
