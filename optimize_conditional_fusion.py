"""DSP V2 conditional-fusion development experiment (no audio/val/test access).
Run in repository root: python optimize_conditional_fusion.py [--no-show]
Requires investigate_residual_errors.py and optimize_final_dsp_fusion.py, plus
existing frozen V1, score archives and interference mitigation results.
Outer V1 structures are fixed to saved choices; all inner margins are refitted
on inner training groups. Outer test groups never select gates or thresholds.
The earlier adaptive shortlist and fixed outer structures make this development
CV, not independent validation. No deployment refit or V1 file modification.
"""
from pathlib import Path
from itertools import product
import sys
import time
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import investigate_residual_errors as audit
import optimize_final_dsp_fusion as fusion

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/conditional_fusion'
LIMITS = (.025, .04, .05)
PRE = audit.CANDIDATES
FAMILIES = audit.FAMILIES


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fit_margins(raw, prep, y, tr, te, choices, outer):
    """All scaling and cutoff estimation use tr, never te."""
    result = {}
    for name in FAMILIES:
        row = choices[(choices.detector == name) & (choices.outer_fold == outer)]
        require(len(row) == 1, 'Missing frozen V1 rule')
        row = row.iloc[0]
        family, names, weights = audit.parse_rule(row.rule)
        X = np.column_stack([raw[n] for n in names])
        center, scale = fusion.scale_fit(X[tr])
        rule = (family, tuple(range(len(names))), weights)
        train = fusion.rule_score((X[tr]-center)/scale, rule)
        test = fusion.rule_score((X[te]-center)/scale, rule)
        cutoff = fusion.calibrate(train, y[tr], float(row.calibration_limit))
        result[name] = (test-cutoff)/audit.positive_scale(train[~y[tr]])
    for name in PRE:
        bg = prep[name][tr][~y[tr]]
        cutoff = fusion.calibrate(bg, np.zeros(len(bg), bool), .04)
        result[name] = (prep[name][te]-cutoff)/audit.positive_scale(bg)
    require(all(np.isfinite(v).all() for v in result.values()), 'Invalid margins')
    return result


def build_gates(m):
    """Return recovery/rejection masks, disjoint by construction.
    Gates use only numerical scores, not labels, group IDs or clip IDs.
    Thresholds are in each score's own calibration-background IQR units.
    """
    a,h,t,v = (m[n] for n in FAMILIES)
    neg, pos = v<=0, v>0
    r = {'none': np.zeros(len(v),bool)}
    j = {'none': np.zeros(len(v),bool)}
    # Controls: boundary shifts alone, and limited complementary evidence.
    for width in (.1,.25,.5,1.,2.):
        near = neg & (v >= -width)
        r[f'boundary {width:g}'] = near
        for key in ('ACF','Harmonic','Temporal',*PRE):
            r[f'near {width:g} & {key}>0'] = near & (m[key]>0)
        r[f'near {width:g} & max(A,H)>1'] = near & (np.maximum(a,h)>1)
    # Strong evidence can rescue cases far from the original boundary.
    for key in ('ACF','Harmonic'):
        for strength in (1.,2.,3.,5.):
            r[f'{key}>{strength:g}'] = neg & (m[key]>strength)
    # Require two kinds of evidence for recovery, without distance restriction.
    for key in PRE:
        for comp in ('ACF','Harmonic','Temporal'):
            r[f'{comp}>0 & {key}>0'] = neg & (m[comp]>0) & (m[key]>0)
    # Veto only weak positives, except for explicit boundary-only controls.
    for width in (.1,.25,.5,1.,2.):
        near = pos & (v <= width)
        j[f'boundary {width:g}'] = near
        j[f'near {width:g} & A<=0'] = near & (a<=0)
        j[f'near {width:g} & H<=0'] = near & (h<=0)
        j[f'near {width:g} & A,T<=0'] = near & (a<=0) & (t<=0)
        j[f'near {width:g} & A,H<=0'] = near & (a<=0) & (h<=0)
        j[f'near {width:g} & H only'] = near & (h>0) & (a<=0) & (t<=0)
    return r,j


def predict(m, rname, jname):
    r,j=build_gates(m)
    return ((m['Overall']>0) | r[rname]) & ~j[jname]


def select(m, y, groups, mode, limit):
    """Select using pooled INNER held-out predictions only.
    Disjoint gates allow exact additive counts without materializing all pairs.
    Prefer highest clip PD, then macro PD, then lower PFA.
    If no feasible candidate, minimize PFA and flag infeasibility.
    """
    base=m['Overall']>0; r,j=build_gates(m)
    if mode=='recovery': j={'none':j['none']}
    elif mode=='rejection': r={'none':r['none']}
    elif mode=='boundary':
        r={k:v for k,v in r.items() if k=='none' or k.startswith('boundary')}
        j={k:v for k,v in j.items() if k=='none' or k.startswith('boundary')}
    R=np.stack(list(r.values())); J=np.stack(list(j.values()))
    tp=(base&y).sum()+R[:,y].sum(1)[:,None]-J[:,y].sum(1)[None,:]
    fp=(base&~y).sum()+R[:,~y].sum(1)[:,None]-J[:,~y].sum(1)[None,:]
    weights=np.zeros(len(y)); dg=np.unique(groups[y])
    for g in dg:
        mask=(groups==g)&y; weights[mask]=1/(len(dg)*mask.sum())
    macro=base@weights+(R@weights)[:,None]-(J@weights)[None,:]
    feasible=fp<=int(np.floor(limit*(~y).sum()+1e-10))
    changes=R.sum(1)[:,None]+J.sum(1)[None,:]
    # Stable tie-break: fewer decisions changed, then enumeration order.
    ids=np.argwhere(feasible) if feasible.any() else np.argwhere(fp==fp.min())
    i,k=min(map(tuple,ids),key=lambda q:(-tp[q],-macro[q],fp[q],changes[q],q))
    return dict(recovery=list(r)[i],rejection=list(j)[k],limit=limit,
                inner_PD=float(tp[i,k]/y.sum()),inner_PFA=float(fp[i,k]/(~y).sum()),
                inner_macro_PD=float(macro[i,k]),inner_feasible=bool(feasible[i,k]))


def comparison(pred,y,groups,base):
    return dict(**fusion.metrics(pred,y,groups),
        recovered_FN=int((pred&~base&y).sum()),lost_TP=int((~pred&base&y).sum()),
        new_FP=int((pred&~base&~y).sum()),removed_FP=int((~pred&base&~y).sum()))


def self_test():
    y=np.array([1,1,1,1,0,0,0,0],bool)
    m={k:np.array([2.,-.2,-3.,.2,2.,-.2,-3.,.2]) for k in FAMILIES+PRE}
    m['ACF']=np.array([2,2,4,0,2,-1,-1,-1.],float)
    r,j=build_gates(m)
    v=m['Overall']>0
    assert all(not (x&v).any() for x in r.values())
    assert all(not (x&~v).any() for x in j.values())
    assert np.array_equal(predict(m,'none','none'),v)
    p=predict(m,'ACF>3','near 0.5 & A<=0')
    assert np.array_equal(p,[True,False,True,False,True,False,False,False])
    g=np.array(['d1']*2+['d2']*2+['b1']*2+['b2']*2)
    winner=select(m,y,g,'both',.25)
    q=predict(m,winner['recovery'],winner['rejection'])
    assert np.isclose(q[y].mean(),winner['inner_PD'])
    assert np.isclose(q[~y].mean(),winner['inner_PFA'])
    assert winner['inner_feasible'] and q[~y].sum()<=1
    print('Numerical checks (gate signs, unchanged V1, paired counts, selection): PASS')


def main():
    start=time.perf_counter(); self_test()
    if '--self-test' in sys.argv: return
    ref=audit.REF/'outer_decisions.csv'; rules=audit.REF/'outer_selected_rules.csv'
    if not rules.exists(): rules=audit.LIVE/'outer_selected_rules.csv'
    training=ROOT/'data/training_features.csv'
    mitigation=audit.MIT/'scores.csv'; old=audit.OUT/'per_clip_margins.csv'
    archives=[ROOT/'results'/p for p in ('autocorrelation_optimization/autocorrelation_scores.npz',
        'harmonic_optimization/harmonic_scores.npz','temporal_optimization/temporal_scores.npz')]
    inputs=[ref,rules,training,mitigation,old,*archives]
    before={p:audit.digest(p) for p in inputs}
    d=pd.read_csv(ref); choices=pd.read_csv(rules)
    require(d.filename.is_unique and len(d)==3844 and d.label.value_counts().to_dict()=={'drone':3144,'background':700},'Unexpected reference')
    train=pd.read_csv(training); audit.align(d,train,audit.KEYS[:3])
    if 'partition' in train: require(set(train.partition)=={'train'},'Not training only')
    fold=d.outer_fold.to_numpy(int); y=d.label.eq('drone').to_numpy(); groups=d.group.to_numpy()
    require(d.groupby('group').outer_fold.nunique().eq(1).all() and set(fold)==set(range(1,6)),'Group leakage or fold mismatch')
    require([d.loc[fold==f,'group'].nunique() for f in range(1,6)]==[5,7,7,7,4],'Unexpected folds')
    require(d.loc[y,'cohort'].value_counts().to_dict()==fusion.EXPECTED,'Fixed cohorts differ')
    base=audit.binary(d.Overall)
    require(((base&y).sum(),(~base&y).sum(),(base&~y).sum(),(~base&~y).sum())==(2989,155,30,670),'V1 confusion mismatch')
    requested=set()
    for text in choices.loc[choices.detector.isin(FAMILIES),'rule']: requested.update(audit.parse_rule(text)[1])
    ids=d.filename.map(fusion.basename).tolist(); raw={}
    require(len(set(ids))==len(ids),'Duplicate basenames')
    for folder,prefixes in [('autocorrelation_optimization',('wave ',)),('harmonic_optimization',('mean8 ',)),('temporal_optimization',('hard_','median '))]:
        names=sorted(n for n in requested if n.startswith(prefixes))
        if names: raw.update(fusion.read_archive(ROOT/'results'/folder,ids,names))
    require(set(raw)==requested,'Missing raw scores')
    pp=audit.align(d,pd.read_csv(mitigation)); prep={k:pp[k].to_numpy(float) for k in PRE}
    previous=audit.align(d,pd.read_csv(old)); reconstructed=audit.reconstruct(d,choices,raw)
    for k in FAMILIES:
        require(np.allclose(reconstructed[k+'_scaled_margin'],previous[k+'_scaled_margin'],rtol=1e-9,atol=1e-9),'Prior margin regression failed')
    print('Frozen V1, source groups, previous margins and raw archives: PASS')
    modes=['boundary','recovery','rejection','both']
    # Three calibration budgets, fixed before running. Main comparison is both @ 4%.
    specs=[(mode,limit) for mode,limit in product(modes,LIMITS)]
    names=[f'{mode} @ {limit:.1%}' for mode,limit in specs]
    decisions={'V1 frozen':base.copy(),**{k:np.zeros(len(d),bool) for k in names}}
    records=[]; allidx=np.arange(len(d))
    for f in range(1,6):
        tr=allidx[fold!=f]; te=allidx[fold==f]
        inner={k:np.full(len(d),np.nan) for k in FAMILIES+PRE}
        for itr,ite in fusion.make_inner(tr,y,groups,700+f):
            require(not set(groups[itr])&set(groups[ite]),'Inner group overlap')
            result=fit_margins(raw,prep,y,itr,ite,choices,f)
            for k,val in result.items(): inner[k][ite]=val
        inner={k:val[tr] for k,val in inner.items()}
        require(all(np.isfinite(v).all() for v in inner.values()),'Missing inner prediction')
        outer=fit_margins(raw,prep,y,tr,te,choices,f)
        for k in FAMILIES:
            require(np.allclose(outer[k],previous[k+'_scaled_margin'].to_numpy()[te],rtol=1e-9,atol=1e-9),'Outer reconstruction mismatch')
        for k in PRE:
            require(np.allclose(outer[k],previous[k+' @ 4%_scaled_margin'].to_numpy()[te],rtol=1e-9,atol=1e-9),'Preprocessing margin mismatch')
        require(np.array_equal(outer['Overall']>0,base[te]),'Frozen decisions differ')
        for (mode,limit),name in zip(specs,names):
            winner=select(inner,y[tr],groups[tr],mode,limit)
            pred=predict(outer,winner['recovery'],winner['rejection'])
            decisions[name][te]=pred
            records.append(dict(outer_fold=f,detector=name,**winner,**{'held_'+k:v for k,v in comparison(pred,y[te],groups[te],base[te]).items()}))
        print(f'Outer fold {f}/5 complete')
    rows=[dict(detector=k,**comparison(p,y,groups,base)) for k,p in decisions.items()]
    summary=pd.DataFrame(rows); chosen=pd.DataFrame(records)
    summary['meets_pooled_5pct']=summary.PFA<=.05
    summary['BA']=(summary.PD+1-summary.PFA)/2
    for row in rows:
        require(row['TP']==2989+row['recovered_FN']-row['lost_TP'] and row['FP']==30+row['new_FP']-row['removed_FP'],'Count conservation failure')
    main_name='both @ 4.0%'; primary=decisions[main_name]
    OUT.mkdir(parents=True,exist_ok=True)
    summary.to_csv(OUT/'nested_summary.csv',index=False); chosen.to_csv(OUT/'outer_selected_gates.csv',index=False)
    saved=d[audit.KEYS+['cohort']].copy()
    for k,p in decisions.items(): saved[k]=p
    saved.to_csv(OUT/'outer_decisions.csv',index=False)
    saved.loc[primary!=base].assign(change=np.where(primary[primary!=base],'recovery','rejection')).to_csv(OUT/'primary_changed_clips.csv',index=False)
    saved.loc[y&~primary].to_csv(OUT/'primary_remaining_FN.csv',index=False)
    saved.loc[~y&primary].to_csv(OUT/'primary_remaining_FP.csv',index=False)
    gr=[]; cr=[]
    for name,p in decisions.items():
        for g in np.unique(groups):
            mask=groups==g; gr.append(dict(detector=name,group=g,label=d.label[mask].iloc[0],clips=int(mask.sum()),positive=int(p[mask].sum()),rate=p[mask].mean()))
        for co,total in fusion.EXPECTED.items():
            mask=d.cohort.eq(co).to_numpy(); cr.append(dict(detector=name,cohort=co,total=total,detected=int(p[mask].sum())))
    gr=pd.DataFrame(gr); cr=pd.DataFrame(cr)
    gr.to_csv(OUT/'group_rates.csv',index=False); cr.to_csv(OUT/'cohort_recovery.csv',index=False)
    print('\nNESTED DEVELOPMENT RESULTS — SAME OUTER FOLDS')
    print(summary.round(4).to_string(index=False))
    print('\nPRIMARY (prespecified): '+main_name)
    print(chosen[chosen.detector==main_name].round(4).to_string(index=False))
    print('\nPrimary positive rates by group (drone PD / background PFA):')
    print(gr[gr.detector.isin(['V1 frozen',main_name])].pivot(index='group',columns='detector',values='rate').round(4).to_string())
    # Plot 1: operating points. Budget is inner selection, not guaranteed outer PFA.
    fig,ax=plt.subplots(figsize=(11,6)); ax.axvline(5,color='k',ls='--')
    for mode in modes:
        sub=summary[summary.detector.str.startswith(mode+' @')]
        ax.plot(100*sub.PFA,100*sub.PD,'o-',label=mode)
        for row in sub.itertuples(): ax.annotate(row.detector.split('@ ')[1],(100*row.PFA,100*row.PD),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.scatter(100*summary.PFA.iloc[0],100*summary.PD.iloc[0],marker='*',s=220,label='V1 frozen')
    ax.set(xlabel='Actual outer PFA [%]',ylabel='Outer PD [%]',title='Conditional fusion — group-held-out development'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(14,7),layout='constrained'); p=summary.iloc[1:]; xx=np.arange(len(p))
    for ax,cols,title in zip(axes,[('recovered_FN','lost_TP'),('removed_FP','new_FP')],['Drone changes vs V1','Background changes vs V1']):
        ax.barh(xx-.18,p[cols[0]],height=.35,label=cols[0]); ax.barh(xx+.18,p[cols[1]],height=.35,label=cols[1]); ax.set_yticks(xx,p.detector); ax.invert_yaxis(); ax.set(title=title,xlabel='Clips'); ax.legend(); ax.grid(axis='x',alpha=.2)
    fig.savefig(OUT/'02_paired_changes.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(13,7),layout='constrained')
    for ax,label in zip(axes,['drone','background']):
        sub=gr[gr.label==label].pivot(index='detector',columns='group',values='rate').loc[['V1 frozen',main_name]]
        im=ax.imshow(sub,aspect='auto',vmin=0,vmax=1); ax.set_xticks(range(len(sub.columns)),[s.replace('drone_interval_','D').replace('background_block_','B') for s in sub.columns]); ax.set_yticks(range(2),sub.index); ax.set_title('PD by group' if label=='drone' else 'PFA by group')
        for i,k in product(range(2),range(len(sub.columns))): ax.text(k,i,f'{100*sub.iloc[i,k]:.0f}',ha='center',va='center',color='white' if sub.iloc[i,k]<.5 else 'black',fontsize=9)
        fig.colorbar(im,ax=ax)
    fig.savefig(OUT/'03_primary_group_rates.png',dpi=150)
    fig,ax=plt.subplots(figsize=(10,5)); p=cr[cr.detector.isin(['V1 frozen',main_name])].pivot(index='cohort',columns='detector',values='detected').reindex(fusion.EXPECTED); p.plot.bar(ax=ax,rot=0); ax.set(title='Original difficulty cohorts — primary vs V1',ylabel='Detected clips'); fig.tight_layout(); fig.savefig(OUT/'04_cohorts.png',dpi=150)
    require(all(audit.digest(p)==h for p,h in before.items()),'Input changed unexpectedly')
    (OUT/'experiment.json').write_text(json.dumps(dict(primary=main_name,limits=LIMITS,inputs={str(p.relative_to(ROOT)):h for p,h in before.items()},note='Adaptive training-development only; no deployable V2 fitted'),indent=2),encoding='utf-8')
    print(f'\nSaved to {OUT}; elapsed {time.perf_counter()-start:.2f} s')
    print('Input hashes unchanged. No validation/test/audio read. V1 unchanged. No deployment refit.')
    if '--no-show' not in sys.argv: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
