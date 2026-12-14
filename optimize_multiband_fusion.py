"""Phase 5.4B: training-only nested group-aware DSP rule search.
Run from project root, alongside audit_dsp_features.py and optimize_frequency_bands.py.
python optimize_multiband_fusion.py [--no-show]
No audio processing, downloads, validation or test access.
"""
from pathlib import Path
from itertools import combinations
import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import audit_dsp_features as audit
import optimize_frequency_bands as bands

OUT = Path('results/multiband_fusion')
SCAN = Path('results/frequency_band_optimization')
COHORTS = ['A_none','B_few','C_moderate','D_most']
FEATURES = ['H','T_old','T_wide','T_low','R_low','R_alt','RMS']
BAND_NAMES = {'T_old':'median 5500-6500','T_wide':'median 4500-6500',
              'T_low':'median 1750-2000','R_low':'relative 1500-2500',
              'R_alt':'relative 1250-2250'}
LIMITS = np.array([.01,.025,.04,.05])
TARGET = .05


def require(ok, msg):
    if not ok: raise ValueError(msg)


def load():
    full, _, old, _ = bands.load()
    with np.load(SCAN/'band_scores.npz',allow_pickle=False) as archive:
        names = archive['candidate'].astype(str).tolist()
        ids = pd.Index(archive['filename'].astype(str))
        scores = archive['scores']
    require(ids.is_unique and len(ids)==len(full) and len(set(names))==len(names), 'Duplicate/missing band score IDs')
    loc = ids.get_indexer(full.filename)
    require((loc>=0).all() and scores.shape==(len(full),465) and np.isfinite(scores).all(), 'Invalid band score matrix')
    X = np.column_stack([full.harmonic_score if n=='H' else full.rms_dbfs if n=='RMS' else scores[loc,names.index(BAND_NAMES[n])] for n in FEATURES])
    for key,col in [('median 5500-6500','temporal_median_db'),('absolute 5500-6500','target_db'),('relative 5500-6500','ratio_db')]:
        np.testing.assert_allclose(scores[loc,names.index(key)],full[col],rtol=0,atol=1e-7)
    require(np.isfinite(X).all(), 'Nonfinite feature')
    return full,X,old


def make_rules():
    rules=[]
    def add(family, ids, values):
        names=[FEATURES[i] for i in ids]
        if family=='single': name=names[0]
        elif family=='weighted': name='W: '+ ' + '.join(f'{v:.3g}*{n}' for n,v in zip(names,values))
        else: name='OR: '+ ' | '.join(f'{n}({v:+.1f})' for n,v in zip(names,values))
        rules.append(dict(name=name,family=family,ids=tuple(ids),values=tuple(values)))
    for i in range(len(FEATURES)): add('single',(i,),(1.,))
    for ids in combinations(range(len(FEATURES)),2):
        for a in (.25,.5,.75): add('weighted',ids,(a,1-a))
        for bias in (-.5,0,.5): add('or',ids,(bias,-bias))
    for ids in combinations(range(len(FEATURES)),3):
        add('weighted',ids,(1/3,)*3)
        add('or',ids,(0.,)*3)
        for j in range(3):
            v=[.25]*3; v[j]=.5; add('weighted',ids,v)
            b=[0.]*3; b[j]=.5; add('or',ids,b)
    return rules

RULES=make_rules()
FAMILIES=np.array([r['family'] for r in RULES])
NAMES=[r['name'] for r in RULES]
FIXED={'RMS':'RMS','Original harmonic':'H','Original median':'T_old',
       'Original fusion 75/25':'W: 0.75*H + 0.25*T_old','Wide median':'T_wide',
       'Low relative':'R_low'}


def fit_scale(X,y):
    centre=np.median(X,axis=0)
    q=np.percentile(X,[25,75],axis=0)
    scale=q[1]-q[0]
    require(np.all(scale>1e-12),'Zero IQR in calibration features')
    z=(X-centre)/scale
    anchor=np.quantile(z[~y],.95,axis=0)
    return centre,scale,anchor


def rule_scores(X,params,rules=RULES):
    centre,scale,anchor=params
    z=(X-centre)/scale
    cols=[]
    for r in rules:
        ids=list(r['ids']); v=np.asarray(r['values'])
        if r['family']=='or':
            # Positive bias makes a branch more sensitive. Shared threshold
            # is calibrated on the MAX, not independently on each branch.
            s=np.max(z[:,ids]-anchor[ids]+v,axis=1)
        elif r['family']=='single': s=z[:,ids[0]]
        else: s=np.sum(z[:,ids]*v,axis=1)
        cols.append(s)
    return np.column_stack(cols)


def cutoffs(bg,limits=LIMITS):
    # Strict > cutoff. At most floor(limit * Nbg) calibration false alarms.
    # Equal scores at the cutoff are ALL rejected; no random tie-breaking.
    n=len(bg); require(n>0,'No calibration backgrounds')
    s=np.sort(bg,axis=0)
    k=np.floor(n*np.asarray(limits)+1e-10).astype(int)
    return s[n-1-k,:].T


def group_folds(y,groups,k,seed):
    rng=np.random.default_rng(seed)
    folds=[[] for _ in range(k)]
    for cls in (False,True):
        gs=np.unique(groups[y==cls]); require(len(gs)>=k,'Not enough groups for folds')
        gs=rng.permutation(gs)
        gs=sorted(gs,key=lambda g:-np.sum(groups==g))
        loads=np.zeros(k,int); counts=np.zeros(k,int)
        for g in gs:
            j=min(range(k),key=lambda j:(loads[j],counts[j],j))
            folds[j].append(g); loads[j]+=np.sum(groups==g); counts[j]+=1
    masks=[np.isin(groups,gs) for gs in folds]
    require(np.all(np.sum(masks,axis=0)==1),'Fold coverage error')
    require(all(y[m].any() and (~y[m]).any() for m in masks),'Fold missing class')
    return masks


def cv_search(X,y,groups,k,seed):
    # Candidate selection uses inner held-out predictions ONLY.
    # Each inner cutoff and scaling uses only the corresponding inner fit data.
    shape=(len(RULES),len(LIMITS))
    tp=np.zeros(shape,int); fp=np.zeros(shape,int); macro=np.zeros(shape,float)
    ng=0
    for held in group_folds(y,groups,k,seed):
        cal=~held; params=fit_scale(X[cal],y[cal])
        a=rule_scores(X[cal],params); b=rule_scores(X[held],params)
        thresholds=cutoffs(a[~y[cal]])
        pred=b[:,:,None]>thresholds[None,:,:]
        yy=y[held]; gg=groups[held]
        tp+=pred[yy].sum(0); fp+=pred[~yy].sum(0)
        for g in np.unique(gg[yy]):
            macro+=pred[gg==g].mean(0); ng+=1
    rows=[]
    for i,r in enumerate(RULES):
        for j,limit in enumerate(LIMITS):
            rows.append(dict(rule_index=i,rule=r['name'],family=r['family'],branches=len(r['ids']),
                             calibration_limit=float(limit),PD=tp[i,j]/y.sum(),PFA=fp[i,j]/(~y).sum(),macro_PD=macro[i,j]/ng))
    return pd.DataFrame(rows)


def choose(table, family=None, branches=None):
    t=table.copy()
    if family is not None: t=t[t.family==family]
    if branches is not None: t=t[t.branches==branches]
    feasible=t[t.PFA<=TARGET+1e-12]
    ok=len(feasible)>0
    if ok:
        ranked=feasible.sort_values(['macro_PD','PD','PFA','branches','rule_index','calibration_limit'],ascending=[False,False,True,True,True,True])
    else:
        ranked=t.sort_values(['PFA','macro_PD','PD','branches','rule_index'],ascending=[True,False,False,True,True])
    best=ranked.iloc[0].to_dict(); best['inner_feasible']=bool(ok)
    return best

SEARCHES={'Selected single':('single',None),'Selected weighted 2':('weighted',2),
          'Selected weighted 3':('weighted',3),'Selected OR 2':('or',2),
          'Selected OR 3':('or',3),'Selected overall':(None,None)}


def fit_one(X,y,rule_index,limit):
    params=fit_scale(X,y); r=RULES[rule_index]
    s=rule_scores(X,params,[r])[:,0]
    t=float(cutoffs(s[~y,None],[limit])[0,0])
    require(np.mean(s[~y]>t)<=limit+1e-12,'Calibration false alarm exceeded')
    return params,t,s


def evaluate_nested(X,y,groups):
    labels=list(FIXED)+list(SEARCHES)
    pred={n:np.zeros(len(y),bool) for n in labels}
    folds=np.full(len(y),-1,int); choices=[]; inner=[]
    for fold,held in enumerate(group_folds(y,groups,5,20261204),1):
        cal=~held; folds[held]=fold
        tab=cv_search(X[cal],y[cal],groups[cal],4,100+fold)
        inner.append(tab.assign(outer_fold=fold))
        selections={n:choose(tab,*spec) for n,spec in SEARCHES.items()}
        for n,r in FIXED.items():
            selections[n]=dict(rule_index=NAMES.index(r),rule=r,calibration_limit=.05,inner_feasible=None)
        for name,c in selections.items():
            i=int(c['rule_index']); lim=float(c['calibration_limit'])
            params,t,_=fit_one(X[cal],y[cal],i,lim)
            s=rule_scores(X[held],params,[RULES[i]])[:,0]
            pred[name][held]=s>t
            choices.append(dict(outer_fold=fold,detector=name,**c,threshold=t,
                                held_groups=';'.join(np.unique(groups[held])),
                                held_PD=float(np.mean(pred[name][held & y])),held_PFA=float(np.mean(pred[name][held & ~y]))))
        print(f'Outer fold {fold}/5 complete; held groups: {len(np.unique(groups[held]))}',flush=True)
    require((folds>0).all(),'Unassigned clip')
    return pred,folds,pd.DataFrame(choices),pd.concat(inner,ignore_index=True)


def diagnostics(full,y,groups,pred,old):
    cohort=full.cohort.to_numpy(); reference=old[:,4]; paired=pred['Original median']
    rows=[]; group_rows=[]; cohort_rows=[]
    for name,p in pred.items():
        m=audit.metrics(y,p)
        rates=[]; bg_rates=[]
        for g in np.unique(groups):
            mask=groups==g; label='drone' if y[mask][0] else 'background'; rate=float(p[mask].mean())
            (rates if label=='drone' else bg_rates).append(rate)
            group_rows.append(dict(detector=name,group=g,label=label,clips=int(mask.sum()),positive_rate=rate))
        rows.append(dict(detector=name,**m,macro_PD=np.mean(rates),macro_PFA=np.mean(bg_rates),worst_group_PD=np.min(rates),
                         recovered_A=int(np.sum(p & (cohort=='A_none'))),
                         gained_vs_paired_F5=int(np.sum(y & p & ~paired)),lost_vs_paired_F5=int(np.sum(y & ~p & paired)),
                         new_FP_vs_paired_F5=int(np.sum(~y & p & ~paired)),removed_FP_vs_paired_F5=int(np.sum(~y & ~p & paired)),
                         gained_vs_original_F5=int(np.sum(y & p & ~reference)),lost_vs_original_F5=int(np.sum(y & ~p & reference)),
                         new_FP_vs_original_F5=int(np.sum(~y & p & ~reference)),removed_FP_vs_original_F5=int(np.sum(~y & ~p & reference))))
        for c in COHORTS:
            mask=cohort==c; cohort_rows.append(dict(detector=name,cohort=c,clips=int(mask.sum()),detected=int(p[mask].sum()),PD=float(p[mask].mean())))
    return pd.DataFrame(rows),pd.DataFrame(group_rows),pd.DataFrame(cohort_rows)


def plots(full,pred,summary,group_table,cohort_table):
    labels=list(pred); y=full.label.to_numpy()=='drone'; groups=full.group.to_numpy()
    # Show the same outer-fold baseline and selected families at their actual PFA.
    fig,ax=plt.subplots(figsize=(11,7),layout='constrained')
    for i,r in summary.iterrows():
        ax.scatter(100*r.PFA,100*r.PD,marker='o' if r.detector.startswith('Selected') else 'x',s=65,label=r.detector)
    ax.axvline(5,color='black',linestyle=':'); ax.set(xlabel='Actual held-out PFA [%]',ylabel='Held-out PD [%]',title='Nested group-aware DSP comparison'); ax.grid(); ax.legend(fontsize=8,loc='best')
    fig.savefig(OUT/'01_nested_operating_points.png',dpi=150)
    display=['Original median','Original harmonic','Wide median','Low relative','Selected weighted 2','Selected weighted 3','Selected OR 2','Selected OR 3','Selected overall']
    fig,axes=plt.subplots(2,1,figsize=(17,9),layout='constrained')
    for ax,mask,title in zip(axes,[y,~y],['Drone decisions','Background decisions']):
        sub=full.loc[mask]; gg=sub.group.to_numpy(); starts=np.r_[0,np.flatnonzero(gg[1:]!=gg[:-1])+1,len(gg)]
        mat=np.array([pred[n][mask]==y[mask] for n in display])
        ax.imshow(mat,aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap=ListedColormap(['#b84b38','#278369']))
        for j in starts[1:-1]: ax.axvline(j-.5,color='black',lw=.6)
        ax.set_xticks((starts[:-1]+starts[1:]-1)/2,[g.replace('drone_interval_','D').replace('background_block_','B') for g in gg[starts[:-1]]],rotation=45)
        ax.set_yticks(range(len(display)),[f'{n} ({100*mat[i].mean():.1f}%)' for i,n in enumerate(display)])
        ax.set_title(title+' — green correct / red incorrect; sorted by filename within groups')
    fig.savefig(OUT/'02_class_decisions.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(15,7),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
    tab=cohort_table.pivot(index='detector',columns='cohort',values='PD').reindex(index=labels,columns=COHORTS)
    counts=cohort_table.pivot(index='detector',columns='cohort',values='detected').reindex(index=labels,columns=COHORTS)
    im=axes[0].imshow(tab,aspect='auto',vmin=0,vmax=1,cmap='viridis'); axes[0].set_xticks(range(4),COHORTS,rotation=20); axes[0].set_yticks(range(len(labels)),labels)
    for i in range(len(labels)):
        for j in range(4): axes[0].text(j,i,str(counts.iloc[i,j]),ha='center',va='center',color='black' if tab.iloc[i,j]>.6 else 'white',fontsize=9)
    axes[0].set_title('Fixed cohort recovery (counts; color = fraction)'); fig.colorbar(im,ax=axes[0])
    rr=summary.set_index('detector').loc[labels]; k=np.arange(len(labels))
    axes[1].barh(k-.18,rr.PD,height=.35,label='Clip PD'); axes[1].barh(k+.18,rr.macro_PD,height=.35,label='Macro group PD'); axes[1].set_yticks(k,labels); axes[1].invert_yaxis(); axes[1].set_xlim(0,1); axes[1].legend(); axes[1].set_title('Clip versus group performance')
    fig.savefig(OUT/'03_cohort_recovery.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(16,9),layout='constrained')
    for ax,cls in zip(axes,['drone','background']):
        t=group_table[group_table.label==cls].pivot(index='detector',columns='group',values='positive_rate').reindex(display)
        im=ax.imshow(t,aspect='auto',vmin=0,vmax=1,cmap='viridis'); ax.set_yticks(range(len(display)),display); ax.set_xticks(range(len(t.columns)),[g.replace('drone_interval_','D').replace('background_block_','B') for g in t.columns],rotation=40)
        for i in range(len(display)):
            for j in range(len(t.columns)): ax.text(j,i,f'{100*t.iloc[i,j]:.0f}',ha='center',va='center',color='black' if t.iloc[i,j]>.6 else 'white',fontsize=8)
        ax.set_title(cls+(' group PD [%]' if cls=='drone' else ' group PFA [%]')); fig.colorbar(im,ax=ax)
    fig.savefig(OUT/'04_group_rates.png',dpi=150)


def sanity():
    # Confirm joint OR equivalence and exact handling of calibration ties.
    bg=np.array([[0.],[1.],[1.],[1.],[2.]])
    assert cutoffs(bg,[.2])[0,0]==1 and np.sum(bg[:,0]>1)==1
    x=np.arange(35,dtype=float).reshape(5,7); params=(np.zeros(7),np.ones(7),np.arange(7,dtype=float))
    r=dict(family='or',ids=(0,1),values=(.5,-.5)); s=rule_scores(x,params,[r])[:,0]
    assert np.array_equal(s>5,(x[:,0]+.5>5)|(x[:,1]-1-.5>5))
    assert len(set(NAMES))==len(RULES)
    assert all(n in NAMES for n in FIXED.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--no-show',action='store_true'); args=parser.parse_args()
    start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); sanity()
    full,X,old=load(); y=full.label.to_numpy()=='drone'; groups=full.group.to_numpy()
    print(f'Input and original band regression: PASS; {len(y)} training clips; {len(np.unique(groups))} groups')
    print(f'{len(RULES)} rule structures x {len(LIMITS)} calibration limits; 5 outer / 4 inner folds')
    print('Fixed difficulty cohorts verified. No validation/test audio or features accessed.')
    pred,folds,choices,inner=evaluate_nested(X,y,groups)
    summary,gt,ct=diagnostics(full,y,groups,pred,old)
    summary.to_csv(OUT/'nested_metrics.csv',index=False); gt.to_csv(OUT/'group_rates.csv',index=False); ct.to_csv(OUT/'cohort_recovery.csv',index=False)
    choices.to_csv(OUT/'outer_fold_selections.csv',index=False); inner.to_csv(OUT/'inner_search_results.csv',index=False)
    dec=full[audit.META+['cohort']].copy(); dec['outer_fold']=folds; dec['historical_F5_positive']=old[:,4]
    for name,p in pred.items(): dec[name]=p
    dec.to_csv(OUT/'per_recording_decisions.csv',index=False)
    dec[y].to_csv(OUT/'drone_decisions.csv',index=False); dec[~y].to_csv(OUT/'background_decisions.csv',index=False)
    # Historical reference was leave-one-group-out, not the same outer folds.
    # Use it only as a fixed diagnostic cohort / gain-loss reference.
    cols=['detector','PD','PFA','macro_PD','worst_group_PD','recovered_A','gained_vs_paired_F5','lost_vs_paired_F5','new_FP_vs_paired_F5','removed_FP_vs_paired_F5']
    print('\nNESTED HELD-OUT RESULTS (same outer folds)\n'+summary[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nOUTER SELECTED RULES\n'+choices[choices.detector=='Selected overall'][['outer_fold','rule','calibration_limit','inner_feasible','PD','PFA','macro_PD','held_PD','held_PFA']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    # Provisional refit: perform an additional grouped selection across all training
    # groups; freeze candidate parameters for later validation, NOT a test result.
    tab=cv_search(X,y,groups,5,90210); tab.to_csv(OUT/'full_training_cv_search.csv',index=False)
    configs={}; refit=[]
    for name,spec in SEARCHES.items():
        c=choose(tab,*spec); i=int(c['rule_index']); lim=float(c['calibration_limit'])
        params,t,s=fit_one(X,y,i,lim); r=RULES[i]
        configs[name]=dict(rule=r['name'],family=r['family'],features=[FEATURES[j] for j in r['ids']],weights_or_biases=list(r['values']),
                           calibration_limit=lim,threshold=t,comparison='strictly_greater',feature_order=FEATURES,
                           centre=params[0].tolist(),scale=params[1].tolist(),background_anchor=params[2].tolist(),inner_feasible=c['inner_feasible'])
        refit.append(dict(detector=name,rule=r['name'],CV_PD=c['PD'],CV_PFA=c['PFA'],CV_macro_PD=c['macro_PD'],calibration_limit=lim,apparent_training_AUC=audit.roc(y,s)['auc']))
    with open(OUT/'provisional_refit_configs.json','w',encoding='utf-8') as f: json.dump(configs,f,indent=2,allow_nan=False)
    rt=pd.DataFrame(refit); rt.to_csv(OUT/'provisional_refit_metrics.csv',index=False)
    print('\nPROVISIONAL FULL-TRAINING REFIT (not independent)\n'+rt.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    plots(full,pred,summary,gt,ct)
    print(f'\nSaved to {OUT}; elapsed {time.perf_counter()-start:.2f} s')
    if not args.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
