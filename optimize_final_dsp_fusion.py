"""Training-only DSP fusion; run from acoustic-drone-dsp repository root.
Uses existing score archives, not audio or validation/test data.
"""
from pathlib import Path
from itertools import product
import re
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path('results')
OUT = ROOT / 'final_dsp_fusion'
LIMITS = (0.01, 0.025, 0.04, 0.05)
FAMILIES = ('ACF', 'Harmonic', 'Temporal', 'AH weighted', 'AH OR', 'AH AND', 'AHT weighted', 'AHT hybrid')
EXPECTED = {'A_none':489, 'B_few':1311, 'C_moderate':1324, 'D_most':20}

def basename(s):
    return str(s).replace('\\','/').rsplit('/',1)[-1]

def clean(s):
    return re.sub(r'\s*\(high\)\s*$', '', ' '.join(str(s).split()), flags=re.I).lower()

def textarray(a):
    return a.ndim == 1 and a.dtype.kind in 'OUS'

def as_text(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])

def read_archive(folder, ids, requested):
    """Find matrix, names and recording IDs by shape and content, not row order."""
    errors = []
    for path in sorted(folder.glob('*.npz')):
        try:
            with np.load(path, allow_pickle=True) as z: # own local score archives only
                arrays = {k:z[k] for k in z.files}
            names_candidates = [(k,as_text(a)) for k,a in arrays.items() if textarray(a)]
            id_candidates = [(k,a) for k,a in names_candidates if len(a)==len(ids)
                             and set(map(basename,a))==set(ids)]
            if not id_candidates:
                raise ValueError('no matching filename/ID vector')
            idkey, stored_ids = id_candidates[0]
            if len(set(map(basename,stored_ids))) != len(ids):
                raise ValueError('duplicate IDs')
            wanted = set(map(clean,requested))
            nc = [(k,a) for k,a in names_candidates if wanted <= set(map(clean,a))]
            if not nc:
                raise ValueError('requested feature names not found')
            for nk,names in nc:
                matrices=[]
                for mk,a in arrays.items():
                    if a.ndim != 2 or a.dtype.kind not in 'fiu': continue
                    if a.shape==(len(ids),len(names)): matrices.append((mk,a))
                    elif a.shape==(len(names),len(ids)): matrices.append((mk,a.T))
                if not matrices: continue
                matrices.sort(key=lambda t: (t[0].lower() not in ('scores','raw_scores','x','features','values'),t[0]))
                if len(matrices)>1 and not all(np.array_equal(matrices[0][1],m[1]) for m in matrices[1:]):
                    raise ValueError('ambiguous score matrices: '+str([m[0] for m in matrices]))
                mk,mat = matrices[0]
                index = {basename(v):i for i,v in enumerate(stored_ids)}
                rows = [index[v] for v in ids]
                keys = [clean(n) for n in names]
                out = {}
                for name in requested:
                    hits = [i for i,k in enumerate(keys) if k==clean(name)]
                    if len(hits)!=1: raise ValueError(f'ambiguous feature {name}')
                    out[name] = np.asarray(mat[rows,hits[0]],float)
                if not all(np.isfinite(v).all() for v in out.values()): raise ValueError('nonfinite scores')
                print(f'Archive verified: {path} ({idkey}, {nk}, {mk})')
                return out
            raise ValueError('matching score matrix not found')
        except Exception as exc:
            errors.append(f'{path.name}: {exc}')
    raise RuntimeError(f'Cannot verify score archive in {folder}: '+ '; '.join(errors))

def get_col(cols, names):
    return next((n for n in names if n in cols),None)

def read_folds(full):
    """Use saved fold IDs; never silently replace the established outer split."""
    folders = [ROOT / x for x in ('autocorrelation_optimization','harmonic_optimization','temporal_optimization','multiband_fusion','spectral_dynamics')]
    found=[]
    id_to_group = dict(zip(full.id,full.group))
    for folder in folders:
        for path in sorted(folder.glob('*.csv')):
            cols = pd.read_csv(path,nrows=0).columns
            fc=get_col(cols,('outer_fold','outer_fold_id','fold','fold_id','outer'))
            gc=get_col(cols,('group','source_group','recording_group'))
            ic=get_col(cols,('filename','id','file','clip_id','audio_path'))
            if fc is None or (gc is None and ic is None): continue
            d=pd.read_csv(path,usecols=list(dict.fromkeys([fc,gc or ic])))
            if gc is None: d['g']=d[ic].map(basename).map(id_to_group)
            else: d['g']=d[gc].astype(str)
            d=d.dropna(subset=['g',fc])
            if set(d.g)!=set(full.group): continue
            try: f=pd.to_numeric(d[fc],errors='raise').astype(int)
            except (ValueError,TypeError): continue
            if set(f)==set(range(5)): f=f+1
            if set(f)!=set(range(1,6)): continue
            d['f']=f
            if (d.groupby('g').f.nunique()!=1).any(): continue
            mapping=d.groupby('g').f.first().to_dict()
            found.append((path,mapping))
    if not found: raise RuntimeError('No complete saved outer fold assignment CSV located. Do not generate new folds; inspect previous output CSV headers.')
    path,mapping=found[0]
    if any(m!=mapping for _,m in found): raise RuntimeError('Conflicting saved outer fold maps: '+str([str(p) for p,_ in found]))
    folds=full.group.map(mapping).to_numpy(int)
    expected=[5,7,7,7,4]
    actual=[full.loc[folds==f,'group'].nunique() for f in range(1,6)]
    if actual!=expected: raise RuntimeError(f'Outer group counts {actual} differ from prior run {expected}')
    print('Outer folds verified:',path,actual)
    return folds

def read_cohorts(full):
    for folder in (ROOT/'dsp_failure_analysis', ROOT/'harmonic_optimization', ROOT/'multiband_fusion'):
        for path in sorted(folder.glob('*.csv')):
            cols=pd.read_csv(path,nrows=0).columns
            cc=get_col(cols,('cohort','difficulty_cohort','fixed_cohort','difficulty'))
            ic=get_col(cols,('filename','id','file','clip_id','audio_path'))
            if cc is None or ic is None: continue
            d=pd.read_csv(path,usecols=[cc,ic]); d['id']=d[ic].map(basename)
            d=d[d[cc].isin(EXPECTED)][['id',cc]].drop_duplicates()
            if d.id.duplicated().any(): continue
            if d[cc].value_counts().to_dict()!=EXPECTED: continue
            if set(d.id)!=set(full.loc[full.label=='drone','id']): continue
            print('Fixed difficulty cohorts verified:',path)
            return full.id.map(d.set_index('id')[cc]).fillna('background').to_numpy()
    raise RuntimeError('Could not locate verified 489/1311/1324/20 cohort CSV.')

def calibrate(score, y, limit):
    bg=np.sort(score[~y])[::-1]
    if len(bg)==0: raise ValueError('No calibration background')
    k=int(np.floor(limit*len(bg)+1e-10))
    return bg[min(k,len(bg)-1)] # strict > handles tied values conservatively

def scale_fit(X):
    center=np.median(X,axis=0)
    q=np.quantile(X,[.25,.75],axis=0)
    scale=q[1]-q[0]
    scale=np.where(scale>1e-12,scale,np.std(X,axis=0))
    return center,np.where(scale>1e-12,scale,1.)

def make_inner(indices,y,groups,seed):
    """Deterministic class-balanced group folds, four folds per outer split."""
    rng=np.random.default_rng(seed); splits=[[] for _ in range(4)]
    for label in (False,True):
        members=[g for g in np.unique(groups[indices]) if y[indices[groups[indices]==g][0]]==label]
        if len(members)<4: raise ValueError('Too few groups for four inner folds')
        rng.shuffle(members)
        members.sort(key=lambda g:-np.sum(groups[indices]==g))
        counts=np.zeros(4,int)
        for g in members:
            f=int(np.argmin(counts)); part=indices[groups[indices]==g]
            splits[f].extend(part.tolist()); counts[f]+=len(part)
    return [(np.setdiff1d(indices,np.array(v,int)),np.array(v,int)) for v in splits]

def metrics(pred,y,g):
    pos=y; neg=~y
    rates=[pred[g==k].mean() for k in np.unique(g[pos])]
    pd_=pred[pos].mean(); pfa=pred[neg].mean()
    return dict(PD=pd_,PFA=pfa,macro_PD=float(np.mean(rates)),worst_PD=float(np.min(rates)),TP=int(pred[pos].sum()),FP=int(pred[neg].sum()))

def rule_score(Z,rule):
    fam,ids,w=rule
    x=Z[:,ids]
    if fam=='AH OR': return np.max(x,axis=1)
    if fam=='AH AND': return np.min(x,axis=1)
    if fam=='AHT hybrid': return np.maximum(x[:,:2]@np.array(w[:2]),x[:,2]+w[2])
    return x@np.array(w)

def make_rules(A,H,T):
    rules=[]
    for fam,seq in [('ACF',A),('Harmonic',H),('Temporal',T)]:
        rules.extend((fam,(i,),(1.,)) for i in seq)
    for a,h in product(A,H):
        rules.extend(('AH weighted',(a,h),(w,1-w)) for w in (.25,.5,.75))
        rules.extend((fam,(a,h),()) for fam in ('AH OR','AH AND'))
    for a,h,t in product(A,H,T):
        rules.extend(('AHT weighted',(a,h,t),w) for w in ((1/3,1/3,1/3),(.5,.25,.25),(.25,.5,.25),(.4,.4,.2)))
        rules.extend(('AHT hybrid',(a,h,t),(.5,.5,offset)) for offset in (-1.,0.))
    return rules

def choose(records):
    feasible=[r for r in records if r['PFA']<=.05+1e-12]
    if feasible: return max(feasible,key=lambda r:(r['PD'],r['macro_PD'],-r['PFA'],-r['complexity']))
    return min(records,key=lambda r:(r['PFA'],-r['PD'],-r['macro_PD'],r['complexity']))

def evaluate_inner(X,y,g,indices,rules,seed):
    splits=make_inner(indices,y,g,seed)
    # Fit scaling separately inside every fold, including for all calibration scores.
    normalized=[]
    for tr,va in splits:
        c,s=scale_fit(X[tr]); normalized.append((tr,va,(X[tr]-c)/s,(X[va]-c)/s))
    records=[]
    for rid,rule in enumerate(rules):
        predictions=np.zeros((len(LIMITS),len(y)),bool)
        for tr,va,Ztr,Zva in normalized:
            st=rule_score(Ztr,rule); sv=rule_score(Zva,rule)
            for j,limit in enumerate(LIMITS): predictions[j,va]=sv>calibrate(st,y[tr],limit)
        for j,limit in enumerate(LIMITS):
            m=metrics(predictions[j,indices],y[indices],g[indices])
            records.append(dict(rule_id=rid,family=rule[0],limit=limit,complexity=len(rule[1]),**m))
    return records

def describe(rule,names):
    fam,ids,w=rule
    return fam+': '+ ' | '.join(names[i] for i in ids)+ (f' weights/offset={w}' if len(ids)>1 and w else '')

def fit_rule(X,y,train,rule,limit):
    c,s=scale_fit(X[train]); st=rule_score((X[train]-c)/s,rule)
    return c,s,calibrate(st,y[train],limit)

def self_test():
    s=np.array([9.,8.,8.,5.,4.,3.,2.,1.,0.,-1.]); y=np.zeros(10,bool)
    t=calibrate(s,y,.2); assert t==8 and (s>t).sum()==1
    assert (s>calibrate(s,y,0)).sum()==0
    X=np.array([[1.,2.,3.],[2.,2.,1.],[3.,2.,0.]])
    c,sc=scale_fit(X); assert np.isfinite((X-c)/sc).all()
    assert np.allclose(rule_score(X,('AH OR',(0,1),())),[2,2,3])
    assert np.allclose(rule_score(X,('AH AND',(0,1),())),[1,2,2])
    assert np.allclose(rule_score(X,('AH weighted',(0,1),(.5,.5))),[1.5,2,2.5])
    assert np.allclose(rule_score(X,('AHT hybrid',(0,1,2),(.5,.5,-1))),[2,2,2.5])
    print('Numerical checks (strict calibration, ties, normalization, fusion): PASS')

def main():
    start=time.perf_counter(); self_test()
    full=pd.read_csv('data/training_features.csv')
    full['id']=full.filename.map(basename)
    assert len(full)==3844 and full.id.is_unique and full.group.nunique()==30
    assert full.label.value_counts().to_dict()=={'drone':3144,'background':700}
    assert full.groupby('group').label.nunique().max()==1
    if 'partition' in full: assert set(full.partition)=={'train'}
    ids=full.id.tolist(); y=full.label.eq('drone').to_numpy(); groups=full.group.to_numpy()
    folds=read_folds(full); cohorts=read_cohorts(full)
    A_names=['wave 80-6500 N2048 170-350 persist30','wave 80-1500 N1024 170-350 persist50','wave 80-1500 N2048 170-350 persist30','wave 80-1500 N1024 170-350 persist30']
    H_names=['mean8 p25 N2048 W160 T0 170-350','mean8 p25 N2048 W160 T2 170-350']
    T_names=['hard_-120 1500-2500 N256 O75','hard_-115 1500-2500 N1024 O0','hard_-120 1500-2500 N512 O75','hard_-115 1500-2500 N1024 O75','median 4500-6500 N1024 O75']
    raw={}
    for folder,ns in [('autocorrelation_optimization',A_names),('harmonic_optimization',H_names),('temporal_optimization',T_names)]:
        raw.update(read_archive(ROOT/folder,ids,ns))
    names=list(raw); X=np.column_stack(list(raw.values()))
    # Ranges of ACF and hard persistence; detect accidental sign reversal or wrong archive.
    for i,n in enumerate(names):
        if 'persist' in n or n.startswith('hard_'):
            assert np.min(X[:,i])>=-1e-8 and np.max(X[:,i])<=1+1e-8,n
    A=tuple(range(len(A_names))); H=tuple(range(len(A_names),len(A_names)+len(H_names))); T=tuple(range(H[-1]+1,len(names)))
    rules=make_rules(A,H,T); n=len(y); allidx=np.arange(n)
    families=FAMILIES+('Overall',)
    print(f'{len(names)} raw scores; {len(rules)} structures x {len(LIMITS)} limits; 5 outer / 4 inner folds')
    decisions={f:np.zeros(n,bool) for f in families}; choices=[]
    for f in range(1,6):
        tr=allidx[folds!=f]; te=allidx[folds==f]
        assert not set(groups[tr]) & set(groups[te])
        assert set(y[te])=={False,True}
        records=evaluate_inner(X,y,groups,tr,rules,100+f)
        for fam in families:
            winner=choose([r for r in records if fam=='Overall' or r['family']==fam]); rule=rules[winner['rule_id']]
            c,s,cut=fit_rule(X,y,tr,rule,winner['limit'])
            pred=rule_score((X[te]-c)/s,rule)>cut; decisions[fam][te]=pred
            m=metrics(pred,y[te],groups[te]); choices.append(dict(outer_fold=f,detector=fam,rule=describe(rule,names),calibration_limit=winner['limit'],inner_PD=winner['PD'],inner_PFA=winner['PFA'],inner_feasible=winner['PFA']<=.05,threshold=cut,**{'held_'+k:v for k,v in m.items()}))
        print(f'Outer fold {f}/5 complete')
    OUT.mkdir(parents=True,exist_ok=True)
    ch=pd.DataFrame(choices); ch.to_csv(OUT/'outer_selected_rules.csv',index=False)
    # Diagnostic OR/AND of independently calibrated outer decisions; no shared calibration.
    decisions['ACF + H naive OR']=decisions['ACF']|decisions['Harmonic']
    decisions['ACF + H naive AND']=decisions['ACF']&decisions['Harmonic']
    base=decisions['ACF']; rows=[]; cohort_rows=[]; group_rows=[]
    for fam,p in decisions.items():
        row=dict(detector=fam,**metrics(p,y,groups),recovered_A=int(p[cohorts=='A_none'].sum()),gained_vs_ACF=int((p&~base&y).sum()),lost_vs_ACF=int((~p&base&y).sum()),new_FP_vs_ACF=int((p&~base&~y).sum()),removed_FP_vs_ACF=int((~p&base&~y).sum()))
        rows.append(row)
        for co,total in EXPECTED.items(): cohort_rows.append(dict(detector=fam,cohort=co,detected=int(p[cohorts==co].sum()),total=total))
        for g in np.unique(groups):
            mask=groups==g; group_rows.append(dict(detector=fam,group=g,label=full.loc[mask,'label'].iloc[0],rate=p[mask].mean(),clips=int(mask.sum())))
    summary=pd.DataFrame(rows); cr=pd.DataFrame(cohort_rows); gr=pd.DataFrame(group_rows)
    summary.to_csv(OUT/'nested_summary.csv',index=False); cr.to_csv(OUT/'cohort_recovery.csv',index=False); gr.to_csv(OUT/'group_rates.csv',index=False)
    saved=full[['filename','label','group']].copy(); saved['outer_fold']=folds; saved['cohort']=cohorts
    for fam,p in decisions.items(): saved[fam]=p
    saved.to_csv(OUT/'outer_decisions.csv',index=False)
    saved[y&~decisions['Overall']].to_csv(OUT/'overall_missed_drones.csv',index=False)
    saved[~y&decisions['Overall']].to_csv(OUT/'overall_false_positives.csv',index=False)
    print('\nNESTED HELD-OUT RESULTS (common outer folds; new inner split/criterion)')
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nOVERALL SELECTION BY FOLD'); print(ch[ch.detector=='Overall'].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    # Provisional refit candidates: train only, no validation/test access.
    records=evaluate_inner(X,y,groups,allidx,rules,200)
    configs={}
    for fam in families:
        winner=choose([r for r in records if fam=='Overall' or r['family']==fam]); rule=rules[winner['rule_id']]
        c,s,cut=fit_rule(X,y,allidx,rule,winner['limit']); _,ix,w=rule
        configs[fam]=dict(rule=describe(rule,names),family=rule[0],features=[names[i] for i in ix],weights_or_offset=list(w),center=c[list(ix)].tolist(),scale=s[list(ix)].tolist(),threshold=float(cut),calibration_limit=winner['limit'],cv_PD=winner['PD'],cv_PFA=winner['PFA'],cv_macro_PD=winner['macro_PD'],decision='score > threshold')
    (OUT/'provisional_refits.json').write_text(json.dumps(configs,indent=2),encoding='utf-8')
    print('\nPROVISIONAL FULL-TRAINING REFIT (not independent)')
    for fam,c in configs.items(): print(f'{fam:15s} CV PD={c["cv_PD"]:.4f} PFA={c["cv_PFA"]:.4f} macro={c["cv_macro_PD"]:.4f} | {c["rule"]}')
    # 1: operating points (all points actual pooled outer estimates).
    fig,ax=plt.subplots(figsize=(11,6)); ax.axvline(5,ls='--',color='k',label='5% target')
    for r in rows:
        ax.scatter(100*r['PFA'],100*r['PD'],s=65,label=r['detector']); ax.annotate(r['detector'],(100*r['PFA'],100*r['PD']),xytext=(5,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Actual held-out PFA [%]',ylabel='Held-out PD [%]',title='Calibrated fusion vs individual detectors'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/'operating_points.png',dpi=150)
    # 2: fixed-cohort recovery (absolute count and fraction).
    mat=cr.pivot(index='detector',columns='cohort',values='detected').reindex(index=list(decisions),columns=list(EXPECTED))
    counts=mat.to_numpy(); fractions=counts/np.array(list(EXPECTED.values()))
    fig,ax=plt.subplots(figsize=(10,7)); im=ax.imshow(fractions,vmin=0,vmax=1,aspect='auto'); ax.set_xticks(range(4),list(EXPECTED)); ax.set_yticks(range(len(decisions)),list(decisions)); ax.set_title('Original difficulty cohorts — recovered clips')
    for i,j in product(range(len(decisions)),range(4)): ax.text(j,i,f'{counts[i,j]}/{list(EXPECTED.values())[j]}',ha='center',va='center',color='white' if fractions[i,j]<.55 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,label='Detection fraction'); fig.tight_layout(); fig.savefig(OUT/'cohorts.png',dpi=150)
    # 3: group-level detection and false positives.
    fig,axes=plt.subplots(2,1,figsize=(15,10),layout='constrained')
    for ax,label,title in zip(axes,('drone','background'),('Drone group PD [%]','Background group PFA [%]')):
        m=gr[gr.label==label].pivot(index='detector',columns='group',values='rate').reindex(list(decisions)); a=m.to_numpy(); im=ax.imshow(a,aspect='auto',vmin=0,vmax=1); ax.set_xticks(range(a.shape[1]),[g.replace('drone_interval_','D').replace('background_block_','B') for g in m.columns],rotation=35); ax.set_yticks(range(a.shape[0]),m.index); ax.set_title(title)
        for i,j in product(range(a.shape[0]),range(a.shape[1])): ax.text(j,i,f'{100*a[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if a[i,j]<.55 else 'black')
        fig.colorbar(im,ax=ax)
    fig.savefig(OUT/'group_rates.png',dpi=150)
    # 4: separate clip decisions; filenames sorted within group, not a time axis.
    from matplotlib.colors import ListedColormap
    fig,axes=plt.subplots(2,1,figsize=(15,8),layout='constrained')
    for ax,label in zip(axes,('drone','background')):
        idx=full[full.label==label].sort_values(['group','filename']).index.to_numpy(); correct=np.array([decisions[f][idx]==y[idx] for f in decisions]); ax.imshow(correct,aspect='auto',interpolation='nearest',cmap=ListedColormap(['#bd4b3b','#22846d']),vmin=0,vmax=1); ax.set_yticks(range(len(decisions)),[f'{f} ({100*correct[i].mean():.1f}%)' for i,f in enumerate(decisions)]); gg=groups[idx]; starts=np.r_[0,np.flatnonzero(gg[1:]!=gg[:-1])+1]; ends=np.r_[starts[1:],len(idx)]; ax.set_xticks((starts+ends-1)/2,[g.replace('drone_interval_','D').replace('background_block_','B') for g in gg[starts]],rotation=35); [ax.axvline(k-.5,color='black',lw=.5) for k in starts]; ax.set_title(f'{label.capitalize()} decisions: green correct, red incorrect'); ax.set_xlabel('Recording groups; filenames sorted, not time')
    fig.savefig(OUT/'decision_maps.png',dpi=150)
    print(f'\nSaved to {OUT}; elapsed {time.perf_counter()-start:.2f} s')
    print('Training-development only. No validation/test audio or features read. Candidate shortlist informed by earlier training results.')
    plt.show()

if __name__=='__main__':
    main()
