"""Training-only paired audit. Run: python compare_dsp_ml_residuals.py [--no-show]
No fitting, threshold selection, audio, validation or test access.
Requires saved training decisions and five raw feature archives/CSV.
"""
from pathlib import Path
import argparse
import hashlib
import json
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
KEYS = ['filename','label','group','outer_fold']
DSP = {'DSP V1':'Overall','DSP Recovery4':'recovery @ 4.0%',
       'DSP Both4':'both @ 4.0%','DSP Both5 exploratory':'both @ 5.0%'}
ML = {'ML baseline':'Baseline','ML compact':'Single2','ML single4':'Single4',
      'ML single5':'Single5','ML monotonic':'Bounded_mono4','ML fixed':'Fixed_fusion',
      'ML learned gate':'Learned_gate','ML flexible':'Any_experts4'}
EXPECTED = {'DSP V1':(2989,30),'DSP Recovery4':(3006,30),'DSP Both4':(3001,31),
            'DSP Both5 exploratory':(3012,26),'ML baseline':(2978,35),
            'ML compact':(2957,29),'ML single4':(2998,28),'ML single5':(2975,25),
            'ML monotonic':(3001,31),'ML fixed':(3010,29),'ML learned gate':(3004,34),
            'ML flexible':(3011,30)}
PRIMARY = ('DSP Recovery4','ML fixed')
SHORT = ['Mid persistence','Harmonic','High median PSD','Mid relative','Wave ACF']
FEATURES = ['hard_-120 1500-2500 N256 O75','mean8 p25 N2048 W160 T0 170-350',
            'median 4500-6500 N1024 O75','mid_relative_above500_all',
            'wave 80-1500 N2048 170-350 persist30']
CATS = ['Both correct','DSP only correct','ML only correct','Both wrong']

def req(ok,msg):
    if not ok: raise ValueError(msg)

def binary(s):
    v=s.astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    req(v.notna().all(),f'Invalid boolean values: {s.name}')
    return v.to_numpy(bool)

def aligned(d,s,keys=KEYS):
    req(s.filename.is_unique and d.filename.is_unique,'Duplicate filename')
    req(len(d)==len(s) and set(d.filename)==set(s.filename),'Filename sets differ')
    s=s.set_index('filename').loc[d.filename].reset_index()
    for k in keys: req(np.array_equal(d[k].to_numpy(),s[k].to_numpy()),f'Mismatch: {k}')
    return s

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def metrics(y,p,g):
    tp=int((y&p).sum()); fp=int((~y&p).sum()); pd_=tp/int(y.sum()); fa=fp/int((~y).sum())
    dr=[p[g==k].mean() for k in np.unique(g[y])]; bg=[p[g==k].mean() for k in np.unique(g[~y])]
    return dict(TP=tp,FN=int(y.sum())-tp,FP=fp,TN=int((~y).sum())-fp,PD=pd_,PFA=fa,
                BA=(pd_+1-fa)/2,macro_PD=float(np.mean(dr)),worst_PD=float(min(dr)),worst_PFA=float(max(bg)))

def categories(y,a,b):
    ca=a==y; cb=b==y
    return np.select([ca&cb,ca&~cb,~ca&cb],CATS[:3],default=CATS[3])

def compare(y,a,b,g):
    c=categories(y,a,b); out={}
    for mask,prefix in [(y,'drone'),(~y,'background')]:
        for k,name in zip(CATS,['both_correct','DSP_only_correct','ML_only_correct','both_wrong']):
            out[prefix+'_'+name]=int((mask&(c==k)).sum())
    for name,p in [('OR',a|b),('AND',a&b),('oracle',np.where(y,a|b,a&b))]:
        m=metrics(y,p,g)
        out.update({name+'_'+k:m[k] for k in ['PD','PFA','FN','FP']})
    out['OR_feasible']=out['OR_PFA']<=.05+1e-12
    out['AND_feasible']=out['AND_PFA']<=.05+1e-12
    req(out['OR_FN']==out['drone_both_wrong'] and out['AND_FP']==out['background_both_wrong'],'Set arithmetic failed')
    return out

def base(s): return str(s).replace('\\','/').rsplit('/',1)[-1]

def raw_archive(p,d,features):
    with np.load(p,allow_pickle=False) as a:
        names=list(a['feature'].astype(str)); ids=[base(x) for x in a['filename'].astype(str)]; x=a['scores']
    want=[base(x) for x in d.filename]
    req(len(set(ids))==len(ids)==len(want)==len(set(want)) and set(ids)==set(want),'Archive ID mismatch')
    req(len(set(names))==len(names),'Duplicate archive features')
    if x.shape==(len(ids),len(names)): pass
    elif x.shape==(len(names),len(ids)): x=x.T
    else: raise ValueError(f'Unexpected score shape: {p}')
    lookup={v:i for i,v in enumerate(ids)}; ix=[lookup[v] for v in want]
    return {f:x[ix,names.index(f)].astype(float) for f in features}

def load(root):
    paths={k:root/v for k,v in {
        'v1':'results/dsp_reference_v1/final_dsp_fusion/outer_decisions.csv',
        'dsp':'results/conditional_fusion/outer_decisions.csv',
        'ml':'results/ml_logistic_experts/outer_decisions.csv',
        'margin':'results/ml_logistic_experts/outer_margins.csv',
        'train':'data/training_features.csv',
        'acf':'results/autocorrelation_optimization/autocorrelation_scores.npz',
        'harmonic':'results/harmonic_optimization/harmonic_scores.npz',
        'temporal':'results/temporal_optimization/temporal_scores.npz',
        'prep':'results/interference_mitigation/scores.csv'}.items()}
    hashes={k:digest(p) for k,p in paths.items()}
    d=pd.read_csv(paths['v1']); req(len(d)==3844 and d.filename.is_unique,'Training count/ID mismatch')
    req(d.label.value_counts().to_dict()=={'drone':3144,'background':700},'Unexpected labels/counts')
    req(d.group.nunique()==30 and set(d.outer_fold)==set(range(1,6)),'Unexpected folds/groups')
    req(d.groupby('group').outer_fold.nunique().eq(1).all() and d.groupby('group').label.nunique().eq(1).all(),'Invalid source groups')
    tr=aligned(d,pd.read_csv(paths['train']),KEYS[:3]);
    if 'partition' in tr: req(set(tr.partition)=={'train'},'Nontrain row')
    c=aligned(d,pd.read_csv(paths['dsp'])); ml=aligned(d,pd.read_csv(paths['ml'])); margin=aligned(d,pd.read_csv(paths['margin']))
    pred={'DSP V1':binary(d.Overall)}
    req(np.array_equal(pred['DSP V1'],binary(c['V1 frozen'])),'V1 parity failure')
    pred.update({k:binary(c[v]) for k,v in DSP.items() if k!='DSP V1'})
    pred.update({k:binary(ml[v]) for k,v in ML.items()})
    y=d.label.eq('drone').to_numpy(); g=d.group.to_numpy()
    for k,p in pred.items():
        m=metrics(y,p,g);req((m['TP'],m['FP'])==EXPECTED[k],f'Historical confusion mismatch: {k}, got {m["TP"]},{m["FP"]}')
    for k,v in ML.items():
        s=margin[v].to_numpy(float); req(np.isfinite(s).all() and np.array_equal(s>0,pred[k]),f'ML margin parity: {k}')
    raw={};raw.update(raw_archive(paths['acf'],d,[FEATURES[4]]));raw.update(raw_archive(paths['harmonic'],d,[FEATURES[1]]));raw.update(raw_archive(paths['temporal'],d,[FEATURES[0],FEATURES[2]]))
    raw[FEATURES[3]]=aligned(d,pd.read_csv(paths['prep']))[FEATURES[3]].to_numpy(float)
    x=np.column_stack([raw[f] for f in FEATURES]);req(np.isfinite(x).all(),'Nonfinite raw scores')
    print('Training IDs, group folds, historical counts and ML decision margins: PASS')
    return d,pred,x,margin,paths,hashes

def tables(d,pred,x,margin):
    y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();a,b=(pred[k] for k in PRIMARY);c=categories(y,a,b)
    met=pd.DataFrame([dict(model=k,**metrics(y,p,g)) for k,p in pred.items()])
    pairs=pd.DataFrame([dict(DSP=k,ML=l,**compare(y,pred[k],pred[l],g)) for k,l in product(DSP,ML)])
    gr=pd.DataFrame([dict(group=k,label=d.label[g==k].iloc[0],clips=int((g==k).sum()),**{v:int(((g==k)&(c==v)).sum()) for v in CATS}) for k in sorted(set(g))])
    allp=np.column_stack(list(pred.values()));dp=np.column_stack([pred[k] for k in DSP]);mp=np.column_stack([pred[k] for k in ML]);
    u=[]
    for name,z in [('DSP candidates',dp),('ML candidates',mp),('All candidates',allp)]:
        for rule,p in [('OR',z.any(axis=1)),('AND',z.all(axis=1)),('label-aware oracle',np.where(y,z.any(axis=1),z.all(axis=1)))]:
            u.append(dict(bank=name,rule=rule,**metrics(y,p,g)))
    union=pd.DataFrame(u)
    clips=d[KEYS+(['cohort'] if 'cohort' in d else [])].copy();clips['primary_category']=c
    for k,p in pred.items(): clips[k]=p
    clips['number_detectors_positive']=allp.sum(axis=1);clips['ML_fixed_margin']=margin['Fixed_fusion'].to_numpy(float)
    for i,k in enumerate(SHORT): clips[k]=x[:,i]
    # Class-specific ranks for descriptive comparison, not inference preprocessing.
    ranks=np.zeros_like(x,float)
    for mask in (y,~y): ranks[mask]=pd.DataFrame(x[mask]).rank(method='average',pct=True).to_numpy()*100
    profiles=[]
    for label,mask in [('drone',y),('background',~y)]:
        for v in CATS:
            ix=mask&(c==v); row=dict(label=label,category=v,clips=int(ix.sum()))
            for i,k in enumerate(SHORT): row[k]=float(np.median(ranks[ix,i])) if ix.any() else np.nan
            profiles.append(row)
    # Within-source-group contrasts remove group level shifts; only groups with both correct and both wrong.
    contrasts=[]
    for k in sorted(set(g)):
        ix=g==k;good=ix&(c==CATS[0]);bad=ix&(c==CATS[3]);
        if good.any() and bad.any():
            row=dict(group=k,label=d.label[ix].iloc[0],both_correct=int(good.sum()),both_wrong=int(bad.sum()))
            for i,f in enumerate(SHORT):row[f]=float(np.median(x[bad,i])-np.median(x[good,i]))
            contrasts.append(row)
    return dict(model_metrics=met,pairwise_overlap=pairs,primary_group_overlap=gr,diagnostic_unions=union,per_clip=clips,feature_rank_profiles=pd.DataFrame(profiles),within_group_raw_median_delta=pd.DataFrame(contrasts,columns=['group','label','both_correct','both_wrong']+SHORT))

def plots(t,out,show):
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/name,dpi=150)
        if not show:plt.close(fig)
    p=t['pairwise_overlap'];r=p[(p.DSP==PRIMARY[0])&(p.ML==PRIMARY[1])].iloc[0]
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for a,lab in zip(ax,['drone','background']):
        vals=[r[lab+'_'+k] for k in ['both_correct','DSP_only_correct','ML_only_correct','both_wrong']]
        bars=a.bar(CATS,vals);a.bar_label(bars,fmt='%d');a.tick_params(axis='x',rotation=20);a.set(title=lab.capitalize(),ylabel='Clips');a.margins(y=.15)
    fig.suptitle('Primary paired decisions: DSP Recovery4 vs ML fixed');save(fig,'01_primary_overlap.png')
    fig,ax=plt.subplots(figsize=(11,6));m=t['model_metrics'];ax.scatter(100*m.PFA,100*m.PD,label='Existing detectors')
    for _,v in m.iterrows():ax.annotate(v.model,(100*v.PFA,100*v.PD),fontsize=8,xytext=(4,3),textcoords='offset points')
    for rule in ['OR','AND','oracle']:
        ax.scatter(100*r[rule+'_PFA'],100*r[rule+'_PD'],marker='X' if rule=='oracle' else 's',s=75,label='Primary '+rule+(' (not deployable)' if rule=='oracle' else ''))
    ax.axvline(5,ls='--',color='black');ax.set(xlabel='PFA [%]',ylabel='PD [%]',title='Diagnostic decision combinations — no calibration');ax.grid(alpha=.2);ax.legend();save(fig,'02_operating_points.png')
    fig,axs=plt.subplots(2,1,figsize=(15,9))
    for ax,lab in zip(axs,['drone','background']):
        z=t['primary_group_overlap'];z=z[z.label==lab];pos=np.arange(len(z));bottom=np.zeros(len(z))
        for v in CATS[1:]:
            ax.bar(pos,z[v],bottom=bottom,label=v);bottom+=z[v].to_numpy()
        ax.set_xticks(pos,[k.replace('drone_interval_','D').replace('background_block_','B') for k in z.group]);ax.set(title=lab.capitalize()+' — errors and disagreements',ylabel='Clips');ax.legend()
    save(fig,'03_group_errors.png')
    fig,axs=plt.subplots(1,2,figsize=(13,5));q=t['feature_rank_profiles']
    for ax,lab in zip(axs,['drone','background']):
        z=q[q.label==lab];arr=z[SHORT].to_numpy(float);im=ax.imshow(arr,vmin=0,vmax=100,aspect='auto',cmap='viridis');ax.set_xticks(np.arange(len(SHORT)),SHORT,rotation=35,ha='right');ax.set_yticks(np.arange(len(z)),[f'{a} (n={b})' for a,b in zip(z.category,z.clips)]);ax.set_title(lab.capitalize())
        for i,j in product(range(arr.shape[0]),range(arr.shape[1])):ax.text(j,i,f'{arr[i,j]:.0f}' if np.isfinite(arr[i,j]) else '—',ha='center',va='center',color='white' if not np.isfinite(arr[i,j]) or arr[i,j]<55 else 'black')
        fig.colorbar(im,ax=ax,label='Median within-class percentile')
    fig.suptitle('Raw feature evidence by paired outcome (descriptive)');save(fig,'04_feature_profiles.png')
    # Exact shared-FN matrix, all DSP/ML pairs.
    fig,ax=plt.subplots(figsize=(12,5));z=p.pivot(index='DSP',columns='ML',values='drone_both_wrong').reindex(index=list(DSP),columns=list(ML));im=ax.imshow(z,aspect='auto',cmap='Blues');ax.set_xticks(range(len(z.columns)),z.columns,rotation=30,ha='right');ax.set_yticks(range(len(z.index)),z.index)
    for i,j in product(range(len(z.index)),range(len(z.columns))):ax.text(j,i,str(int(z.iloc[i,j])),ha='center',va='center',color='white' if z.iloc[i,j]>(z.to_numpy().min()+z.to_numpy().max())/2 else 'black')
    fig.colorbar(im,ax=ax,label='Shared missed drones');ax.set_title('Shared false negatives — same training clips');save(fig,'05_shared_FN_matrix.png')
    if show:plt.show()

def self_test():
    y=np.array([1,1,1,1,0,0,0,0],bool);a=np.array([1,1,0,0,0,0,1,1],bool);b=np.array([1,0,1,0,0,1,0,1],bool);g=np.array(['d']*4+['b']*4)
    r=compare(y,a,b,g);req(r['OR_FN']==1 and r['OR_FP']==3 and r['AND_FN']==3 and r['AND_FP']==1 and r['oracle_FN']==1 and r['oracle_FP']==1,'Truth table failed')
    d=pd.DataFrame(dict(filename=['a','b'],label=['drone','background'],group=['d','b'],outer_fold=[1,2]));req(aligned(d,d.iloc[::-1]).equals(d),'Alignment failed')
    try: aligned(d,d.assign(outer_fold=[2,1]));raise AssertionError('Mismatch accepted')
    except ValueError: pass
    print('Numerical checks (paired truth table, OR/AND/oracle, alignment): PASS')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--no-show',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--out',type=Path,default=ROOT/'results/dsp_ml_residual_analysis');args=ap.parse_args();self_test()
    if args.self_test:return
    d,pred,x,margin,paths,hashes=load(ROOT);t=tables(d,pred,x,margin)
    req(not args.out.exists(),f'Output already exists: {args.out}; use --out results/dsp_ml_residual_analysis_repeat')
    args.out.mkdir(parents=True)
    for name,z in t.items():z.to_csv(args.out/(name+'.csv'),index=False)
    clips=t['per_clip'];dr=clips.label.eq('drone');c=clips.primary_category
    clips[dr&c.eq('Both wrong')].to_csv(args.out/'primary_shared_FN.csv',index=False)
    clips[~dr&c.eq('Both wrong')].to_csv(args.out/'primary_shared_FP.csv',index=False)
    clips[c.isin(CATS[1:3])].to_csv(args.out/'primary_disagreements.csv',index=False)
    clips[dr&clips.number_detectors_positive.eq(0)].to_csv(args.out/'all_candidates_shared_FN.csv',index=False)
    clips[~dr&clips.number_detectors_positive.eq(len(pred))].to_csv(args.out/'all_candidates_shared_FP.csv',index=False)
    r=t['pairwise_overlap'];r=r[(r.DSP==PRIMARY[0])&(r.ML==PRIMARY[1])]
    print('\nSAVED DETECTOR METRICS\n',t['model_metrics'].round(4).to_string(index=False))
    print('\nPRIMARY PAIR — EXACT COUNTS AND COMBINATIONS\n',r.T.to_string(header=False))
    print('\nPRIMARY GROUP OVERLAP\n',t['primary_group_overlap'].to_string(index=False))
    print('\nALL CANDIDATE UNIONS — DESCRIPTIVE, ORACLE USES TRUE LABELS\n',t['diagnostic_unions'].round(4).to_string(index=False))
    print('\nFEATURE RANK PROFILES (class-specific percentile)\n',t['feature_rank_profiles'].round(1).to_string(index=False))
    print('\nWITHIN GROUP RAW MEDIAN DELTAS (both wrong minus both correct)\n',t['within_group_raw_median_delta'].round(4).to_string(index=False))
    plots(t,args.out,not args.no_show)
    req(all(digest(paths[k])==v for k,v in hashes.items()),'Input changed during audit')
    (args.out/'audit.json').write_text(json.dumps(dict(primary=PRIMARY,input_sha256=hashes,scope='training development; diagnostic only; no fitting or threshold changes'),indent=2),encoding='utf-8')
    print(f'\nSaved: {args.out}\nInputs unchanged. No fitting, audio, validation or test data accessed.')

if __name__=='__main__':main()
