"""Evaluate frozen DSP candidates on validation only. No fitting or test audio.
Run from the project root: python evaluate_frozen_dsp_validation.py
Optional: --no-show, --self-test. Requires the previous freeze/extraction scripts.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
import freeze_dsp_candidates as freeze
import optimize_conditional_fusion as conditional
import optimize_final_dsp_fusion as fusion
import investigate_residual_errors as audit
import extract_validation_features as extraction

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'results/dsp_validation_freeze/frozen_candidates.json'
FEATURES = ROOT / 'results/dsp_validation_features'
OUT = ROOT / 'results/dsp_validation_evaluation'
META = ['filename', 'label', 'group', 'partition']
NAMES = ['V1', 'Recovery4', 'Both4_primary', 'Both5_exploratory']
LIMIT = .05


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_inputs():
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    extraction.verify_hashes(cfg)
    require(list(cfg['candidates']) == NAMES, 'Unexpected candidate list')
    provenance = json.loads((FEATURES/'provenance.json').read_text(encoding='utf-8'))
    require(provenance['config_sha256'] == extraction.EXPECTED_HASH,
            'Extraction used a different freeze')
    require(provenance['partition'] == 'val' and provenance['clips'] == 823 and provenance['groups'] == 12,
            'Invalid validation provenance')
    require(provenance['revision'] == extraction.base.REVISION, 'Dataset revision mismatch')
    require(provenance['training_regression_clips'] == 30 and provenance['training_max_abs_error'] <= 1e-7,
            'Training audio regression not verified')
    files = {CONFIG: extraction.EXPECTED_HASH,
             ROOT/'data/manifest.csv': provenance['manifest_sha256'],
             ROOT/'data/itu/SHA256SUMS': provenance['checksums_sha256']}
    for key in ('validation_features.csv','validation_scores.npz'):
        files[FEATURES/key] = provenance['output_sha256'][key]
    for key,value in provenance['source_sha256'].items():
        files[ROOT/key] = value
    files[FEATURES/'provenance.json'] = extraction.digest(FEATURES/'provenance.json')
    files[CONFIG.parent/'training_diagnostics.csv'] = extraction.digest(CONFIG.parent/'training_diagnostics.csv')
    verify(files)
    manifest = extraction.manifest()
    expected = manifest.loc[manifest.partition.eq('val'), META].reset_index(drop=True)
    d = pd.read_csv(FEATURES/'validation_features.csv')
    require(d[META].equals(expected), 'Validation rows differ from manifest')
    raw_names = sorted({n for k in audit.FAMILIES for n in cfg['base'][k]['features']})
    names = raw_names + audit.CANDIDATES
    require(provenance['feature_names'] == names, 'Frozen feature name/order mismatch')
    require(list(d.columns) == META + names and d.filename.is_unique, 'Unexpected CSV schema')
    with np.load(FEATURES/'validation_scores.npz', allow_pickle=False) as z:
        require(z['filename'].tolist() == d.filename.tolist(), 'Archive row mismatch')
        require(z['feature'].tolist() == names, 'Archive column mismatch')
        x = z['scores'].astype(float)
    require(x.shape == (823,len(names)) and np.isfinite(x).all(), 'Bad archive values')
    require(np.allclose(x,d[names].to_numpy(float),rtol=1e-12,atol=1e-12), 'CSV/NPZ numerical mismatch')
    # Use NPZ float64 values, not rounded CSV representations, for decisions.
    raw = {n:x[:,i] for i,n in enumerate(raw_names)}
    prep = {n:x[:,names.index(n)] for n in audit.CANDIDATES}
    diag = pd.read_csv(CONFIG.parent/'training_diagnostics.csv')
    diag = diag[diag.split.eq('apparent_full_training')].set_index('candidate')
    require(set(diag.index)==set(NAMES) and diag.index.is_unique, 'Invalid training diagnostics')
    expected_train = [(3000,28),(3019,31),(3019,31),(3024,35)]
    require([(int(diag.loc[n,'TP']),int(diag.loc[n,'FP'])) for n in NAMES] == expected_train,
            'Training diagnostics differ from reported freeze')
    print('Config, source and extraction hashes; manifest and exact score alignment: PASS')
    return cfg,d,raw,prep,diag,files


def verify(files):
    for p,h in files.items():
        require(p.is_file() and extraction.digest(p)==h, f'Input changed or missing: {p}')


def auc(y,s):
    ranks=rankdata(s,method='average')
    n=int(y.sum()); b=int((~y).sum())
    return float((ranks[y].sum()-n*(n+1)/2)/(n*b))


def roc(y,s):
    order=np.argsort(-s,kind='stable'); ss=s[order]; yy=y[order]
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    tp=np.cumsum(yy)[ends]; fp=np.cumsum(~yy)[ends]
    return np.r_[0,fp/(~y).sum()],np.r_[0,tp/y.sum()]


def predict_all(cfg,raw,prep):
    idx=np.arange(len(next(iter(raw.values()))))
    m=freeze.margins(raw,prep,idx,cfg['base'])
    p={n:conditional.predict(m,cfg['candidates'][n]['recovery'],cfg['candidates'][n]['rejection']) for n in NAMES}
    require(np.array_equal(p['V1'],m['Overall']>0), 'V1 decision mismatch')
    require(np.array_equal(p['Recovery4'],p['Both4_primary']), 'Identical frozen candidates disagree')
    require(not (p['V1'] & ~p['Recovery4']).any(), 'Recovery-only rule removed a positive')
    return m,p


def summarize(d,p):
    y=d.label.eq('drone').to_numpy(); groups=d.group.to_numpy(); base=p['V1']
    rows=[]; gr=[]
    for n,v in p.items():
        r=conditional.comparison(v,y,groups,base)
        tp,fp=r['TP'],r['FP']; fn=int(y.sum())-tp; tn=int((~y).sum())-fp
        require(tp==int(base[y].sum())+r['recovered_FN']-r['lost_TP'], 'Paired drone mismatch')
        require(fp==int(base[~y].sum())+r['new_FP']-r['removed_FP'], 'Paired BG mismatch')
        rows.append(dict(candidate=n,**r,FN=fn,TN=tn,BA=(r['PD']+1-r['PFA'])/2,
                         accuracy=(tp+tn)/len(y),precision=tp/(tp+fp) if tp+fp else np.nan,
                         meets_PFA=fp<=int(np.floor(LIMIT*(~y).sum()+1e-10))))
        for g in sorted(set(groups)):
            mask=groups==g; positive=int(v[mask].sum()); label=d.loc[mask,'label'].iloc[0]
            gr.append(dict(candidate=n,group=g,label=label,clips=int(mask.sum()),positive=positive,
                           positive_rate=positive/mask.sum(),errors=int((v[mask]!=y[mask]).sum())))
    return pd.DataFrame(rows),pd.DataFrame(gr)


def select(summary):
    # Exact ordering from the frozen protocol. Recovery4 and Both4 are identical;
    # stable candidate order resolves their otherwise exact tie.
    s=summary.loc[summary.meets_PFA].copy()
    if s.empty: return None
    s['prefer_v1']=s.candidate.eq('V1')
    return s.sort_values(['PD','macro_PD','PFA','prefer_v1'],ascending=[False,False,True,False],kind='stable').iloc[0].candidate


def figures(d,m,p,summary,groups,diag,out,show=False):
    y=d.label.eq('drone').to_numpy(); unique=['V1','Recovery4','Both5_exploratory']
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for n in unique:
        r=summary.set_index('candidate').loc[n]
        ax[0].scatter(100*r.PFA,100*r.PD,s=75,label=n)
        t=diag.loc[n]; ax[0].plot([100*t.PFA,100*r.PFA],[100*t.PD,100*r.PD],':',alpha=.5)
        ax[0].scatter(100*t.PFA,100*t.PD,marker='x',s=55)
    ax[0].axvline(5,ls='--',color='black',label='5% PFA target')
    ax[0].set(xlabel='PFA [%]',ylabel='PD [%]',title='Frozen operating points (x=train, circle=validation)'); ax[0].legend(); ax[0].grid(alpha=.25)
    for k in audit.FAMILIES:
        xx,yy=roc(y,m[k]); ax[1].plot(100*xx,100*yy,label=f'{k}: AUC={auc(y,m[k]):.3f}')
    ax[1].axvline(5,ls='--',color='black'); ax[1].set(xlim=(0,20),ylim=(0,102),xlabel='PFA [%]',ylabel='PD [%]',title='Continuous-score ROC (descriptive; no tuning)'); ax[1].legend(); ax[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/'01_operating_points_roc.png',dpi=150)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for a,n in zip(axes,unique):
        r=summary.set_index('candidate').loc[n]; arr=np.array([[r.TP,r.FN],[r.FP,r.TN]],int)
        a.imshow(arr, cmap='Blues',vmin=0,vmax=int(y.sum()))
        for i in range(2):
            for j in range(2): a.text(j,i,str(arr[i,j]),ha='center',va='center',color='white' if arr[i,j]>y.sum()/2 else 'black',fontsize=15)
        a.set(xticks=[0,1],xticklabels=['Drone','BG'],yticks=[0,1],yticklabels=['Drone','BG'],xlabel='Predicted',ylabel='Actual',title=n)
    fig.tight_layout(); fig.savefig(out/'02_confusion_matrices.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for a,label in zip(axes,['drone','background']):
        q=groups[groups.label.eq(label)].pivot(index='group',columns='candidate',values='positive_rate')[unique]*100
        q.index=[s.replace('drone_interval_','D').replace('background_block_','B') for s in q.index]
        q.plot.bar(ax=a,rot=0); a.set(ylabel='PD [%]' if label=='drone' else 'PFA [%]',title=f'{label.title()} source groups',ylim=(0,105)); a.grid(axis='y',alpha=.2)
        if label=='background': a.axhline(5,ls='--',color='black')
    fig.tight_layout(); fig.savefig(out/'03_group_performance.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(12,6))
    for a,label in zip(axes,['drone','background']):
        idx=np.flatnonzero(d.label.eq(label)); idx=idx[np.argsort(d.group.to_numpy()[idx],kind='stable')]
        image=np.stack([p[n][idx]==y[idx] for n in unique]); a.imshow(image,aspect='auto',interpolation='nearest',cmap=plt.matplotlib.colors.ListedColormap(['#b84e42','#25836b']),vmin=0,vmax=1)
        a.set(yticks=np.arange(3),yticklabels=unique,xlabel='Clips ordered by source group',title=f'{label.title()} decisions (green correct; red incorrect)')
        g=d.group.to_numpy()[idx]
        for b in np.flatnonzero(g[1:]!=g[:-1])+0.5: a.axvline(b,color='black',lw=.5)
    fig.tight_layout(); fig.savefig(out/'04_class_decisions.png',dpi=150)
    if show: plt.show()
    else: plt.close('all')


def self_test():
    import tempfile
    conditional.self_test()
    # Test tied ROC scores, exact 5% PFA count rule and selection ties.
    assert auc(np.array([1,0,1,0],bool),np.ones(4))==.5
    assert auc(np.array([1,0],bool),np.array([2.,1.]))==1.
    x,y=roc(np.array([1,0],bool),np.array([2.,1.])); assert np.array_equal(x,[0,0,1]) and np.array_equal(y,[0,1,1])
    rng=np.random.default_rng(42); n=823; y=np.arange(n)<673
    d=pd.DataFrame({'filename':[f'{i}.wav' for i in range(n)],'label':np.where(y,'drone','background'),'group':np.where(y,np.char.add('D', (np.arange(n)%9).astype(str)),np.char.add('B',(np.arange(n)%3).astype(str))),'partition':'val'})
    raw={'a':rng.normal(size=n)+3*y,'h':rng.normal(size=n)+3*y,'t':rng.normal(size=n)+3*y}
    prep={k:rng.normal(size=n)+2*y for k in audit.CANDIDATES}
    f={k:dict(family=k,features=[v],weights_or_offset=[1.],center=[0.],scale=[1.],threshold=1.6,margin_scale=1.) for k,v in zip(audit.FAMILIES[:3],['a','h','t'])}
    f['Overall']=dict(family='AHT weighted',features=['a','h','t'],weights_or_offset=[.5,.25,.25],center=[0.]*3,scale=[1.]*3,threshold=1.6,margin_scale=1.)
    f.update({k:dict(threshold=1.6,margin_scale=1.) for k in prep})
    gate='Temporal>0 & mid_relative_above500_all>0'
    cfg=dict(base=f,candidates={n:dict(recovery=r,rejection=j) for n,r,j in zip(NAMES,['none',gate,gate,'near 2 & Temporal>0'],['none','none','none','near 0.25 & A,H<=0'])})
    m,p=predict_all(cfg,raw,prep); s,g=summarize(d,p)
    assert (s.TP+s.FN).eq(673).all() and (s.FP+s.TN).eq(150).all()
    t=s.copy(); t['meets_PFA']=False; assert select(t) is None
    t=s.copy(); t['meets_PFA']=True; t[['PD','macro_PD','PFA']]=.5; assert select(t)=='V1'
    b=np.zeros(n,bool); b[:673]=True; b[673:680]=True
    c=b.copy(); c[680]=True
    q,_=summarize(d,{'V1':b,'extra':c}); assert q.meets_PFA.tolist()==[True,False]
    with tempfile.TemporaryDirectory() as tmp:
        figures(d,m,p,s,g,s.set_index('candidate'),Path(tmp)); assert len(list(Path(tmp).glob('*.png')))==4
    print('Validation self-tests (frozen gates, AUC/ROC ties, counts, selection, four figures): PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--no-show',action='store_true'); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    start=time.perf_counter(); self_test()
    if args.self_test: return
    require(not OUT.exists(), f'{OUT} already exists; preserve the first evaluation.')
    cfg,d,raw,prep,diag,files=load_inputs(); m,p=predict_all(cfg,raw,prep)
    s,g=summarize(d,p); winner=select(s)
    for n in NAMES:
        for metric in ('PD','PFA'):
            s.loc[s.candidate.eq(n),'apparent_train_'+metric]=diag.loc[n,metric]
    s['PD_change_pp']=100*(s.PD-s.apparent_train_PD); s['PFA_change_pp']=100*(s.PFA-s.apparent_train_PFA)
    y=d.label.eq('drone').to_numpy()
    continuous=pd.DataFrame([dict(detector=k,AUC=auc(y,m[k]),**fusion.metrics(m[k]>0,y,d.group.to_numpy())) for k in audit.FAMILIES])
    decision=d[META].copy()
    for k,v in m.items(): decision[k+'_margin']=v
    for k,v in p.items(): decision[k]=v; decision[k+'_error']=v!=y
    verify(files); extraction.verify_hashes(cfg)
    OUT.mkdir(parents=True,exist_ok=False)
    s.to_csv(OUT/'validation_metrics.csv',index=False); g.to_csv(OUT/'group_metrics.csv',index=False)
    continuous.to_csv(OUT/'continuous_score_metrics.csv',index=False); decision.to_csv(OUT/'per_recording_decisions.csv',index=False)
    result=dict(config_sha256=extraction.EXPECTED_HASH,partition='val',selected_candidate=winner,
                selected_frozen_gate=None if winner is None else cfg['candidates'][winner],
                selection_protocol=cfg['validation_selection'], test_policy=cfg['test_policy'],
                selection_status='no candidate meets PFA target' if winner is None else 'validation-selected; test pending',
                note='Recovery4 and Both4_primary identical; stable order resolves exact duplicate tie. No tuning. Same campaign, unseen groups.',
                input_hashes={str(k.relative_to(ROOT)):v for k,v in files.items()})
    (OUT/'validation_selection.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('\nFROZEN VALIDATION RESULTS (673 drone / 150 background)')
    print(s[['candidate','PD','PFA','BA','TP','FN','FP','TN','macro_PD','worst_PD','meets_PFA','PD_change_pp','PFA_change_pp']].round(4).to_string(index=False))
    print('\nPAIRED CHANGES VS V1'); print(s[['candidate','recovered_FN','lost_TP','new_FP','removed_FP']].to_string(index=False))
    print('\nCONTINUOUS-SCORE ROC-AUC (conditional gates are binary, no AUC reported for them)'); print(continuous.round(4).to_string(index=False))
    print('\nGROUP POSITIVE RATES (drone PD / background PFA)'); print(g.pivot(index='group',columns='candidate',values='positive_rate')[NAMES].round(4).to_string())
    print('\nVALIDATION SELECTION:',winner if winner else 'NONE — no candidate satisfies the 5% PFA limit; no automatic tuning.')
    print('Maximum allowed FP: 7 / 150. Config SHA256:',extraction.EXPECTED_HASH)
    figures(d,m,p,s,g,diag,OUT,show=False)
    verify(files); extraction.verify_hashes(cfg)
    print(f'Saved: {OUT}; elapsed {time.perf_counter()-start:.2f} s')
    print('Frozen inputs unchanged. No model fit, threshold tuning or test audio/features accessed.')
    if not args.no_show:
        # Show the saved figures without regenerating or modifying results.
        for path in sorted(OUT.glob('*.png')):
            fig,ax=plt.subplots(figsize=(13,7)); ax.imshow(plt.imread(path)); ax.axis('off'); fig.tight_layout()
        plt.show()


if __name__=='__main__': main()
