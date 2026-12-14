"""Read-only diagnosis of V1 transfer across five previously evaluated domains.
Run in acoustic-drone-dsp root. No fitting, downloads, or new ML inference.
"""
import argparse, hashlib, inspect, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/v1_transfer_diagnostics'
FIFTH=ROOT/'results/fifth_uavirbase_frozen'
DOMAINS=['ITU','Svanstrom','DDL','SEU','UaVirBASE']
MODELS=['V1','Harmonic','ACF','Temporal']

def req(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def auc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float);n=y.sum();m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan

def roc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float)
    if not y.any() or y.all(): return np.array([]),np.array([])
    i=np.argsort(-s,kind='stable');a=s[i];b=y[i];ends=np.r_[np.flatnonzero(a[1:]!=a[:-1]),len(a)-1]
    return np.r_[0,np.cumsum(~b)[ends]/(~b).sum()],np.r_[0,np.cumsum(b)[ends]/b.sum()]

def metric(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float);f,t=roc(y,s)
    return dict(PD=float((s[y]>0).mean()) if y.any() else np.nan,PFA=float((s[~y]>0).mean()) if (~y).any() else np.nan,AUC=auc(y,s),PD_at_PFA5_descriptive=float(t[f<=.05+1e-12].max()) if len(f) else np.nan)

def checked(p,h,expected=None):
    p=Path(p).resolve();z=sha(p);req(expected is None or z==expected,'Checksum mismatch '+str(p));req(p not in h or h[p]==z,'Input changed '+str(p));h[p]=z;return p

def fifth(args,h):
    import evaluate_receiver_sensitivity as receiver
    import evaluate_gain_sensitivity as gain
    import evaluate_all_frozen_test as ref
    done=read(checked(FIFTH/'completed.json',h));proto=read(checked(FIFTH/'protocol.json',h,done['protocol_sha256']))
    req(proto['no_target_fit'] is True,'Unexpected fifth protocol')
    for n in ('manifest.csv','pcm_counts.npy','decisions_scores.csv','metrics.csv'):
        checked(FIFTH/n,h,done['outputs_sha256'][n])
    for p,z in proto['inputs_sha256'].items(): checked(ROOT/p,h,z)
    v=pd.read_csv(FIFTH/'manifest.csv');a=pd.read_csv(FIFTH/'decisions_scores.csv',float_precision='round_trip')
    req(v.filename.is_unique and a.filename.is_unique and v.filename.tolist()==a.filename.tolist(),'Fifth row identity')
    for k in ('label','group','stratum','waveform_sha256'):req(v[k].equals(a[k]),'Metadata mismatch '+k)
    pcm=np.load(FIFTH/'pcm_counts.npy',mmap_mode='r',allow_pickle=False)
    req(pcm.shape==(716,22050) and len(v)==716 and v.label.value_counts().to_dict()=={'drone':512,'background':204},'Fifth inventory')
    req(v.group.nunique()==132 and v[v.label=='background'].group.nunique()==4,'Recording inventory')
    ctx=receiver.load_context(args);ex=ctx['ex'];ev=ctx['ev'];plan=ctx['plan'];cfg=ctx['cfg']
    for p,z in ctx['h'].items():checked(p,h,z)
    for mod in (receiver,gain,ref,ex,ev):checked(Path(mod.__file__),h)
    raw=[];prep=[];physical=[]
    for i,x in enumerate(pcm):
        req(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==v.waveform_sha256.iloc[i],'Waveform checksum '+v.filename.iloc[i])
        x=x.astype(np.float64)/32768.;r,p=ex.extract(x,plan);raw.append(r);prep.append(p);physical.append(gain.physical(x))
        if (i+1)%100==0 or i+1==len(v):print(f'UaVirBASE DSP only: {i+1}/{len(v)}',flush=True)
    raw=pd.DataFrame(raw);prep=pd.DataFrame(prep);m,d=ev.predict_all(cfg,{k:raw[k].to_numpy() for k in raw},{k:prep[k].to_numpy() for k in prep});m=pd.DataFrame(m)
    s=pd.DataFrame({k:a['score::'+k] for k in MODELS})
    for n in MODELS:
        z=m['Overall' if n=='V1' else n].to_numpy();np.testing.assert_allclose(z,s[n],rtol=1e-10,atol=1e-8,err_msg=n+' score parity');np.testing.assert_array_equal(z>0,a['decision::'+n].astype(str).str.lower().isin(['true','1','1.0']))
    F=pd.concat([raw.add_prefix('raw::'),prep.add_prefix('prep::'),m.add_prefix('margin::'),pd.DataFrame(physical).add_prefix('physical::')],axis=1)
    req(F.columns.is_unique and np.isfinite(F.to_numpy(float)).all(),'Invalid reconstructed features')
    print('UaVirBASE original V1 and component margins reproduced: PASS',flush=True)
    return v,s,F,inspect.getsource(ev.predict_all)

def collect(data):
    met=[];quant=[];feat=[];match=[];group=[]
    common=set.intersection(*(set(F.columns) for v,s,F in data.values()))
    for domain,(v,s,F) in data.items():
        y=v.label.eq('drone').to_numpy();base=s['V1'].to_numpy(float)
        for n in MODELS:
            z=s[n].to_numpy(float);met.append(dict(domain=domain,score=n,**metric(y,z)))
            for k,g in v.groupby('stratum'):
                x=z[g.index];q=np.quantile(x,[.05,.25,.5,.75,.95]);quant.append(dict(domain=domain,stratum=k,score=n,windows=len(g),groups=g.group.nunique(),q05=q[0],q25=q[1],median=q[2],q75=q[3],q95=q[4],positive_rate=float((x>0).mean())))
            for k,g in v.groupby('group'):
                x=z[g.index];group.append(dict(domain=domain,group=k,stratum=g.stratum.iloc[0],label=g.label.iloc[0],score=n,windows=len(g),median=float(np.median(x)),positive_rate=float((x>0).mean())))
        for n in sorted(common):
            z=F[n].to_numpy(float);req(np.isfinite(z).all(),'Invalid '+n)
            if n=='margin::Overall':continue
            # No flipping directions to maximize target AUC. Raw/physical feature signs remain literal.
            corr=float(spearmanr(base,z).statistic) if np.ptp(base)>0 and np.ptp(z)>0 else np.nan
            feat.append(dict(domain=domain,feature=n,AUC_high_is_drone=auc(y,z),spearman_with_V1=corr,drone_median=float(np.median(z[y])) if y.any() else np.nan,negative_median=float(np.median(z[~y])) if (~y).any() else np.nan))
            if n.startswith('margin::'):
                for cl,ix in [('drone',y),('negative',~y)]:
                    if ix.any():match.append(dict(domain=domain,feature=n,label=cl,windows=int(ix.sum()),equal_to_V1_fraction=float(np.isclose(base[ix],z[ix],rtol=1e-10,atol=1e-8).mean()),same_decision_fraction=float(((base[ix]>0)==(z[ix]>0)).mean())))
    return tuple(map(pd.DataFrame,(met,quant,feat,match,group)))

def plots(data,tables,out):
    met,quant,feat,match,group=tables
    fig,ax=plt.subplots(2,3,figsize=(14,8),layout='constrained');axes=ax.ravel()
    for a,(domain,(v,s,F)) in zip(axes,data.items()):
        for st,g in v.groupby('stratum'):
            z=np.sort(s.loc[g.index,'V1'].to_numpy());a.step(z,np.arange(1,len(z)+1)/len(z),where='post',label=st)
        a.axvline(0,color='k',ls='--');a.set(title=domain,xlabel='Original V1 signed margin',ylabel='Empirical CDF');a.legend(fontsize=8);a.grid(alpha=.2)
    axes[-1].axis('off');fig.savefig(out/'01_v1_score_distributions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(14,8),layout='constrained');axes=ax.ravel()
    for a,(domain,(v,s,F)) in zip(axes,data.items()):
        y=v.label.eq('drone').to_numpy()
        for n in MODELS:
            f,t=roc(y,s[n]);a.plot(f,t,label=n)
        if y.all():a.text(.5,.5,'Positive-only: ROC not estimable',ha='center',transform=a.transAxes)
        a.plot([0,1],[0,1],':',color='gray');a.axvline(.05,ls='--',color='gray');a.set(title=domain,xlabel='PFA',ylabel='PD',xlim=(0,1),ylim=(0,1));a.legend(fontsize=8)
    axes[-1].axis('off');fig.savefig(out/'02_component_roc.png',dpi=150);plt.close(fig)
    z=feat[feat.feature.str.startswith('margin::')].pivot(index='feature',columns='domain',values='AUC_high_is_drone').reindex(columns=DOMAINS)
    fig,a=plt.subplots(figsize=(11,max(4,.45*len(z)+2)),layout='constrained');im=a.imshow(np.ma.masked_invalid(z.to_numpy()),vmin=0,vmax=1,aspect='auto',cmap='viridis');a.set_xticks(range(len(z.columns)),z.columns);a.set_yticks(range(len(z.index)),z.index);a.set_title('Original DSP margins: fixed high-is-drone AUC')
    for i in range(len(z)):
        for j in range(len(z.columns)):
            k=z.iloc[i,j];a.text(j,i,f'{k:.3f}' if np.isfinite(k) else 'N/A',ha='center',va='center',color='white' if not np.isfinite(k) or k<.6 else 'black',fontsize=8)
    fig.colorbar(im,ax=a);fig.savefig(out/'03_margin_auc.png',dpi=150);plt.close(fig)
    q=feat[feat.domain=='UaVirBASE'].copy().sort_values('spearman_with_V1',key=lambda a:a.abs(),ascending=False).head(16).iloc[::-1]
    fig,a=plt.subplots(figsize=(11,8),layout='constrained');a.barh(q.feature,q.spearman_with_V1);a.set(xlim=(-1,1),xlabel='Spearman correlation with V1 (not causal attribution)',title='UaVirBASE: strongest archived feature associations');a.axvline(0,color='k',lw=.8);fig.savefig(out/'04_v1_feature_associations.png',dpi=150);plt.close(fig)
    v,s,F=data['UaVirBASE'];y=v.label.eq('drone').to_numpy();names=[n for n in F if n.startswith('physical::') and ('rms' in n.lower() or 'absolute' in n.lower() or 'relative' in n.lower())][:5]
    fig,ax=plt.subplots(2,3,figsize=(15,9),layout='constrained');axes=ax.ravel()
    for a,n in zip(axes,names):
        for cl,mask in [('drone',y),('background',~y)]:a.scatter(F.loc[mask,n],s.loc[mask,'V1'],s=9,alpha=.5,label=cl)
        a.axhline(0,color='k',ls='--');a.set(xlabel=n,ylabel='V1 margin');a.legend()
    for a in axes[len(names):]:a.axis('off')
    fig.savefig(out/'05_gain_and_band_associations.png',dpi=150);plt.close(fig)

def selftest():
    assert auc([1,0],[1,1])==.5 and auc([1,0],[2,1])==1
    assert metric([1,1,0,0],[3,2,1,0])['PD_at_PFA5_descriptive']==1
    assert np.isnan(metric([1,1],[1,2])['AUC'])
    data={}
    for d in DOMAINS:
        v=pd.DataFrame(dict(label=['drone','drone','background','background'],stratum=['drone','drone','background','background'],group=['a','b','c','d']))
        s=pd.DataFrame({n:[2.,1.,-1.,-2.] for n in MODELS});F=pd.DataFrame({'margin::Overall':s.V1,'margin::Harmonic':s.Harmonic,'physical::rms_dbfs':[4,3,2,1]})
        if d=='DDL':v=v.iloc[:2];s=s.iloc[:2];F=F.iloc[:2]
        data[d]=(v,s,F)
    t=collect(data);assert len(t[0])==20 and t[0].query("domain=='DDL'").AUC.isna().all()
    with tempfile.TemporaryDirectory() as d:
        plots(data,t,Path(d));assert len(list(Path(d).glob('*.png')))==5
    print('Synthetic tied ROC, positive-only metrics, component associations and five figures: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--threads',type=int,default=4);args=ap.parse_args();selftest()
    if args.self_test:return
    req(not OUT.exists(),'Output exists; preserve or rename it before re-running')
    import analyze_cross_dataset_failures as old
    h={};checked(Path(__file__),h);checked(Path(old.__file__),h)
    data={d:(v.reset_index(drop=True),S[MODELS].reset_index(drop=True),F.reset_index(drop=True)) for d,(v,D,S,F) in old.load_all().items()}
    for p,z in old.H.items():checked(p,h,z)
    v,s,F,source=fifth(args,h);data['UaVirBASE']=(v,s,F);data={d:data[d] for d in DOMAINS};req(sum(len(v) for v,s,F in data.values())==2854,'Five-domain inventory')
    for d,(v,s,F) in data.items():
        np.testing.assert_allclose(s.V1,F['margin::Overall'],rtol=1e-10,atol=1e-8,err_msg=d+' overall parity')
        for n in MODELS[1:]:np.testing.assert_allclose(s[n],F['margin::'+n],rtol=1e-10,atol=1e-8,err_msg=d+' component parity')
    t=collect(data);OUT.mkdir(parents=True,exist_ok=False)
    for name,q in zip(['component_metrics','stratum_score_quantiles','feature_associations','margin_equalities','recording_rates'],t):q.to_csv(OUT/(name+'.csv'),index=False)
    pd.concat([v[['filename','label','group','stratum']],F],axis=1).to_csv(OUT/'uavirbase_reconstructed_features.csv',index=False)
    (OUT/'original_predict_all_source.txt').write_text(source,encoding='utf-8');plots(data,t,OUT)
    for p,z in h.items():req(sha(p)==z,'Input changed '+str(p))
    (OUT/'provenance.json').write_text(json.dumps(dict(scope='post-hoc descriptive diagnosis only; no fit or new threshold deployed; correlations are not causal; fifth no longer unseen for later changes',inputs={str(p):z for p,z in h.items()},outputs={p.name:sha(p) for p in OUT.iterdir()}),indent=2),encoding='utf-8')
    print('\nCOMPONENT METRICS\n'+t[0].round(4).to_string(index=False));print('\nV1 SCORE QUANTILES\n'+t[1][t[1].score=='V1'].round(4).to_string(index=False));print('\nUAVIRBASE MARGINS\n'+t[2][(t[2].domain=='UaVirBASE')&t[2].feature.str.startswith('margin::')].round(4).to_string(index=False));print('\nUAVIRBASE FEATURE ASSOCIATIONS\n'+t[2][t[2].domain=='UaVirBASE'].sort_values('spearman_with_V1',key=lambda x:x.abs(),ascending=False).head(15).round(4).to_string(index=False));print('\nORIGINAL V1 DECISION FUNCTION\n'+source);print('All source archives unchanged. Saved:',OUT,flush=True)

if __name__=='__main__':main()
