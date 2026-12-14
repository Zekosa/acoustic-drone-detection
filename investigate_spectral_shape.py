"""Phase 5.5: amplitude-normalized spectral shape, training-only investigation.
Run from project root: python investigate_spectral_shape.py [--no-show]
Requires previous project scripts and saved multiband decisions; no downloads.
"""
from pathlib import Path
import argparse, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import soundfile as sf
from scipy.signal import spectrogram
import audit_dsp_features as audit
import optimize_frequency_bands as bands
import optimize_multiband_fusion as fusion

OUT=Path('results/spectral_shape')
FS=22050; L=1024; HOP=256; LAG=4
BANDS=[(80,1000),(1000,2500),(2500,4000),(4000,6500),(6500,9500),
       (1500,2500),(4500,6500),(80,11000)]
FAMILIES=['flatness','consistency','flux','fraction']
SPECS=[(m,lo,hi) for m in FAMILIES for lo,hi in BANDS if m!='fraction' or (lo,hi)!=BANDS[-1]]
NAMES=[f'{m} {lo}-{hi}' for m,lo,hi in SPECS]
SIGNED=[(i,s) for i in range(len(NAMES)) for s in (1,-1)]
SNAMES=[f'{NAMES[i]} ({"high" if s==1 else "low"})' for i,s in SIGNED]
LIMITS=fusion.LIMITS
REFS=['Original median','Wide median','Selected weighted 3','Selected OR 3']
SEARCH=['flatness','consistency','flux','fraction','overall']

def req(ok,msg):
    if not ok: raise ValueError(msg)

def prob(P):
    # Silence convention: uniform probability distribution; explicit zero-energy check.
    sums=P.sum(axis=0,keepdims=True)
    return np.divide(P,sums,out=np.full_like(P,1/P.shape[0]),where=sums>0)

def extract(x,fs=FS,details=False):
    x=np.asarray(x,float); req(fs==FS and x.shape==(FS,) and np.isfinite(x).all(),'Invalid waveform')
    f,t,P=spectrogram(x,fs=fs,window='hann',nperseg=L,noverlap=L-HOP,nfft=L,detrend=False,scaling='density',mode='psd')
    req(P.shape==(513,83),'Unexpected STFT dimensions')
    total=P[(f>=80)&(f<11000)].sum(axis=0)
    vals={}; traces={}
    for lo,hi in BANDS:
        Q=P[(f>=lo)&(f<hi)]; q=prob(Q)
        # Relative floor, not absolute PSD floor, preserves scale invariance.
        flat=10/np.log(10)*(np.log(np.maximum(q*len(q),1e-12)).mean(axis=0))
        a,b=q[:,:-LAG],q[:,LAG:]
        sim=np.clip(np.sum(a*b,axis=0)/(np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)),0,1)
        flux=.5*np.abs(a-b).sum(axis=0)
        frac=np.divide(Q.sum(axis=0),total,out=np.zeros_like(total),where=total>0)
        for m,v in [('flatness',flat),('consistency',sim),('flux',flux),('fraction',frac)]:
            vals[m,lo,hi]=float(np.median(v)); traces[m,lo,hi]=v
    result=np.array([vals[s] for s in SPECS]); req(np.isfinite(result).all(),'Nonfinite feature')
    if details:
        mask=(f>=80)&(f<11000); return result,(f[mask],np.median(prob(P[mask]),axis=1),t,traces)
    return result

def sanity():
    rng=np.random.default_rng(42); t=np.arange(FS)/FS
    tone=.04*np.sin(2*np.pi*431*t); noise=.04*rng.normal(size=FS)
    for x in (tone,noise,tone+noise*.1,np.zeros(FS)):
        a=extract(x); np.testing.assert_allclose(a,extract(x*.03),atol=1e-6,rtol=0)
        np.testing.assert_allclose(a,extract(x*2),atol=1e-6,rtol=0)
        for (m,_,_),v in zip(SPECS,a):
            assert v<=1e-9 if m=='flatness' else -1e-9<=v<=1+1e-9
    j=SPECS.index(('flatness',80,1000)); assert extract(tone)[j]<extract(noise)[j]
    q=prob(np.array([[1.,2.],[3.,6.]])); np.testing.assert_allclose(q[:,0],q[:,1]); assert np.isclose(.5*np.abs(q[:,0]-q[:,1]).sum(),0)
    print('Numerical checks (gain invariance, silence, tone/noise, bounds): PASS')

def orient(X): return np.column_stack([s*X[:,i] for i,s in SIGNED])

def select_cv(Z,y,g,k,seed):
    n=Z.shape[1]; tp=np.zeros((n,len(LIMITS))); fp=tp.copy(); macro=tp.copy(); ng=0
    for held in fusion.group_folds(y,g,k,seed):
        cal=~held; th=fusion.cutoffs(Z[cal & ~y]); p=Z[held,:,None]>th[None,:,:]
        yy=y[held]; gg=g[held]; tp+=p[yy].sum(0); fp+=p[~yy].sum(0)
        for group in np.unique(gg[yy]): macro+=p[gg==group].mean(0); ng+=1
    rows=[]
    for j,(i,s) in enumerate(SIGNED):
        for l,lim in enumerate(LIMITS):
            rows.append(dict(index=j,feature=SNAMES[j],family=SPECS[i][0],limit=float(lim),PD=tp[j,l]/y.sum(),PFA=fp[j,l]/(~y).sum(),macro_PD=macro[j,l]/ng))
    return pd.DataFrame(rows)

def choose(tab,fam):
    q=tab if fam=='overall' else tab[tab.family==fam]; good=q[q.PFA<=.05+1e-12]; feasible=len(good)>0
    if feasible: q=good.sort_values(['macro_PD','PD','PFA','index','limit'],ascending=[False,False,True,True,True])
    else: q=q.sort_values(['PFA','macro_PD','PD','index'],ascending=[True,False,False,True])
    return dict(q.iloc[0],inner_feasible=feasible)

def nested(Z,y,g,folds):
    pred={f'Selected {m}':np.zeros(len(y),bool) for m in SEARCH}; choices=[]
    for fold,held in enumerate(folds,1):
        cal=~held; tab=select_cv(Z[cal],y[cal],g[cal],4,100+fold)
        for fam in SEARCH:
            c=choose(tab,fam); j=int(c['index']); lim=c['limit']; th=float(fusion.cutoffs(Z[cal & ~y,j,None],[lim])[0,0]); name=f'Selected {fam}'
            pred[name][held]=Z[held,j]>th
            choices.append(dict(outer_fold=fold,detector=name,**c,threshold=th,held_PD=pred[name][held&y].mean(),held_PFA=pred[name][held&~y].mean()))
    return pred,pd.DataFrame(choices)

def rank(Z,y):
    rows=[]
    for j,(i,s) in enumerate(SIGNED):
        c=audit.roc(y,Z[:,j]); th=fusion.cutoffs(Z[~y,j,None],[.05])[0,0]; m=audit.metrics(y,Z[:,j]>th)
        rows.append(dict(feature=SNAMES[j],family=SPECS[i][0],band=f'{SPECS[i][1]}-{SPECS[i][2]}',direction=s,AUC=c['auc'],AP=c['ap'],PD5=m['PD'],PFA5=m['PFA']))
    return pd.DataFrame(rows).sort_values('AUC',ascending=False)

def plot_cases(full,selected,detail,X):
    fig,ax=plt.subplots(2,1,figsize=(14,9),layout='constrained',sharex=True)
    for r in selected.itertuples():
        f,p,_,_=detail[r.filename]; a=ax[0 if r.label=='drone' else 1]
        a.plot(f,10*np.log10(np.maximum(p,1e-12)),lw=.9,label=Path(r.filename).stem+' '+r.role)
    for a,title in zip(ax,['Drone selected cases','Background selected cases']):
        a.set(title=title,ylabel='Median normalized bin power [dB]'); a.grid(alpha=.25); a.legend(fontsize=7,ncol=3)
    ax[-1].set_xlabel('Frequency [Hz]'); fig.savefig(OUT/'01_selected_normalized_spectra.png',dpi=150)
    ids=full.set_index('filename').index.get_indexer(selected.filename); assert (ids>=0).all()
    fig,axes=plt.subplots(1,4,figsize=(17,10),layout='constrained')
    for a,m in zip(axes,FAMILIES):
        ix=[i for i,s in enumerate(SPECS) if s[0]==m]; mat=X[ids][:,ix]
        im=a.imshow(mat,aspect='auto',cmap='viridis'); a.set_xticks(range(len(ix)),[f'{SPECS[i][1]}-{SPECS[i][2]}' for i in ix],rotation=75); a.set_title(m); a.set_yticks(range(len(ids)),[Path(r.filename).stem+' '+r.role for r in selected.itertuples()] if m==FAMILIES[0] else ['']*len(ids)); fig.colorbar(im,ax=a,shrink=.65)
    fig.savefig(OUT/'02_selected_feature_values.png',dpi=150)

def plot_results(full,ranking,pred,summary,gt,ct):
    y=full.label.to_numpy()=='drone'; names=list(pred)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for a,m in zip(axes.flat,FAMILIES):
        sub=ranking[ranking.family==m]; bnames=[f'{lo}-{hi}' for typ,lo,hi in SPECS if typ==m]
        for direction in (1,-1):
            r=sub[sub.direction==direction].set_index('band').loc[bnames]; a.plot(range(len(r)),r.AUC,'o-',label='Higher' if direction==1 else 'Lower');
        a.axhline(.5,ls=':',color='gray'); a.set(ylim=(0,1),title=m,ylabel='Full training AUC'); a.set_xticks(range(len(bnames)),bnames,rotation=35); a.legend(); a.grid(alpha=.2)
    fig.savefig(OUT/'03_feature_ranking.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(15,7),layout='constrained')
    for r in summary.itertuples(): axes[0].scatter(100*r.PFA,100*r.PD,label=r.detector,s=50)
    axes[0].axvline(5,ls=':',color='black'); axes[0].set(xlabel='Actual held-out PFA [%]',ylabel='Held-out PD [%]'); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
    tab=ct.pivot(index='detector',columns='cohort',values='PD').loc[names,fusion.COHORTS]; counts=ct.pivot(index='detector',columns='cohort',values='detected').loc[names,fusion.COHORTS]
    im=axes[1].imshow(tab,aspect='auto',vmin=0,vmax=1,cmap='viridis'); axes[1].set_xticks(range(4),fusion.COHORTS,rotation=20); axes[1].set_yticks(range(len(names)),names); axes[1].set_title('Fixed cohort recovery counts')
    for i in range(len(names)):
        for j in range(4): axes[1].text(j,i,str(counts.iloc[i,j]),ha='center',va='center',color='black' if tab.iloc[i,j]>.6 else 'white')
    fig.colorbar(im,ax=axes[1]); fig.savefig(OUT/'04_nested_and_cohorts.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(16,9),layout='constrained')
    for a,mask,title in zip(axes,[y,~y],['Drone decisions','Background decisions']):
        gg=full.group.to_numpy()[mask]; edges=np.r_[0,np.flatnonzero(gg[1:]!=gg[:-1])+1,len(gg)]; mat=np.array([pred[n][mask]==y[mask] for n in names]); a.imshow(mat,aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap=ListedColormap(['#b84b38','#278369']));
        for k in edges[1:-1]: a.axvline(k-.5,color='black',lw=.6)
        a.set_xticks((edges[:-1]+edges[1:]-1)/2,[s.replace('drone_interval_','D').replace('background_block_','B') for s in gg[edges[:-1]]],rotation=45); a.set_yticks(range(len(names)),[f'{n} ({100*mat[i].mean():.1f}%)' for i,n in enumerate(names)]); a.set_title(title+' — green correct / red incorrect')
    fig.savefig(OUT/'05_class_decisions.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(15,8),layout='constrained')
    for a,cls in zip(axes,['drone','background']):
        t=gt[gt.label==cls].pivot(index='detector',columns='group',values='positive_rate').loc[names]; im=a.imshow(t,aspect='auto',vmin=0,vmax=1,cmap='viridis'); a.set_yticks(range(len(names)),names); a.set_xticks(range(len(t.columns)),[s.replace('drone_interval_','D').replace('background_block_','B') for s in t.columns],rotation=40); a.set_title(cls+(' group PD [%]' if cls=='drone' else ' group PFA [%]'))
        for i in range(len(names)):
            for j in range(len(t.columns)): a.text(j,i,f'{100*t.iloc[i,j]:.0f}',ha='center',va='center',fontsize=8,color='black' if t.iloc[i,j]>.6 else 'white')
        fig.colorbar(im,ax=a)
    fig.savefig(OUT/'06_group_rates.png',dpi=150)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--no-show',action='store_true'); a=p.parse_args(); start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); sanity()
    full,_,old,selected=bands.load(); y=full.label.to_numpy()=='drone'; g=full.group.to_numpy(); folds=fusion.group_folds(y,g,5,20261204)
    saved=pd.read_csv(fusion.OUT/'per_recording_decisions.csv'); req(saved.filename.is_unique and len(saved)==len(full),'Previous decisions invalid'); saved=full[audit.META+['cohort']].merge(saved,on=audit.META+['cohort'],validate='one_to_one'); req(len(saved)==len(full),'Previous decisions mismatch')
    expected=np.sum(np.array(folds)*np.arange(1,6)[:,None],axis=0); req(np.array_equal(saved.outer_fold,expected),'Outer fold mismatch')
    refs={n:bands.bool_array(saved[n]) for n in REFS}; req(np.array_equal(bands.bool_array(saved.historical_F5_positive),old[:,4]),'Historical decisions mismatch')
    print('Training IDs, fixed cohorts, previous outer folds: PASS; no validation/test audio or features read.')
    X=np.empty((len(full),len(NAMES))); details={}; indices={v:i for i,v in enumerate(full.filename)}; selected_ids=set(selected.filename)
    for count,i in enumerate(list(dict.fromkeys(indices[v] for v in selected.filename))+[i for i,v in enumerate(full.filename) if v not in selected_ids],1):
        r=full.iloc[i]; path=bands.ROOT/r.filename; info=sf.info(path); req(info.format=='WAV' and info.subtype=='PCM_16' and info.channels==1 and info.frames==FS and info.samplerate==FS,f'Invalid WAV {path}'); x,fs=sf.read(path,dtype='float64')
        if r.filename in selected_ids: X[i],details[r.filename]=extract(x,fs,True)
        else: X[i]=extract(x,fs)
        if count==len(selected_ids): print('Selected acoustic cases processed; scanning remaining training clips.',flush=True)
        if count%500==0 or count==len(full): print(f'Processed {count}/{len(full)} training clips',flush=True)
    np.savez_compressed(OUT/'shape_scores.npz',filename=full.filename.to_numpy(dtype=str),feature=np.array(NAMES),scores=X)
    df=full[audit.META+['cohort']].copy(); pd.concat([df,pd.DataFrame(X,columns=NAMES)],axis=1).to_csv(OUT/'shape_features.csv',index=False)
    Z=orient(X); ranking=rank(Z,y); ranking.to_csv(OUT/'feature_ranking.csv',index=False)
    new,choices=nested(Z,y,g,folds); pred={**refs,**new}; summary,gt,ct=fusion.diagnostics(full,y,g,pred,old)
    # Compare against previous OR3 and weighted3 as well as paired median.
    for n,r in refs.items():
        if n not in ('Selected OR 3','Selected weighted 3'): continue
        for i,key in enumerate(summary.detector):
            v=pred[key]; tag='OR3' if n.endswith('OR 3') else 'W3'
            summary.loc[i,'gained_vs_'+tag]=int(np.sum(y&v&~r)); summary.loc[i,'lost_vs_'+tag]=int(np.sum(y&~v&r)); summary.loc[i,'new_FP_vs_'+tag]=int(np.sum(~y&v&~r)); summary.loc[i,'removed_FP_vs_'+tag]=int(np.sum(~y&~v&r))
    summary.to_csv(OUT/'nested_metrics.csv',index=False); gt.to_csv(OUT/'group_rates.csv',index=False); ct.to_csv(OUT/'cohort_recovery.csv',index=False); choices.to_csv(OUT/'outer_selected_rules.csv',index=False)
    for name,v in pred.items(): df[name]=v
    df['outer_fold']=expected; df.to_csv(OUT/'per_recording_decisions.csv',index=False); df[y].to_csv(OUT/'drone_decisions.csv',index=False); df[~y].to_csv(OUT/'background_decisions.csv',index=False)
    df[y & (full.cohort=='A_none') & ~np.logical_or.reduce(list(new.values()))].to_csv(OUT/'original_failures_missed_by_all_new_selected.csv',index=False)
    cv=select_cv(Z,y,g,5,90210); cv.to_csv(OUT/'full_training_cv_search.csv',index=False); config={}
    for fam in SEARCH:
        c=choose(cv,fam); j=int(c['index']); i,s=SIGNED[j]; config[fam]=dict(feature=NAMES[i],direction=s,calibration_limit=float(c['limit']),threshold=float(fusion.cutoffs(Z[~y,j,None],[c['limit']])[0,0]),comparison='strictly_greater',fs=FS,frame=L,hop=HOP,lag=LAG)
    (OUT/'provisional_configs.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    plot_cases(full,selected,details,X); plot_results(full,ranking,pred,summary,gt,ct)
    print('\nTOP 15 FULL TRAINING SCORES (exploratory)\n'+ranking.head(15).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    cols=['detector','PD','PFA','macro_PD','recovered_A','gained_vs_paired_F5','lost_vs_paired_F5','gained_vs_OR3','lost_vs_OR3','new_FP_vs_OR3','removed_FP_vs_OR3']
    print('\nNESTED HELD-OUT RESULTS (same outer folds)\n'+summary[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nOUTER SELECTED OVERALL\n'+choices[choices.detector=='Selected overall'][['outer_fold','feature','limit','inner_feasible','held_PD','held_PFA']].to_string(index=False))
    print(f'\n{len(NAMES)} raw features, {len(SIGNED)} oriented scores; saved to {OUT}; elapsed {time.perf_counter()-start:.2f} s')
    print('Training-development only. No fusion or final threshold changes; validation/test untouched.')
    if not a.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
