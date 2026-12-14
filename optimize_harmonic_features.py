"""Phase 5.8: training-only harmonic feature optimization. Run from project root.
python optimize_harmonic_features.py [--no-show] [--check-only]
Uses existing project scripts and training outputs, no downloads.
"""
from pathlib import Path
import argparse, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, maximum_filter1d
import build_training_features as base
import audit_dsp_features as audit
import optimize_frequency_bands as bands
import optimize_multiband_fusion as fusion
import optimize_temporal_features as temporal
import investigate_spectral_dynamics as dynamics
import investigate_spectral_shape as shape

OUT=Path('results/harmonic_optimization')
FS=base.FS; LENGTHS=(2048,4096,8192); WIDTHS=(80,160); TOLS=(0,1,2)
F0=base.F0; RANGES=((80,350),(80,170),(170,350))
METHODS=('mean4','mean6','mean8','weighted6','best3of4','support3of4')
AGGS=('median','p25'); LIMITS=fusion.LIMITS
FAMILIES=('mean','weighted','robust','fixed','overall')
REFS=('Original harmonic','Original median','Wide median','Selected weighted 3','Selected OR 3','Selected hard','Selected soft','Selected level')

def req(ok,msg):
    if not ok: raise ValueError(msg)

def specs():
    rows=[]
    def add(n,w,tol,lo,hi,m,a,fam):
        rows.append(dict(index=len(rows),feature=f'{m} {a} N{n} W{w} T{tol} {lo}-{hi}',family=fam,frame=n,ref_hz=w,tolerance_bins=tol,f0_low=lo,f0_high=hi,method=m,aggregation=a))
    for n in LENGTHS:
        for w in WIDTHS:
            for tol in TOLS:
                for lo,hi in RANGES:
                    for m in METHODS:
                        fam='mean' if m.startswith('mean') else 'weighted' if m=='weighted6' else 'robust'
                        for a in AGGS: add(n,w,tol,lo,hi,m,a,fam)
                    add(n,w,tol,lo,hi,'fixed4','median','fixed')
                    # Control scores kept separate from harmonic model selection.
                    add(n,w,tol,lo,hi,'single_peak','median','control')
                    add(n,w,tol,lo,hi,'nonharmonic4','median','control')
    return pd.DataFrame(rows)
META=specs(); NAMES=META.feature.tolist(); ORIGINAL=NAMES.index('mean4 median N4096 W80 T1 80-350')

def method_scores(h):
    # h: f0 x harmonic order x time. All calculations in contrast dB.
    a=h[:,:4]; ordered=np.sort(a,axis=1); weights=1/np.arange(1,7,dtype=float); weights/=weights.sum()
    return {'mean4':a.mean(1),'mean6':h[:,:6].mean(1),'mean8':h.mean(1),
            'weighted6':np.einsum('fkt,k->ft',h[:,:6],weights),
            'best3of4':ordered[:,1:,:].mean(1),'support3of4':ordered[:,1,:],
            'single_peak':a.max(1)}

def ref_bins(n,w):
    return 2*int(np.rint(w/(2*(FS/n))))+1

# Cache all bin lookup tables and metadata outside the audio loop.
PLAN={}
for n in LENGTHS:
    df=FS/n
    harmonic=np.rint(F0[:,None]*np.arange(1,9)[None,:]/df).astype(int)
    nonharm=np.rint(F0[:,None]*np.array([1.,2.15,2.85,4.])[None,:]/df).astype(int)
    PLAN[n]=(harmonic,nonharm)
RANGE_MASK=[(F0>=lo)&(F0<=hi) for lo,hi in RANGES]

def extract(x,details=False):
    x=np.asarray(x,float); req(x.shape==(FS,) and np.isfinite(x).all(),'Invalid waveform')
    out=[]; diag={}
    for n in LENGTHS:
        f,t,P=base.stft_psd(x,n,n//4)
        # Crop sufficiently far beyond the highest evaluated harmonic. No change
        # to any local reference or peak window used by the search.
        kmax=max(PLAN[n][0].max(),PLAN[n][1].max())+ref_bins(n,max(WIDTHS))//2+max(TOLS)+2
        P=P[:kmax]; f=f[:kmax]; hbins,nbins=PLAN[n]
        for w in WIDTHS:
            C=base.db(P)-base.db(median_filter(P,size=(ref_bins(n,w),1),mode='nearest'))
            for tol in TOLS:
                local=maximum_filter1d(C,size=2*tol+1,axis=0)
                H=local[hbins]; mat=method_scores(H); non=local[nbins].mean(1)
                if details and w==80 and tol==1:
                    diag[n]=(f.copy(),t.copy(),C.copy(),mat['mean4'].copy(),mat['support3of4'].copy(),non.copy())
                for mask in RANGE_MASK:
                    for m in METHODS:
                        v=mat[m][mask].max(0)
                        out.extend((np.median(v),np.percentile(v,25)))
                    out.append(np.median(mat['mean4'][mask],axis=1).max())
                    out.append(np.median(mat['single_peak'][mask].max(0)))
                    out.append(np.median(non[mask].max(0)))
    z=np.asarray(out); req(z.shape==(len(META),) and np.isfinite(z).all(),'Invalid feature output')
    return (z,diag) if details else z

def sanity():
    assert ref_bins(4096,80)==15
    h=np.array([[[20.],[0.],[0.],[0.],[0.],[0.],[0.],[0.]],[[8.],[8.],[8.],[8.],[0.],[0.],[0.],[0.]]]); s=method_scores(h)
    assert s['single_peak'][0,0]>s['single_peak'][1,0] and s['support3of4'][0,0]<s['support3of4'][1,0]
    rng=np.random.default_rng(42); t=np.arange(FS)/FS; x=.01*rng.normal(size=FS)+sum(.025/k*np.cos(2*np.pi*k*200*t) for k in range(1,7)); z,d=extract(x,True)
    np.testing.assert_allclose(z[ORIGINAL],base.extract_features(x)['harmonic_score'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(z,extract(x*.5),rtol=0,atol=1e-9)
    np.testing.assert_allclose(extract(np.zeros(FS)),0,atol=1e-12)
    score=d[4096][3]; assert abs(F0[np.argmax(np.median(score,axis=1))]-200)<=6
    # Fixed-f0 max of medians cannot exceed median of framewise maxima.
    assert np.all(z[META.method=='fixed4']<=z[(META.method=='mean4')&(META.aggregation=='median')]+1e-12)
    print('Numerical checks (original F10, gain, silence, harmonic comb, missing harmonics, fixed f0): PASS')

def cv(Z,y,g,k,seed):
    n=Z.shape[1]; tp=np.zeros((n,len(LIMITS))); fp=tp.copy(); macro=tp.copy(); ng=0
    for held in fusion.group_folds(y,g,k,seed):
        th=fusion.cutoffs(Z[~held&~y]); p=Z[held,:,None]>th[None,:,:]; yy=y[held]; gg=g[held]; tp+=p[yy].sum(0); fp+=p[~yy].sum(0)
        for group in np.unique(gg[yy]): macro+=p[gg==group].mean(0); ng+=1
    r=META.loc[META.index.repeat(len(LIMITS))].reset_index(drop=True).copy(); r['limit']=np.tile(LIMITS,n); r['PD']=(tp/y.sum()).ravel(); r['PFA']=(fp/(~y).sum()).ravel(); r['macro_PD']=(macro/ng).ravel(); return r

def choose(tab,fam):
    if fam=='overall': q=tab[tab.family!='control']
    elif fam in ('single_peak','nonharmonic4'): q=tab[tab.method==fam]
    else: q=tab[tab.family==fam]
    good=q[q.PFA<=.05+1e-12]; feasible=not good.empty
    q=good.sort_values(['macro_PD','PD','PFA','index','limit'],ascending=[False,False,True,True,True]) if feasible else q.sort_values(['PFA','macro_PD','PD','index'],ascending=[True,False,False,True]); return dict(q.iloc[0],inner_feasible=feasible)

def nested(Z,y,g,folds):
    fams=FAMILIES+('single_peak','nonharmonic4'); pred={f'Harmonic {m}':np.zeros(len(y),bool) for m in fams}; rows=[]
    for k,held in enumerate(folds,1):
        cal=~held; tab=cv(Z[cal],y[cal],g[cal],4,100+k)
        for fam in fams:
            c=choose(tab,fam); j=int(c['index']); th=float(fusion.cutoffs(Z[cal&~y,j,None],[c['limit']])[0,0]); name=f'Harmonic {fam}'; pred[name][held]=Z[held,j]>th
            rows.append(dict(outer_fold=k,detector=name,**c,threshold=th,held_PD=pred[name][held&y].mean(),held_PFA=pred[name][held&~y].mean()))
        print(f'Outer fold {k}/{len(folds)} complete',flush=True)
    return pred,pd.DataFrame(rows)

def rank(Z,y):
    rows=[]
    for j in range(Z.shape[1]):
        r=audit.roc(y,Z[:,j]); th=fusion.cutoffs(Z[~y,j,None],[.05])[0,0]; m=audit.metrics(y,Z[:,j]>th); rows.append(dict(AUC=r['auc'],AP=r['ap'],PD5=m['PD'],PFA5=m['PFA']))
    return pd.concat([META,pd.DataFrame(rows)],axis=1).sort_values('AUC',ascending=False)

def diagnostic_plots(selected,details,ranking):
    roles=['A_none','H only','D_most','B00 FP (H/T/fusion)']
    fig,axes=plt.subplots(4,3,figsize=(15,12),layout='constrained')
    for i,role in enumerate(roles):
        r=selected[selected.role==role].iloc[0] if (selected.role==role).any() else selected.iloc[i%len(selected)]
        f,t,C,M,S,Q=details[r.filename][4096]; m=f<=1500
        im=axes[i,0].pcolormesh(t,f[m],C[m],vmin=0,vmax=20,cmap='viridis',shading='auto'); axes[i,0].set(title=Path(r.filename).stem+' | '+role,ylabel='Frequency [Hz]',xlabel='Time [s]')
        im2=axes[i,1].pcolormesh(t,F0,M,vmin=0,vmax=20,cmap='viridis',shading='auto'); axes[i,1].plot(t,F0[M.argmax(0)],color='white',lw=.8); axes[i,1].set(title='Mean-four harmonic search',ylabel='Candidate f0 [Hz]',xlabel='Time [s]')
        for mat,label in [(M,'Mean four'),(S,'At least three strong'),(Q,'Nonharmonic control')]: axes[i,2].plot(t,mat.max(0),label=label)
        axes[i,2].set(title='Best frame score',xlabel='Time [s]',ylabel='Contrast [dB]'); axes[i,2].legend(fontsize=7); axes[i,2].grid(alpha=.25)
    fig.colorbar(im,ax=axes[:,0],label='Local contrast [dB]'); fig.colorbar(im2,ax=axes[:,1],label='Mean contrast [dB]'); fig.savefig(OUT/'01_selected_harmonic_maps.png',dpi=150)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    # Matched configuration slices, not best-of-grid curves.
    for ax,metric in zip(axes[0],['AUC','PD5']):
        for method in METHODS+('fixed4','single_peak','nonharmonic4'):
            q=ranking[(ranking.method==method)&(ranking.aggregation=='median')&(ranking.ref_hz==80)&(ranking.tolerance_bins==1)&(ranking.f0_low==80)&(ranking.f0_high==350)].set_index('frame').loc[list(LENGTHS)]
            ax.plot(range(3),q[metric],'o-',label=method)
        ax.set_xticks(range(3),LENGTHS); ax.set(title='Matched frame-length comparison — '+metric,xlabel='FFT length',ylabel=metric,ylim=(0,1)); ax.grid(alpha=.25); ax.legend(fontsize=7,ncol=2)
    for ax,metric in zip(axes[1],['AUC','PD5']):
        q=ranking[(ranking.method=='mean4')&(ranking.aggregation=='median')&(ranking.frame==4096)&(ranking.f0_low==80)&(ranking.f0_high==350)]
        for w in WIDTHS:
            r=q[q.ref_hz==w].set_index('tolerance_bins').loc[list(TOLS)]; ax.plot(TOLS,r[metric],'o-',label=f'Reference {w} Hz nominal')
        ax.set(title='Reference and tolerance — '+metric,xlabel='Peak tolerance [FFT bins]',ylabel=metric,ylim=(0,1)); ax.legend(); ax.grid(alpha=.25)
    fig.savefig(OUT/'02_parameter_slices.png',dpi=150)

def control_plot(Z,y,ranking):
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    fixed=ranking[(ranking.frame==4096)&(ranking.ref_hz==80)&(ranking.tolerance_bins==1)&(ranking.f0_low==80)&(ranking.f0_high==350)&(ranking.aggregation=='median')]
    for m in ('mean4','support3of4','fixed4','single_peak','nonharmonic4'):
        r=fixed[fixed.method==m].iloc[0]; roc=audit.roc(y,Z[:,int(r['index'])]);
        for ax in axes: ax.plot(roc['pfa'],roc['pd'],label=f'{m}: {roc["auc"]:.3f}')
    for ax in axes: ax.axvline(.05,ls=':',color='gray'); ax.set(xlabel='PFA',ylabel='PD',ylim=(0,1)); ax.grid(alpha=.25); ax.legend(fontsize=8)
    axes[0].set(title='Matched controls: apparent training ROC',xlim=(0,1)); axes[1].set(title='Low-PFA region',xlim=(0,.15)); fig.savefig(OUT/'03_matched_controls_roc.png',dpi=150)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--no-show',action='store_true'); p.add_argument('--check-only',action='store_true'); a=p.parse_args(); start=time.perf_counter(); sanity()
    if a.check_only:return
    OUT.mkdir(parents=True,exist_ok=True)
    full,_,old,selected=bands.load(); y=full.label.to_numpy()=='drone'; g=full.group.to_numpy(); folds=fusion.group_folds(y,g,5,20261204); expected=np.sum(np.array(folds)*np.arange(1,6)[:,None],axis=0)
    refs={}
    for source,names in [(fusion.OUT,['Original harmonic']),(temporal.OUT,[n for n in REFS if n!='Original harmonic'])]:
        saved=pd.read_csv(source/'per_recording_decisions.csv'); req(saved.filename.is_unique and len(saved)==len(full),'Previous decisions invalid'); saved=full[audit.META+['cohort']].merge(saved,on=audit.META+['cohort'],validate='one_to_one'); req(len(saved)==len(full) and np.array_equal(saved.outer_fold,expected),'Previous fold mismatch'); refs.update({n:bands.bool_array(saved[n]) for n in names})
    print('Fixed cohorts and previous outer folds verified. Training only.')
    Z=np.empty((len(full),len(META))); details={}; sel=set(selected.filename); ids={v:i for i,v in enumerate(full.filename)}; order=list(dict.fromkeys(ids[v] for v in selected.filename))+[i for i in range(len(full)) if full.filename.iloc[i] not in sel]
    for count,i in enumerate(order,1):
        r=full.iloc[i]; x=dynamics.read(r)
        if r.filename in sel: Z[i],details[r.filename]=extract(x,True)
        else: Z[i]=extract(x)
        if count%250==0 or count==len(full): print(f'Processed {count}/{len(full)}',flush=True)
    np.testing.assert_allclose(Z[:,ORIGINAL],full.harmonic_score.to_numpy(),rtol=0,atol=1e-7,err_msg='Original F10 regression failed')
    print('Original F10 numerical regression: PASS for all clips')
    np.savez_compressed(OUT/'harmonic_scores.npz',filename=full.filename.to_numpy(dtype=str),feature=np.array(NAMES),scores=Z)
    ranking=rank(Z,y); ranking.to_csv(OUT/'feature_ranking.csv',index=False); new,choices=nested(Z,y,g,folds); pred={**refs,**new}; summary,gt,ct=fusion.diagnostics(full,y,g,pred,old)
    for tag,n in [('hard','Selected hard'),('H','Original harmonic'),('OR3','Selected OR 3')]:
        r=refs[n]
        for i,key in enumerate(summary.detector):
            v=pred[key]
            for col,val in [('gained',y&v&~r),('lost',y&~v&r),('new_FP',~y&v&~r),('removed_FP',~y&~v&r)]: summary.loc[i,col+'_vs_'+tag]=int(val.sum())
    summary.to_csv(OUT/'nested_metrics.csv',index=False); gt.to_csv(OUT/'group_rates.csv',index=False); ct.to_csv(OUT/'cohort_recovery.csv',index=False); choices.to_csv(OUT/'outer_selected_rules.csv',index=False)
    df=full[audit.META+['cohort']].copy(); df['outer_fold']=expected
    for n,v in pred.items(): df[n]=v
    df.to_csv(OUT/'per_recording_decisions.csv',index=False); df[y].to_csv(OUT/'drone_decisions.csv',index=False); df[~y].to_csv(OUT/'background_decisions.csv',index=False)
    # Union across all recent optimization stages; not a deployable detector.
    allpred=list(pred.values()); recovery=df[audit.META+['cohort']].copy()
    for src in (shape.OUT,dynamics.OUT,temporal.OUT):
        s=pd.read_csv(src/'per_recording_decisions.csv'); req(s.filename.is_unique and len(s)==len(full),'Recovery archive IDs invalid'); s=full[audit.META+['cohort']].merge(s,on=audit.META+['cohort'],validate='one_to_one'); req(len(s)==len(full) and np.array_equal(s.outer_fold,expected),'Recovery archive fold mismatch')
        for c in s.columns:
            if c in audit.META+['cohort','outer_fold'] or c.startswith('historical_'):continue
            allpred.append(bands.bool_array(s[c]))
    recovered=np.logical_or.reduce(allpred); recovery['any_detector_positive']=recovered; recovery[y&(full.cohort=='A_none')].to_csv(OUT/'original_failure_union.csv',index=False); recovery[y&(full.cohort=='A_none')&~recovered].to_csv(OUT/'original_failures_remaining.csv',index=False)
    print(f'Original 489 failure cohort: {np.sum((full.cohort=="A_none")&recovered)} recovered by diagnostic union; {np.sum((full.cohort=="A_none")&~recovered)} remain. Union is not a calibrated detector.')
    search=cv(Z,y,g,5,90210); search.to_csv(OUT/'full_training_cv_search.csv',index=False); configs={}
    for fam in FAMILIES+('single_peak','nonharmonic4'):
        c=choose(search,fam); j=int(c['index']); configs[fam]={**c,'threshold':float(fusion.cutoffs(Z[~y,j,None],[c['limit']])[0,0]),'comparison':'strictly_greater'}
    (OUT/'provisional_configs.json').write_text(json.dumps(configs,indent=2,default=lambda v:v.item()),encoding='utf-8')
    diagnostic_plots(selected,details,ranking); control_plot(Z,y,ranking)
    # Reuse only the three established result plots; skip the helper's ranking.
    old_out,old_families=shape.OUT,shape.FAMILIES
    try:
        shape.OUT=OUT; shape.FAMILIES=[]; before=set(plt.get_fignums()); shape.plot_results(full,ranking,pred,summary,gt,ct); newfig=sorted(set(plt.get_fignums())-before); plt.close(newfig[0]); (OUT/'03_feature_ranking.png').unlink(missing_ok=True)
    finally: shape.OUT,shape.FAMILIES=old_out,old_families
    cols=['feature','AUC','PD5','PFA5']; print('\nTOP 12 HARMONIC FEATURES BY AUC\n'+ranking[ranking.family!='control'].head(12)[cols].to_string(index=False)); print('\nTOP 12 HARMONIC FEATURES BY PD5\n'+ranking[ranking.family!='control'].sort_values(['PD5','AUC'],ascending=False).head(12)[cols].to_string(index=False))
    print('\nMATCHED CONTROL COMPARISON\n'+ranking[(ranking.frame==4096)&(ranking.ref_hz==80)&(ranking.tolerance_bins==1)&(ranking.f0_low==80)&(ranking.f0_high==350)&(ranking.aggregation=='median')][cols].to_string(index=False))
    cols=['detector','PD','PFA','macro_PD','recovered_A','gained_vs_hard','lost_vs_hard','new_FP_vs_hard','removed_FP_vs_hard']; print('\nNESTED HELD-OUT RESULTS (same outer folds)\n'+summary[cols].to_string(index=False,float_format=lambda x:f'{x:.4f}')); print('\nOUTER SELECTED OVERALL\n'+choices[choices.detector=='Harmonic overall'][['outer_fold','feature','limit','inner_feasible','held_PD','held_PFA']].to_string(index=False))
    print(f'\n{len(META)} raw scores ({sum(META.family!="control")} harmonic, {sum(META.family=="control")} controls); saved to {OUT}; elapsed {time.perf_counter()-start:.2f} s'); print('Training-development only. No fusion or final threshold changes; validation/test untouched.')
    if not a.no_show: plt.show()
    else: plt.close('all')

if __name__=='__main__':main()
