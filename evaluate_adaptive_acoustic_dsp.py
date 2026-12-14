"""One-run exploratory DSP extension: exact V1 input interventions, background
calibration, linear-frequency PCEN and fixed harmonic/spectral fusion.
Run from acoustic-drone-dsp root beside previous scripts. No ML fitting/downloads.
All five domains are already examined; none is a blind test of these variants.
"""
import argparse, hashlib, inspect, json, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import stft
from scipy.signal import lfilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import diagnose_v1_transfer as diag
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/adaptive_acoustic_dsp'
FS=22050; EPS=1e-20; ALPHA=.05
DOMAINS=diag.DOMAINS
PCEN=dict(alpha=.98,delta=2.,r=.5,tau=.2,eps=1e-12)
BASE=['V1','Harmonic','high_original','high_log','high_relative','pcen_high','pcen_mid']
FUSIONS={'harmonic_bg_high':('Harmonic','high_original'), 'harmonic_relative':('Harmonic','high_relative'), 'harmonic_pcen':('Harmonic','pcen_high')}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):return diag.sha(p)
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')

def power(x):
    f,t,z=stft(x,FS,window='hann',nperseg=1024,noverlap=768,boundary=None,padded=False)
    return f,t,np.abs(z)**2

def pcen(p,hop=256):
    """PCEN on linear-frequency STFT power, fixed settings. First-frame init."""
    b=1-np.exp(-hop/(FS*PCEN['tau']))
    m,_=lfilter([b],[1,-(1-b)],p,axis=-1,zi=(1-b)*p[:,:1])
    return ((p/(PCEN['eps']+m)**PCEN['alpha']+PCEN['delta'])**PCEN['r']-PCEN['delta']**PCEN['r'])

def spectral(f,t,p):
    # Same time support for all new controls; omit initial 200 ms.
    use=t>=.2; req(use.any(),'No post-initialization frames')
    high=(f>=4500)&(f<=6500);mid=(f>=500)&(f<=1500)
    h=p[high].sum(0);total=p.sum(0);q=pcen(p)
    return dict(high_log=float(np.median(10*np.log10(h[use]+EPS))),
                high_relative=float(np.median(h[use]/(total[use]+EPS))),
                pcen_high=float(np.median(q[high][:,use].mean(0))),
                pcen_mid=float(np.median(q[mid][:,use].mean(0))))

def threshold(s):
    s=np.sort(np.asarray(s,float));req(len(s)>0,'Empty calibration')
    return float(s[max(0,len(s)-int(np.floor(ALPHA*len(s)+1e-12))-1)])

def calibrate(q,s,mode):
    neg=q.label.ne('drone').to_numpy();bg=q.stratum.isin(['background','real_background']).to_numpy();mask=neg if mode=='all_negatives' else neg&bg
    req(mask.any(),'Missing calibration negatives')
    details=[]
    for st in sorted(q.loc[mask,'stratum'].unique()):
        ix=mask&q.stratum.eq(st).to_numpy();v=threshold(s[ix]);details.append(dict(stratum=st,threshold=v,windows=int(ix.sum()),groups=int(q.loc[ix,'group'].nunique())))
    v=max(z['threshold'] for z in details)
    req(all(np.mean(s[mask&q.stratum.eq(z['stratum']).to_numpy()]>v)<=ALPHA+1e-12 for z in details),'Calibration target failed')
    return v,details

def normalization(q,cols):
    # Only ordinary negative calibration recordings define center and scale.
    bg=q[q.label.ne('drone')&q.stratum.isin(['background','real_background'])];req(len(bg)>0,'No ordinary calibration background')
    result={}
    for c in cols:
        x=bg[c].to_numpy(float);lo,med,hi=np.quantile(x,[.25,.5,.75]);scale=max(float((hi-lo)/1.349),float(np.std(x))*.1,1e-9)
        result[c]=(float(med),scale)
    return result

def fused(q,norm,cols):
    return np.mean([np.clip((q[c].to_numpy(float)-norm[c][0])/norm[c][1],-20,20) for c in cols],axis=0)

def metrics(q):
    y=q.label.eq('drone').to_numpy();p=q.decision.to_numpy(bool);s=q.score.to_numpy(float)
    n=int(y.sum());m=len(y)-n;pd_=float(p[y].mean()) if n else np.nan;pf=float(p[~y].mean()) if m else np.nan
    av=[];wt=[];ceil=[]
    for _,z in q.groupby('fold'):
        yy=z.label.eq('drone').to_numpy();ss=z.score.to_numpy(float);w=int(yy.sum())*int((~yy).sum())
        if w:av.append(diag.auc(yy,ss));wt.append(w);ceil.append(diag.metric(yy,ss)['PD_at_PFA5_descriptive'])
    g=q.groupby(['label','group']).decision.mean();return dict(windows=len(q),groups=q.group.nunique(),TP=int(p[y].sum()),FP=int(p[~y].sum()) if m else np.nan,PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,AUC_fold_weighted=float(np.average(av,weights=wt)) if wt else np.nan,PD5_fold_descriptive=float(np.average(ceil,weights=wt)) if wt else np.nan,PD_group_macro=float(g.loc['drone'].mean()) if n else np.nan,PFA_group_macro=float(g.loc[[k for k in g.index.get_level_values(0).unique() if k!='drone']].mean()) if m else np.nan)

def campaign(q):
    pred=[];bundles=[]
    def add(z,arm,mode,score,t):
        a=z[['domain','filename','group','label','stratum','fold']].copy();a['arm']=arm;a['mode']=mode;a['score']=score;a['threshold']=t;a['decision']=score>t;pred.append(a)
    for d,local in q.groupby('domain',sort=False):
        for c in ['V1','Harmonic','high_original']:
            add(local,c,'original_zero',local[c].to_numpy(),0.)
        if local.label.eq('drone').all():continue
        for k in sorted(local.fold.unique()):
            cal=local[local.fold!=k];ev=local[local.fold==k]
            req(not set(cal.group)&set(ev.group),'Group overlap')
            norm=normalization(cal,sorted(set(sum((list(v) for v in FUSIONS.values()),[]))))
            for arm in BASE+list(FUSIONS):
                if arm in FUSIONS:
                    sc=fused(cal,norm,FUSIONS[arm]);se=fused(ev,norm,FUSIONS[arm]);pars={c:norm[c] for c in FUSIONS[arm]}
                else:sc=cal[arm].to_numpy(float);se=ev[arm].to_numpy(float);pars={}
                for mode in ('ordinary_background','all_negatives'):
                    th,detail=calibrate(cal,sc,mode);add(ev,arm,mode,se,th)
                    bundles.append(dict(domain=d,fold=int(k),arm=arm,mode=mode,threshold=th,normalization=pars,calibration=detail,cal_groups=sorted(cal.group.astype(str).unique()),eval_groups=sorted(ev.group.astype(str).unique())))
    p=pd.concat(pred,ignore_index=True);m=[];c=[];groups=[]
    for (d,a,mode),z in p.groupby(['domain','arm','mode'],sort=False):
        m.append(dict(domain=d,arm=a,mode=mode,**metrics(z)))
        for st,v in z.groupby('stratum'):
            c.append(dict(domain=d,arm=a,mode=mode,stratum=st,label=v.label.iloc[0],windows=len(v),groups=v.group.nunique(),positive_rate=float(v.decision.mean())))
        for (g,st),v in z.groupby(['group','stratum']):groups.append(dict(domain=d,arm=a,mode=mode,group=g,stratum=st,windows=len(v),positive_rate=float(v.decision.mean())))
    return p,pd.DataFrame(m),pd.DataFrame(c),pd.DataFrame(groups),bundles

def ablations(data,ctx):
    # Intervene on actual extractor inputs, using a fixed ITU background median.
    # Not literal deletion of a logic branch: original frozen formula is rerun.
    ev=ctx['ev'];freeze=ev.freeze;cfg=ctx['cfg']['base'];src=inspect.getsource(freeze.margins)
    v,r,p,m=data['ITU'];bg=v.label.ne('drone').to_numpy();med={ns:{k:float(np.median(x[bg])) for k,x in z.items()} for ns,z in [('raw',r),('prep',p)]}
    def family(ns,k):
        a=k.lower()
        if ('4500' in a and '6500' in a) or a.startswith('high_'):return 'high_band'
        if a.startswith('mid_') or ('500' in a and 'relative' in a):return 'mid_band'
        if 'mean8' in a or 'harmonic' in a:return 'harmonic'
        if 'wave ' in a or 'acf' in a:return 'acf'
        if 'hard_' in a or 'temporal' in a:return 'temporal'
        return None
    keys={fam:[(ns,k) for ns,z in [('raw',r),('prep',p)] for k in z if family(ns,k)==fam] for fam in ['high_band','mid_band','harmonic','acf','temporal']}
    req(all(keys.values()),'Could not identify all V1 input families: '+str(keys))
    out=[];effect=[];scores=[]
    for d,(v,r,p,m) in data.items():
        y=v.label.eq('drone').to_numpy();base=np.asarray(m['Overall'],float);idx=np.arange(len(v))
        z=freeze.margins(r,p,idx,cfg);np.testing.assert_allclose(z['Overall'],base,rtol=1e-10,atol=1e-8)
        for fam,kk in [('original',[])]+list(keys.items()):
            rr=dict(r);pp=dict(p)
            for ns,k in kk:
                dst=rr if ns=='raw' else pp
                req(k in dst,'Missing intervention input '+str(k));dst[k]=np.full(len(v),med[ns][k])
            zz=freeze.margins(rr,pp,idx,cfg);s=np.asarray(zz['Overall'],float);req(np.isfinite(s).all(),'Nonfinite intervention')
            out.append(dict(domain=d,intervention=fam,**diag.metric(y,s),delta_AUC=diag.auc(y,s)-diag.auc(y,base),fraction_score_changed=float((~np.isclose(s,base,rtol=1e-10,atol=1e-8)).mean())))
            for name in zz:
                before=np.asarray(z[name]);after=np.asarray(zz[name]);effect.append(dict(domain=d,intervention=fam,margin=name,changed_fraction=float((~np.isclose(before,after,rtol=1e-10,atol=1e-8)).mean()),median_absolute_change=float(np.median(np.abs(before-after)))))
            a=v[['filename','label','group','stratum']].copy();a['domain']=d;a['intervention']=fam;a['score']=s;scores.append(a)
    return pd.DataFrame(out),pd.DataFrame(effect),pd.concat(scores,ignore_index=True),src,keys,med

def load(args):
    import analyze_cross_dataset_failures as old
    import analyze_signal_root_causes as prior
    import evaluate_receiver_sensitivity as receiver
    import optimize_dsp_all_domains as opt
    h={};check=lambda p,z=None:diag.checked(p,h,z)
    for mod in (old,prior,receiver,opt,diag):check(Path(mod.__file__))
    check(Path(__file__));olddata=old.load_all();ctx=receiver.load_context(args);ev=ctx['ev'];ex=ctx['ex'];plan=ctx['plan'];cfg=ctx['cfg'];check(Path(ev.freeze.__file__));check(Path(ex.__file__))
    for p,z in ctx['h'].items():check(p,z)
    f=diag.FIFTH;done=diag.read(check(f/'completed.json'));proto=diag.read(check(f/'protocol.json',done['protocol_sha256']));req(proto['no_target_fit'] is True,'Fifth protocol')
    for name in ('manifest.csv','decisions_scores.csv','pcm_counts.npy'):check(f/name,done['outputs_sha256'][name])
    for p,z in proto['inputs_sha256'].items():check(ROOT/p,z)
    v5=pd.read_csv(f/'manifest.csv');s5=pd.read_csv(f/'decisions_scores.csv');req(v5.filename.tolist()==s5.filename.tolist(),'Fifth row identity')
    for k in ('label','group','stratum','waveform_sha256'):req(v5[k].equals(s5[k]),'Fifth metadata '+k)
    pcm=np.load(f/'pcm_counts.npy',mmap_mode='r',allow_pickle=False);req(pcm.shape==(716,FS),'Fifth PCM shape')
    def fifth_get(i):
        a=pcm[i];req(hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==v5.waveform_sha256.iloc[i],'Fifth waveform hash');return a
    q=[];gain=[];data={}
    for d in DOMAINS:
        if d=='UaVirBASE':v=v5;S=pd.DataFrame({k:s5['score::'+k] for k in diag.MODELS});get=fifth_get
        else:v,_,S,_=olddata[d];get=prior.audio_loader(d,v,old)
        v=v.reset_index(drop=True);S=S.reset_index(drop=True);raw=[];prep=[];features=[];start=time.perf_counter()
        for i in range(len(v)):
            x=get(i).astype(float)/32768.;r,p=ex.extract(x,plan);raw.append(r);prep.append(p);ff,tt,P=power(x);feat=spectral(ff,tt,P);features.append(feat)
            for db in (-12,12):
                pert=spectral(ff,tt,P*10**(db/10));gain.append(dict(domain=d,filename=v.filename.iloc[i],label=v.label.iloc[i],stratum=v.stratum.iloc[i],group=v.group.iloc[i],gain_db=db,**{k:pert[k]-feat[k] for k in feat}))
            if (i+1)%100==0 or i+1==len(v):print(f'{d}: {i+1}/{len(v)} verified, DSP + PCEN ({time.perf_counter()-start:.1f}s)',flush=True)
        R={k:np.asarray(z,float) for k,z in pd.DataFrame(raw).items()};P={k:np.asarray(z,float) for k,z in pd.DataFrame(prep).items()};M,_=ev.predict_all(cfg,R,P)
        for k in diag.MODELS:np.testing.assert_allclose(M['Overall' if k=='V1' else k],S[k],rtol=1e-10,atol=1e-8,err_msg=d+' '+k+' parity')
        data[d]=(v,R,P,M);a=v[['filename','label','group','stratum']].copy();a.insert(0,'domain',d);a['V1']=M['Overall'];a['Harmonic']=M['Harmonic'];a['high_original']=M['high_absolute_all'];a['fold']=opt.folds(a) if not a.label.eq('drone').all() else 0
        q.append(pd.concat([a,pd.DataFrame(features)],axis=1));print(d+' original V1/component parity: PASS',flush=True)
    for p,z in old.H.items():check(p,z)
    q=pd.concat(q,ignore_index=True);req(len(q)==2854 and not q.duplicated(['domain','filename']).any(),'Inventory');req(np.isfinite(q[BASE].to_numpy()).all(),'Nonfinite feature')
    return q,pd.DataFrame(gain),data,ctx,h

def figures(q,m,c,ab,eff,gain,out):
    binary=[d for d in DOMAINS if d!='DDL']; arms=BASE+list(FUSIONS)
    def heat(table,index,columns,value,name,title):
        a=table.pivot(index=index,columns=columns,values=value).reindex(columns=binary);fig,ax=plt.subplots(figsize=(10,max(4,len(a)*.42+1.5)),layout='constrained');im=ax.imshow(np.ma.masked_invalid(a.to_numpy(float)),aspect='auto',vmin=0,vmax=1,cmap='viridis');ax.set_xticks(range(len(a.columns)),a.columns);ax.set_yticks(range(len(a)),a.index);ax.set_title(title)
        for i in range(len(a)):
            for j in range(len(a.columns)):
                v=a.iloc[i,j];ax.text(j,i,f'{v:.3f}' if np.isfinite(v) else 'N/A',ha='center',va='center',color='white' if not np.isfinite(v) or v<.55 else 'black',fontsize=8)
        fig.colorbar(im,ax=ax);fig.savefig(out/name,dpi=150);plt.close(fig)
    heat(ab,'intervention','domain','AUC','01_v1_input_ablation.png','V1 input-family neutralization (ITU background median)')
    f=m[m['mode']=='all_negatives'];heat(f,'arm','domain','AUC_fold_weighted','02_feature_auc.png','Fixed features & fusion | held-group AUC')
    heat(f,'arm','domain','PD','03_calibrated_PD.png','Held-group detection | all-negative calibration')
    heat(f,'arm','domain','PFA','04_calibrated_PFA.png','Held-group false alarms | all-negative calibration')
    fig,ax=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for a,d in zip(ax.ravel(),binary):
        z=m[(m.domain==d)&(m.arm=='V1')];xx=np.arange(len(z));a.bar(xx-.18,z.PD,.36,label='PD');a.bar(xx+.18,z.PFA,.36,label='PFA');a.set_xticks(xx,z['mode']);a.axhline(.05,ls=':',color='k');a.set(title=d,ylim=(0,1));a.tick_params(axis='x',rotation=18);a.legend()
    fig.savefig(out/'05_v1_calibration.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for a,d in zip(ax.ravel(),binary):
        z=c[(c.domain==d)&(c['mode']=='all_negatives')&c.arm.isin(['V1','Harmonic','high_original','pcen_high','harmonic_bg_high','harmonic_pcen'])];z.pivot(index='stratum',columns='arm',values='positive_rate').plot.bar(ax=a,rot=20);a.set(title=d,ylim=(0,1),ylabel='Positive decision fraction');a.legend(fontsize=7)
    fig.savefig(out/'06_interference_conditions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    for a,k in zip(ax.ravel(),['high_log','high_relative','pcen_high','pcen_mid']):
        z=gain.groupby(['domain','gain_db'])[k].median().unstack();z.plot.bar(ax=a,rot=20);a.set(title=k,ylabel='Median score change (native units)');a.axhline(0,color='k',lw=.8)
    fig.savefig(out/'07_gain_stress.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for a,d in zip(ax.ravel(),binary):
        z=q[q.domain==d];y=z.label.eq('drone').to_numpy()
        for k in BASE:
            fp,tp=diag.roc(y,z[k]);a.plot(fp,tp,label=k)
        a.plot([0,1],[0,1],':',color='gray');a.axvline(.05,ls='--',color='gray');a.set(title=d,xlabel='PFA',ylabel='PD',xlim=(0,1),ylim=(0,1));a.legend(fontsize=7)
    fig.savefig(out/'08_fixed_feature_roc.png',dpi=150);plt.close(fig)

def selftest():
    t=np.arange(FS)/FS;x=.01*np.sin(2*np.pi*5000*t);f,tt,p=power(x);a=spectral(f,tt,p);b=spectral(f,tt,100*p);assert abs(b['high_log']-a['high_log']-20)<1e-6;assert abs(a['high_relative']-b['high_relative'])<1e-8;assert np.isfinite(list(spectral(f,tt,np.zeros_like(p)).values())).all();assert threshold([1,1,1,1])==1
    # PCEN recurrence checked against explicit iteration.
    z=np.array([[1.,2.,3.,1.]]);rate=1-np.exp(-256/(FS*PCEN['tau']));mm=z.copy()
    for i in range(1,z.shape[1]):mm[:,i]=(1-rate)*mm[:,i-1]+rate*z[:,i]
    np.testing.assert_allclose(pcen(z),((z/(PCEN['eps']+mm)**PCEN['alpha']+PCEN['delta'])**PCEN['r']-PCEN['delta']**PCEN['r']))
    rows=[]
    for d in DOMAINS:
        for k in range(3):
            for label in (['drone'] if d=='DDL' else ['drone','background']):
                for i in range(3):
                    value=(2 if label=='drone' else -2)+i*.1+k*.01;rows.append(dict(domain=d,filename=f'{k}-{label}-{i}',label=label,stratum=label,group=f'{k}-{label}',fold=k,**{n:value for n in BASE}))
    q=pd.DataFrame(rows);p,m,c,g,b=campaign(q);assert m[m.domain=='DDL'].PFA.isna().all();assert all(not(set(z['cal_groups'])&set(z['eval_groups'])) for z in b);assert m[(m.domain!='DDL')&(m['mode']=='all_negatives')].PD.eq(1).all();assert np.allclose(m[(m.domain!='DDL')&(m['mode']=='all_negatives')].PFA,1/9) # shifted held-out negatives exceed calibration max
    ab=pd.DataFrame([dict(domain=d,intervention='high_band',AUC=.5) for d in DOMAINS]);gain=pd.DataFrame([dict(domain=d,gain_db=g,**{k:0 for k in ['high_log','high_relative','pcen_high','pcen_mid']}) for d in DOMAINS for g in [-12,12]])
    with tempfile.TemporaryDirectory() as d:figures(q,m,c,ab,pd.DataFrame(),gain,Path(d));assert len(list(Path(d).glob('*.png')))==8
    print('Synthetic PCEN recurrence, gain, silence, calibration ties, group isolation, DDL and 8 figures: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--threads',type=int,default=4);args=ap.parse_args();selftest()
    if args.self_test:return
    req(not OUT.exists(),'Output exists; preserve or rename it before re-running');start=time.perf_counter();q,gain,data,ctx,h=load(args);ab,eff,abscore,source,keys,med=ablations(data,ctx);p,m,c,g,b=campaign(q)
    OUT.mkdir(parents=True,exist_ok=False)
    for name,t in dict(features=q,gain_stress=gain,v1_ablation=ab,ablation_margin_effects=eff,ablation_window_scores=abscore,window_decisions=p,metrics=m,condition_rates=c,group_rates=g,group_folds=q[['domain','group','fold']].drop_duplicates()).items():t.to_csv(OUT/(name+'.csv'),index=False)
    (OUT/'actual_freeze_margins_source.txt').write_text(source,encoding='utf-8');write(OUT/'ablation_inputs.json',dict(keys=keys,itu_background_medians=med));write(OUT/'calibration_bundles.json',b);figures(q,m,c,ab,eff,gain,OUT)
    for path,z in h.items():req(sha(path)==z,'Input changed '+str(path))
    write(OUT/'provenance.json',dict(scope='exploratory all five previously examined domains; no new ML; no source changes',pcen=PCEN,pcen_scope='linear frequency STFT power; independent 1s clips; first frame initialization; omit first 200ms; not continuous streaming or paper reproduction',calibration='three group-held-out folds; other folds supply labelled background calibration; all-negative or ordinary-background only; no target score tuning on evaluation groups',fusion='fixed equal weights, clipped robust standardized scores, background-only center and scale',ablation='original freeze.margins rerun with selected raw/prepared inputs clamped to ITU background median; intervention not literal branch removal',gain='power-domain digital gain stress without clipping, not actual microphone simulation',inputs={str(k):v for k,v in h.items()},outputs={p.name:sha(p) for p in OUT.iterdir()}))
    print('\nACTUAL V1 MARGIN FUNCTION\n'+source);print('\nABLATION INPUTS\n'+json.dumps(keys,indent=2));print('\nV1 INTERVENTIONS\n'+ab.round(4).to_string(index=False));print('\nCALIBRATED METRICS\n'+m[['domain','arm','mode','PD','PFA','BA','AUC_fold_weighted']].round(4).to_string(index=False));print('\nCONDITION RATES\n'+c[(c['mode']=='all_negatives')&c.arm.isin(['V1','Harmonic','high_original','pcen_high','harmonic_bg_high','harmonic_pcen'])].round(4).to_string(index=False));print(f'\nSaved {OUT}; {time.perf_counter()-start:.1f}s. Original inputs unchanged.',flush=True)

if __name__=='__main__':main()
