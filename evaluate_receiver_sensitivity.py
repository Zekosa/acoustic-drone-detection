"""Svanstrom receiver-chain sensitivity: frozen 35-policy stereo and resampling comparison.
Run from repository root. Read-only source audio and existing archives. No fitting or tuning.
The archived mono decisions are reused only after bit-exact reconstruction of all PCM clips.
"""
import argparse, io, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from scipy.stats import rankdata
import evaluate_external_svanstrom as base
from evaluate_external_svanstrom import (ROOT, DATA, OLD, INTERNAL, PRIMARY, CLASSES,
    INTERNAL_PROTOCOL, MANIFEST_HASH, audit_external, audio, require, sha, read, write,
    add, verify, vote_margin, strict_bool, HASHES)

OUT=ROOT/'results/external_svanstrom_receiver_sensitivity'
ARCHIVE=base.OUT
ARCHIVE_PROTOCOL='91c54d8e54ca0cf9e3ebaa9e59dc185bef046f21314e6bbf693778f7c325d941'
BANDS=[(0,80),(80,500),(500,1500),(1500,3000),(3000,5500),(5500,6500),(6500,10000)]
NATIVE=44100; TARGET=22050

def load_context(a):
    import torch,joblib
    import evaluate_final_test as old
    import finalize_gradient_boosting_validation as gb
    import finalize_cnn_validation as c
    import finalize_itu_cnn_validation as itu
    import finalize_hybrid_cnn_validation as hy
    torch.set_num_threads(a.threads);t0=time.perf_counter();h={};ev=old.ev;ex=old.ex;lv=old.lv;sv=old.sv;rf=old.rf
    def bundle(path,kind=None):
        add(h,path,HASHES.get(kind));b=read(path);require(b['test_access'] is False,'Invalid freeze access flag')
        for k,v in b.get('inputs_sha256',b.get('source_sha256',{})).items():add(h,ROOT/k,v)
        return b
    def selected(folder,key,winner,path):
        p=folder/'selection.json';add(h,p);s=read(p);require(s[key]==winner and s['config_sha256']==sha(path),'Selection mismatch: '+key);return s
    def neural(mod,kind,key,winner):
        b=bundle(mod.CFG,kind);s=selected(mod.OUT,key,winner,mod.CFG);add(h,mod.OUT/'freeze.sha256');require((mod.OUT/'freeze.sha256').read_text().strip()==sha(mod.CFG),'Neural freeze SHA mismatch');require(b['torch']==str(torch.__version__),'Torch mismatch')
        if 'numpy' in b:require(b['numpy']==np.__version__ and b['librosa']==itu.b.librosa.__version__,'Frontend version mismatch')
        require([r['fold'] for r in b['rotations']]==list(range(1,6)),'Rotation identity')
        for p,v in b['checkpoint_sha256'].items():add(h,mod.OUT/p,v)
        return b
    # Original frozen configurations and verified validation parity.
    cfg,lm,sm,fm,plan,h0=old.preflight();
    for p,v in h0.items():add(h,p,v)
    lp=lv.OUT/'frozen_logistic_candidates.json';lb=bundle(lp,'Logistic');logmodels=lb['models']
    sb=bundle(sv.OUT/'frozen_svm_candidates.json','SVM');svmodels={n:sv.canonical(m) for n,m in sb['models'].items()}
    gc=gb.OUT/'frozen_gb_candidates.json';gbcfg=bundle(gc,'GB');gs=selected(gb.OUT,'selected_gb','GB_final_pool',gc);artifact=gb.OUT/'frozen_gb_models.joblib';add(h,artifact,gbcfg['artifact_sha256']);require(gs['artifact_sha256']==sha(artifact) and gbcfg['sklearn_version']==gb.base.sklearn.__version__,'GB artifact/version mismatch');gbmodels=joblib.load(artifact)
    require(set(gbmodels)==set(gbcfg['models']),'GB candidate mismatch')
    for n,cs in gbmodels.items():
        records=gbcfg['models'][n]['components'];require(len(cs)==len(records)==5,'GB component count')
        for (e,cols,th),r in zip(cs,records):require([list(k) for k in cols]==r['features'] and th==r['threshold'] and gb.gb.nodes(e)==r['nodes'],'GB component mismatch')
    cc=neural(c,'CNN','selected_cnn','Depth4_cal2');ic=neural(itu,'ITU','selected_itu','ITU_argmax');hc=neural(hy,'Hybrid','selected_hybrid','Hybrid_cal2')
    rfs={};excluded=[]
    for folder in (rf.OUT,ROOT/'results/ml_random_forest_optimization'):
        p=folder/'provisional_models.json'
        if not p.is_file():excluded.append(str(p.relative_to(ROOT)));continue
        b=bundle(p);require(b['validation_access'] is False,'RF provenance mismatch')
        for n,m in b['models'].items():require(n not in rfs,'Duplicate RF name '+n);rfs[n]=m
    require('RF_pool4' in rfs and rfs['RF_pool4']==fm,'Original RF mismatch')
    # Audit previous test archive, but do not use its outcomes to select candidates.
    complete=OLD/'completed.json';protocol=OLD/'evaluation_protocol.json';require(complete.is_file(),'Run original evaluate_final_test.py first (if not already completed)');add(h,complete);done=read(complete);add(h,protocol,done['protocol_sha256']);op=read(protocol)
    require(done['clips']==824 and done['groups']==13 and op['partition']=='test' and op['revision']==ex.base.REVISION,'Previous test provenance')
    require(op['dsp_config']==cfg and op['logistic']==lm and op['svm']==sm and op['random_forest']==fm,'Original frozen config mismatch')
    for n in ['test_features.csv','test_decisions.csv']:add(h,OLD/n,done['outputs_sha256'][n])
    # Explicit model inventory before scoring.
    cnnnames=list(c.SPECS);itunames=['ITU_'+p for p in itu.POLICIES];hynames=list(hy.NAMES)
    families={**{n:'DSP' for n in ev.NAMES},**{n:'Logistic' for n in logmodels},**{n:'SVM' for n in svmodels},**{n:'RF' for n in rfs},**{n:'GB' for n in gbmodels},**{n:'CNN' for n in cnnnames},**{n:'ITU reference' for n in itunames},**{n:'Hybrid' for n in hynames}}
    require(len(families)==sum(map(len,[ev.NAMES,logmodels,svmodels,rfs,gbmodels,cnnnames,itunames,hynames])),'Duplicate model names')
    require(len(families)==35 and not excluded,'Expected all 35 policies from the previous benchmark')
    # Require the exact prior protocol and its checksummed reference metrics.
    p=INTERNAL/'completed.json';add(h,p);finished=read(p);require(finished['protocol_sha256']==INTERNAL_PROTOCOL and finished['models']==35,'Internal benchmark provenance')
    add(h,INTERNAL/'protocol.json',INTERNAL_PROTOCOL)
    prior=read(INTERNAL/'protocol.json');require(prior['families']==families,'Frozen model inventory changed')
    for k,z in prior['inputs_sha256'].items():add(h,ROOT/k,z)
    p=INTERNAL/'test_metrics.csv';add(h,p,finished['outputs_sha256']['test_metrics.csv']);internal=pd.read_csv(p).set_index('model');require(set(internal.index)==set(families),'Internal metrics mismatch')
    return locals()


def run_channel(ctx,v,pcms):
    torch,ev,ex,lv,sv,rf,gb,c,itu,hy=[ctx[k] for k in ('torch','ev','ex','lv','sv','rf','gb','c','itu','hy')]
    plan,lb,gbmodels,rfs,cfg,logmodels,svmodels,gbcfg,cc,ic,hc,families,cnnnames,itunames,hynames=[ctx[k] for k in ('plan','lb','gbmodels','rfs','cfg','logmodels','svmodels','gbcfg','cc','ic','hc','families','cnnnames','itunames','hynames')]
    raw={n:np.empty(len(v)) for n in plan};prep={n:np.empty(len(v)) for n in ex.audit.CANDIDATES};vals={**raw,**prep};flat_specs=[tuple(s) for s in lb['feature_specs']]
    for s in flat_specs:vals[gb.fl.name(s)]=np.empty(len(v))
    wanted=list(dict.fromkeys([tuple(k) for cs in gbmodels.values() for _,cols,_ in cs for k in cols]+[tuple(k) for m in rfs.values() for k in m['features'] if isinstance(k,list)]))
    cache={k:k[1] for k in gb.SIX if k[1] in vals};missing=[k for k in wanted if k not in cache];Z=np.empty((len(v),len(wanted)));extra_ix=[wanted.index(k) for k in missing]
    X={'mel':np.empty((len(v),128,83),np.float32),'filtered':np.empty((len(v),128,83),np.float32)};I=np.empty((len(v),128,32),np.float32)
    for j,pcm in enumerate(pcms):
        x=pcm.astype(np.float64)/32768
        rr,pp=ex.extract(x,plan);ff=lv.extract_selected(x,flat_specs)
        for k,z in {**rr,**pp,**ff}.items():vals[k][j]=z
        if missing:Z[j,extra_ix]=gb.extract(x,missing)
        X['mel'][j]=c.b.logmel(x);X['filtered'][j]=c.dual.acf(x,True);I[j]=hy.frontend(pcm,'ITU')
        if (j+1)%50==0 or j+1==len(v):print(f'Channel raw features and CNN maps {j+1}/{len(v)}',flush=True)
    for k,n in cache.items():
        if k in wanted:Z[:,wanted.index(k)]=vals[n]
    require(np.isfinite(Z).all() and all(np.isfinite(q).all() for q in vals.values()),'Nonfinite features');print('External feature finiteness: PASS',flush=True)
    margins,dec=ev.predict_all(cfg,raw,prep);scores={'V1':margins['Overall'],'Recovery4':np.maximum(margins['Overall'],np.minimum(margins['Temporal'],margins['mid_relative_above500_all']))};scores['Both4_primary']=scores['Recovery4'].copy()
    for n,m in logmodels.items():scores[n]=lv.score(vals,m)-m['threshold'];dec[n]=scores[n]>0
    for n,m in svmodels.items():scores[n]=sv.score(m,vals)-m['threshold'];dec[n]=scores[n]>0
    for n,m in rfs.items():
        A=np.column_stack([Z[:,wanted.index(tuple(k))] if isinstance(k,list) else vals[k] for k in m['features']]);scores[n]=rf.portable_score(m,A)-m['threshold'];dec[n]=scores[n]>0
    for n,cs in gbmodels.items():scores[n]=gb.ensemble_margin(cs,Z,wanted,gbcfg['models'][n]['settings']['vote']);dec[n]=scores[n]>0
    # All rotations and policies reuse frozen margins; no test label passed to any predictor.
    rotations={n:[] for n in cnnnames+itunames+hynames}
    for r in cc['rotations']:
        z={k:c.infer(X,torch.load(c.OUT/p,map_location='cpu',weights_only=True)) for k,p in r['checkpoints'].items()}
        for n,cf in r['candidates'].items():rotations[n].append(c.margin(z,cf))
        print(f'CNN external rotation {r["fold"]}/5 complete',flush=True)
    for r in ic['rotations']:
        z=itu.infer(I,torch.load(itu.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for p in itu.POLICIES:rotations['ITU_'+p].append(z-r['thresholds'][p])
        print(f'ITU receiver rotation {r["fold"]}/5 complete',flush=True)
    for r in hc['rotations']:
        z=hy.infer(I,torch.load(hy.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for l,n in zip(hy.LIMITS,hy.NAMES):rotations[n].append(z-r['thresholds'][str(int(100*l))])
        print(f'Hybrid receiver rotation {r["fold"]}/5 complete',flush=True)
    for n,m in rotations.items():scores[n]=vote_margin(m);dec[n]=scores[n]>0
    require(set(dec)==set(families),'Model inventory mismatch');require(all(np.isfinite(z).all() and np.array_equal(z>0,dec[n]) for n,z in scores.items()),'Score/decision mismatch')
    return dec,scores


def run_direct(ctx,I):
    torch,itu,hy,ic,hc,itunames,hynames=[ctx[k] for k in ('torch','itu','hy','ic','hc','itunames','hynames')]
    rotations={n:[] for n in itunames+hynames}
    for r in ic['rotations']:
        z=itu.infer(I,torch.load(itu.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for p in itu.POLICIES:rotations['ITU_'+p].append(z-r['thresholds'][p])
        print(f'ITU receiver rotation {r["fold"]}/5 complete',flush=True)
    for r in hc['rotations']:
        z=hy.infer(I,torch.load(hy.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for l,n in zip(hy.LIMITS,hy.NAMES):rotations[n].append(z-r['thresholds'][str(int(100*l))])
        print(f'Hybrid receiver rotation {r["fold"]}/5 complete',flush=True)
    scores={n:vote_margin(m) for n,m in rotations.items()}
    return {n:z>0 for n,z in scores.items()},scores


def pcm16(x):
    z=np.rint(x*32768)
    return np.clip(z,-32768,32767).astype(np.int16)


def trim_stereo(fs,x):
    require(fs==NATIVE and x.dtype==np.int16 and x.ndim==2 and x.shape[1]==2,'Unexpected original stereo format')
    n=10*fs;require(abs(len(x)-n)<=round(.01*fs),'Original duration outside audited tolerance')
    x=x.astype(np.float64)/32768
    return np.pad(x[:n],((0,max(0,n-len(x))),(0,0)))


def power_db(p):return 10*np.log10(max(float(p),1e-24))
def ratio_db(p,q):return power_db(p)-power_db(q)

def psd(x,fs):
    n=4096 if fs==NATIVE else 2048
    return signal.welch(x,fs=fs,nperseg=n,noverlap=n//2,window='hann',detrend='constant')

def band(f,p,lo,hi):
    return float(np.sum(p[(f>=lo)&(f<hi)])*(f[1]-f[0]))


def acf_signature(x,fs):
    # Diagnostic only, not the frozen ACF feature: bandpass, normalized linear ACF,
    # common lag grid in seconds to compare the same 170–350 Hz search range.
    sos=signal.butter(4,[80,6500],btype='bandpass',fs=fs,output='sos')
    z=signal.sosfiltfilt(sos,x);z-=z.mean()
    r=signal.correlate(z,z,mode='full',method='fft')[len(z)-1:]
    grid=np.arange(1/350,1/170,1/NATIVE)
    if r[0]<=1e-20:return np.zeros(len(grid))
    return np.interp(grid*fs,np.arange(len(r)),r/r[0])


def signal_diagnostics(native,down):
    # native/down are aligned one-second float arrays, down is actual quantized PCM.
    f,p=psd(native,NATIVE);g,q=psd(down,TARGET)
    require(np.allclose(f[:len(g)],g),'Physical frequency grids differ')
    r=dict(native_rms_dbfs=power_db(np.mean(native**2)),down_rms_dbfs=power_db(np.mean(down**2)),
           removed_band_fraction=band(f,p,11025,22051)/max(band(f,p,0,22051),1e-24))
    for lo,hi in BANDS:r[f'band_{lo}_{hi}_delta_db']=ratio_db(band(g,q,lo,hi),band(f,p,lo,hi))
    ix=(g>=170)&(g<=350); ff=g[ix];a=p[:len(g)][ix];b=q[ix]
    r['peak_170_350_shift_hz']=float(ff[np.argmax(b)]-ff[np.argmax(a)])
    r['peak_170_350_delta_db']=ratio_db(b.max(),a.max())
    a=acf_signature(native,NATIVE);b=acf_signature(down,TARGET)
    r['acf_profile_mae']=float(np.mean(np.abs(a-b)));r['acf_peak_delta']=float(b.max()-a.max())
    return r


def stereo_diagnostics(l,r):
    m=(l+r)/2;pl=np.mean(l*l);pr=np.mean(r*r);pm=np.mean(m*m)
    l0=l-l.mean();r0=r-r.mean();den=np.linalg.norm(l0)*np.linalg.norm(r0)
    # Cancellation relative to the average channel power, not to an arbitrary reference.
    z=dict(left_rms_dbfs=power_db(pl),right_rms_dbfs=power_db(pr),mono_rms_dbfs=power_db(pm),
           left_right_gain_db=ratio_db(pl,pr),mono_vs_mean_channel_db=ratio_db(pm,(pl+pr)/2),
           correlation=float(np.dot(l0,r0)/den) if den>1e-20 else np.nan,
           identical_channels=bool(np.array_equal(l,r)))
    f,lp=psd(l,NATIVE);_,rp=psd(r,NATIVE);_,mp=psd(m,NATIVE)
    _,co=signal.csd(l,r,fs=NATIVE,nperseg=4096,noverlap=2048,window='hann',detrend='constant')
    for lo,hi in BANDS:
        k=f'{lo}_{hi}';z[f'cancellation_{k}_db']=ratio_db(band(f,mp,lo,hi),(band(f,lp,lo,hi)+band(f,rp,lo,hi))/2)
        ix=(f>=lo)&(f<hi);weight=np.sqrt(lp[ix]*rp[ix]);valid=weight>1e-24
        # Power-weighted magnitude-squared coherence and phase at strongest cross-spectrum bin.
        coh=np.clip(np.abs(co[ix])**2/np.maximum(lp[ix]*rp[ix],1e-48),0,1)
        z[f'coherence_{k}']=float(np.average(coh[valid],weights=weight[valid])) if valid.any() else np.nan
        z[f'phase_peak_{k}_deg']=float(np.angle(co[ix][np.argmax(np.abs(co[ix]))],deg=True)) if valid.any() else np.nan
    return z


def archive(ctx,v):
    h=ctx['h'];p=ARCHIVE/'completed.json';add(h,p);d=read(p)
    require(d['protocol_sha256']==ARCHIVE_PROTOCOL and d['no_adaptation'] and d['models']==35 and d['clips']==890,'Unexpected original external benchmark')
    add(h,ARCHIVE/'protocol.json',ARCHIVE_PROTOCOL);proto=read(ARCHIVE/'protocol.json')
    require(proto['families']==ctx['families'] and proto['manifest_sha256']==MANIFEST_HASH,'External protocol mismatch')
    for k,z in proto['inputs_sha256'].items():add(h,ROOT/k,z)
    for n in ('external_decisions.csv','external_scores.npz','external_metrics.csv'):add(h,ARCHIVE/n,d['outputs_sha256'][n])
    q=pd.read_csv(ARCHIVE/'external_decisions.csv');require(q.filename.is_unique and set(q.filename)==set(v.filename),'Archived ID mismatch');q=q.set_index('filename').loc[v.filename].reset_index()
    require(q[['filename','label','group','sha256']].equals(v[['filename','label','group','sha256']]),'Archived metadata mismatch')
    dec={n:strict_bool(q[n]) for n in ctx['families']}
    with np.load(ARCHIVE/'external_scores.npz',allow_pickle=False) as b:
        ids=b['filename'];require(len(np.unique(ids))==len(v) and set(ids)==set(v.filename),'Archived score IDs mismatch');ix=pd.Index(ids).get_indexer(v.filename);scores={n:b[n][ix] for n in b.files if n!='filename'}
    require(all(n in dec and np.isfinite(z).all() and np.array_equal(z>0,dec[n]) for n,z in scores.items()),'Archived score parity')
    return dec,scores


def prepare(ctx,v):
    h=ctx['h'];rec=pd.read_csv(DATA/'recordings.csv');rec=rec[rec.included.eq(1)].set_index('group')
    variants=('mono','left','right');pcms={k:np.empty((len(v),TARGET),np.int16) for k in ('left','right')}
    maps={k:np.empty((len(v),128,32),np.float32) for k in variants};di=[];st=[];hy=ctx['hy'];b=hy.b
    # Hash every source file before deriving measurements; no downloads.
    paths={}
    for group,r in rec.iterrows():
        p=(ROOT/str(r.source_path)).resolve()
        require(p.is_relative_to((ROOT/'data/external/svanstrom/originals').resolve()),'Original path outside cached dataset: '+str(p))
        add(h,p,r.source_sha256);paths[group]=p
    for i,(group,q) in enumerate(v.groupby('group',sort=True),1):
        r=rec.loc[group];fs,x=wavfile.read(paths[group]);native=trim_stereo(fs,x)
        d={'mono':native.mean(1),'left':native[:,0],'right':native[:,1]}
        p22={k:pcm16(signal.resample_poly(z,1,2)) for k,z in d.items()}
        require(hashlib.sha256(p22['mono'].astype('<i2',copy=False).tobytes()).hexdigest()==r.prepared_pcm_sha256,'Prepared full mono PCM mismatch: '+group)
        for j,row in q.iterrows():
            k=int(row.start_s);sl=slice(k*NATIVE,(k+1)*NATIVE);tl=slice(k*TARGET,(k+1)*TARGET)
            refpcm=audio(row.filename,row.sha256);require(np.array_equal(p22['mono'][tl],refpcm),'Mono reconstruction mismatch '+row.filename)
            meta=dict(filename=row.filename,group=group,label=row.label,start_s=k)
            st.append(dict(**meta,**stereo_diagnostics(d['left'][sl],d['right'][sl])))
            for name in variants:
                x44=d[name][sl];x22=p22[name][tl]
                if name!='mono':pcms[name][j]=x22
                di.append(dict(**meta,channel=name,**signal_diagnostics(x44,x22.astype(np.float64)/32768)))
                # Direct native one-second input uses same soxr_hq frontend resampler
                # as the frozen 22.05→16k stage, with the original PCM amplitude scale.
                maps[name][j]=b.representation(b.librosa.resample(x44.astype(np.float32),orig_sr=NATIVE,target_sr=b.FS,res_type='soxr_hq'))
        if i%10==0 or i==len(rec):print(f'Original stereo/mono parity and signal diagnostics {i}/{len(rec)}',flush=True)
    return pcms,maps,pd.DataFrame(st),pd.DataFrame(di)


def paired(v,all_dec):
    # Whole-recording resampling with paired draws within each source class.
    rng=np.random.default_rng(42);rows=[];lab=v.label.to_numpy();grp=v.group.to_numpy()
    for variant,dec in all_dec.items():
        if variant=='mono':continue
        ref='mono' if not variant.endswith('_direct16') else variant.removesuffix('_direct16')
        for cl in CLASSES:
            ids=np.unique(grp[lab==cl]);idx=[np.where(grp==g)[0] for g in ids];draw=rng.integers(len(ids),size=(4000,len(ids)))
            for n,p in dec.items():
                a=all_dec[ref][n];m=lab==cl
                delta=np.array([p[ix].astype(int).sum()-a[ix].astype(int).sum() for ix in idx]);sz=np.array([len(ix) for ix in idx]);boot=delta[draw].sum(1)/sz[draw].sum(1)
                lo,hi=np.quantile(boot,[.025,.975]);rows.append(dict(model=n,variant=variant,reference=ref,label=cl,changed_to_positive=int((m&~a&p).sum()),changed_to_negative=int((m&a&~p).sum()),delta_rate=float(p[m].mean()-a[m].mean()),lower=lo,upper=hi))
    return pd.DataFrame(rows)


def plot(met,st,di,out):
    names=[n for n in PRIMARY+['RF_fit_robust'] if n in set(met.model)]
    fig,ax=plt.subplots(1,3,figsize=(17,8),layout='constrained')
    for a,col,title in zip(ax,['PD','PFA','PFA_helicopter'],['Detection','Ordinary background false alarms','Helicopter false alarms']):
        q=met[met.variant.isin(['mono','left','right'])].pivot(index='model',columns='variant',values=col).loc[names,['mono','left','right']];(100*q).plot.barh(ax=a);a.set(xlim=(0,105),xlabel='%',title=title);a.invert_yaxis()
    fig.savefig(out/'01_channel_performance.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(13,9),layout='constrained');cols=['correlation','mono_vs_mean_channel_db','left_right_gain_db','coherence_500_1500']
    for a,k in zip(ax.flat,cols):a.boxplot([st.loc[st.label==cl,k].dropna() for cl in CLASSES],tick_labels=CLASSES,showfliers=False);a.set_title(k);a.grid(alpha=.2)
    fig.savefig(out/'02_stereo_diagnostics.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(15,6),layout='constrained');q=di[di.channel=='mono'];cols=[f'band_{lo}_{hi}_delta_db' for lo,hi in BANDS]
    for cl in CLASSES:
        z=q[q.label==cl][cols];m=z.median().to_numpy();ax[0].plot(range(len(cols)),m,marker='o',label=cl);ax[0].fill_between(range(len(cols)),z.quantile(.1),z.quantile(.9),alpha=.12)
    ax[0].set(xticks=range(len(cols)),xticklabels=[f'{l}–{h}' for l,h in BANDS],ylabel='22.05k minus native power [dB]',title='Mono band-power change (median, p10–p90)');ax[0].tick_params(axis='x',rotation=35);ax[0].legend();ax[0].axhline(0,color='k',ls=':')
    ax[1].boxplot([100*q.loc[q.label==cl,'removed_band_fraction'] for cl in CLASSES],tick_labels=CLASSES,showfliers=False);ax[1].set(ylabel='Native power at ≥11.025 kHz [%]',title='Energy outside target Nyquist band')
    fig.savefig(out/'03_resampling_diagnostics.png',dpi=150);plt.close(fig)
    sub=met[met.variant.isin(['mono','mono_direct16','left','left_direct16','right','right_direct16']) & met.model.isin(['ITU_argmax','Hybrid_cal2'])]
    fig,ax=plt.subplots(1,3,figsize=(15,6),layout='constrained')
    for a,col in zip(ax,['PD','PFA','PFA_helicopter']):
        q=sub.pivot(index='variant',columns='model',values=col).loc[['mono','mono_direct16','left','left_direct16','right','right_direct16']];(100*q).plot.barh(ax=a);a.set(xlim=(0,105),xlabel='%',title=col);a.invert_yaxis()
    fig.savefig(out/'04_direct_vs_cascaded.png',dpi=150);plt.close(fig)


def selftest():
    t=np.arange(NATIVE)/NATIVE;l=.2*np.sin(2*np.pi*440*t);r=l.copy();s=stereo_diagnostics(l,r)
    require(s['identical_channels'] and abs(s['correlation']-1)<1e-10 and abs(s['mono_vs_mean_channel_db'])<1e-10,'Identical channel check')
    s=stereo_diagnostics(l,-l);require(s['correlation']<-.999 and s['mono_vs_mean_channel_db']<-100,'Cancellation check')
    z=pcm16(signal.resample_poly(l,1,2)).astype(float)/32768;d=signal_diagnostics(l,z);require(abs(d['band_80_500_delta_db'])<.1 and d['acf_profile_mae']<.01,'In-band preservation')
    x=.2*np.sin(2*np.pi*15000*t);z=pcm16(signal.resample_poly(x,1,2)).astype(float)/32768;d=signal_diagnostics(x,z);require(d['removed_band_fraction']>.99 and np.sqrt(np.mean(z*z))<.003,'Anti-alias check')
    x=np.zeros((10*NATIVE+2,2),np.int16);require(trim_stereo(NATIVE,x).shape==(10*NATIVE,2),'Trim check')
    v=pd.DataFrame(dict(label=np.repeat(CLASSES,10),group=np.repeat(['d','b','h'],10)));p=np.zeros(30,bool);q=p.copy();q[0]=1;q[10]=1;res=paired(v,{'mono':{'n':p},'left':{'n':q}})
    require(res.loc[res.label=='drone','delta_rate'].iloc[0]==.1 and res.loc[res.label=='helicopter','delta_rate'].iloc[0]==0,'Paired rates check')
    print('Receiver checks (stereo cancellation, in-band resampling, anti-alias, trim, paired rates): PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--check-only',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();selftest()
    if a.self_test:return
    require(a.threads>0 and not OUT.exists(),'Invalid threads or output already exists; preserve archive')
    ctx=load_context(a);h=ctx['h'];v=audit_external(h);add(h,Path(base.__file__));add(h,Path(__file__));d0,s0=archive(ctx,v);verify(h)
    print('Frozen models, archived baseline and dataset hashes: PASS',flush=True)
    if a.check_only:return
    pcms,maps,st,di=prepare(ctx,v);verify(h);print('All 890 mono clips reconstructed bit-for-bit: PASS',flush=True)
    OUT.mkdir(parents=True,exist_ok=False);lock=OUT/'protocol.json';write(lock,dict(scope='exploratory receiver sensitivity; no fitting or selection',external_protocol=ARCHIVE_PROTOCOL,manifest=MANIFEST_HASH,variants=['mono','left','right','mono_direct16','left_direct16','right_direct16'],direct_scope='ITU and hybrid only; direct per-window soxr_hq from 44.1 kHz; cascaded path includes full-record polyphase stage and int16 requantization; boundary/quantization/resampler effects not isolated',baseline='archived frozen decisions; bit-exact reconstruction verified',bootstrap='paired recording-level within class, 4000 draws; assumes source files as groups',inputs_sha256={str(p.relative_to(ROOT)):z for p,z in h.items()}));lh=sha(lock)
    st.to_csv(OUT/'stereo_window_diagnostics.csv',index=False);di.to_csv(OUT/'resampling_window_diagnostics.csv',index=False)
    all_dec={'mono':d0};all_scores={'mono':s0}
    for k in ('left','right'):
        print('\nEvaluating '+k+' channel (all 35 policies)',flush=True);all_dec[k],all_scores[k]=run_channel(ctx,v,pcms[k])
    for k,I in maps.items():
        print('\nDirect 44.1→16 kHz: '+k+' (5 ITU/hybrid policies)',flush=True);all_dec[k+'_direct16'],all_scores[k+'_direct16']=run_direct(ctx,I)
    # No model or frontend choice based on the external results.
    met=[];groups=[]
    for k,dec in all_dec.items():
        m,g,_,_=base.report(v,dec,all_scores[k],ctx['internal'],ctx['families'],ctx['ev'].auc);met.append(m.assign(variant=k));groups.append(g.assign(variant=k));v.assign(**dec).to_csv(OUT/f'{k}_decisions.csv',index=False);np.savez_compressed(OUT/f'{k}_scores.npz',filename=v.filename.to_numpy(str),**all_scores[k])
    met=pd.concat(met,ignore_index=True);gr=pd.concat(groups,ignore_index=True);pa=paired(v,all_dec);met.to_csv(OUT/'metrics.csv',index=False);gr.to_csv(OUT/'recording_rates.csv',index=False);pa.to_csv(OUT/'paired_receiver_changes.csv',index=False)
    # Check archived baseline metrics against recomputed metrics before interpreting.
    a0=pd.read_csv(ARCHIVE/'external_metrics.csv').set_index('model');b0=met[met.variant=='mono'].set_index('model').loc[a0.index];cols=['PD','PFA','PFA_helicopter','BA','BA_all_negative','AUC','FN','FP','FP_helicopter'];require(np.allclose(a0[cols],b0[cols],equal_nan=True,rtol=0,atol=1e-12),'Baseline metric regression')
    plot(met,st,di,OUT);verify(h);require(sha(lock)==lh,'Protocol changed');write(OUT/'completed.json',dict(protocol_sha256=lh,no_adaptation=True,clips=len(v),policies_by_variant={k:len(d) for k,d in all_dec.items()},outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
    cols=['variant','model','PD','PFA','PFA_helicopter','BA','BA_all_negative','AUC','AUC_all_negative','worst_PD','worst_PFA'];print('\nCHANNEL PERFORMANCE (all policies)\n'+met[met.variant.isin(['mono','left','right'])][cols].round(4).to_string(index=False));print('\nDIRECT RESAMPLING (ITU and Hybrid only)\n'+met[met.variant.str.endswith('_direct16')][cols].round(4).to_string(index=False))
    print('\nSTEREO MEDIANS BY CLASS\n'+st.groupby('label')[['correlation','left_right_gain_db','mono_vs_mean_channel_db','identical_channels']].median().round(4).to_string());print('\nIDENTICAL CHANNEL WINDOW COUNTS\n'+st.groupby('label').identical_channels.agg(['sum','count']).to_string())
    print('\nRESAMPLING MEDIANS BY CLASS AND CHANNEL\n'+di.groupby(['label','channel'])[['removed_band_fraction','peak_170_350_shift_hz','peak_170_350_delta_db','acf_profile_mae']+[f'band_{l}_{r}_delta_db' for l,r in BANDS]].median().round(4).to_string());print('\nPAIRED CHANGES (selected references; all in CSV)\n'+pa[pa.model.isin(['V1','Recovery4','Depth4_cal2','Hybrid_cal2','ITU_argmax','RF_fit_robust'])].round(4).to_string(index=False));print(f'\nSaved {OUT}; frozen inputs unchanged.',flush=True)
    if not a.no_show:
        for p in sorted(OUT.glob('*.png')):
            fig,ax=plt.subplots(figsize=(15,8));ax.imshow(plt.imread(p));ax.axis('off');fig.tight_layout()
        plt.show()

if __name__=='__main__':main()
