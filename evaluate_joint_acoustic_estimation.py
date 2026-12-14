"""Exploratory single-channel acoustic spectral estimation, one run.
No downloads, training, target threshold search or modification of earlier outputs.
Estimates NONNEGATIVE POWER spectra, not separated waveforms. The modeled source
is a structured harmonic component, not a uniquely identified physical source.
All real datasets have already been examined. Stitched transitions are artificial.
Run from the existing acoustic-drone-dsp repository.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, tempfile, time, zipfile
import numpy as np
import pandas as pd
from scipy.signal import welch, lfilter
from scipy.stats import rankdata
from scipy.ndimage import percentile_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/joint_acoustic_estimation'
FS=22050; NFFT=2048; OVERLAP=1536; EPS=1e-24
F=np.fft.rfftfreq(NFFT,1/FS); DF=F[1]; SEED=20261214
WARMUP=10; METHODS=['local','joint','joint_no_protection']
# Fixed descriptive parameters; not fitted on evaluation recordings.
CAND=np.arange(80.,501.,5.); ORD=np.arange(1,9)
BINS=np.rint(CAND[:,None]*ORD/DF).astype(int)
SEARCH=BINS[:,:,None]+np.arange(-1,2)
VALID=(F>=80)&(F<=9000)


def require(ok,msg):
    if not ok: raise ValueError(msg)


def psd(x):
    x=np.asarray(x,float);require(x.shape==(FS,) and np.isfinite(x).all(),'Expected 1-second mono waveform')
    _,p=welch(x,fs=FS,nperseg=NFFT,noverlap=OVERLAP,window='hann',detrend='constant',scaling='density')
    require(np.isfinite(p).all() and (p>=0).all(),'Invalid PSD');return p


def local_floor(p):
    # Smooth frequency-local reference; not a measured noise-only spectrum.
    return np.maximum(percentile_filter(p,percentile=35,size=13,mode='nearest'),EPS)


def harmonic_evidence(p,b):
    c=10*np.log10((p+EPS)/(b+EPS)); a=c[SEARCH]
    peak=a.max(axis=2); bestbins=np.take_along_axis(np.broadcast_to(SEARCH,a.shape),a.argmax(axis=2)[:,:,None],axis=2)[:,:,0]
    # A robust comb requires several harmonics, not only one strong peak.
    fifth=np.sort(peak,axis=1)[:,-5]
    margin=np.minimum(np.median(peak,axis=1)-5.,fifth-4.)
    j=int(np.argmax(margin)); mask=np.zeros(len(p),bool)
    for k,v in zip(bestbins[j],peak[j]):
        if v>=4.: mask[max(0,k-2):min(len(p),k+3)]=True
    return float(margin[j]),float(CAND[j]),mask,int((peak[j]>=4.).sum())


def estimate(powers,method):
    """Sequential causal spectral estimation. No labels, future data or group IDs.
    Current spectrum is available at the end of the current 1 s interval.
    Prior spectral floor is scaled to current robust off-peak level; protected
    bins cannot directly contaminate the next floor estimate. All three methods
    conserve observed power by construction, which is not evidence of separation.
    """
    require(method in METHODS,'Unknown method')
    p=np.asarray(powers,float); require(p.ndim==2 and p.shape[1]==len(F) and np.isfinite(p).all() and (p>=0).all(),'Bad PSD matrix')
    state=None; rows=[]; backgrounds=[]; sources=[]
    for k,x in enumerate(p):
        loc=local_floor(x)
        # Initial hypothesis is frequency-local; a background-only startup is not required.
        local_score,_,local_mask,_=harmonic_evidence(x,loc)
        if method=='local' or state is None:
            ref=loc.copy()
        else:
            off=VALID & ~local_mask
            # Adjust for a common level change using many unprotected bins.
            logratio=np.median(np.log(loc[off]+EPS)-np.log(state[off]+EPS))
            pred=np.maximum(state*np.exp(np.clip(logratio,-np.log(100),np.log(100))),EPS)
            # Current local structure limits the impact of an outdated past estimate.
            ref=np.sqrt(np.clip(pred,loc*.25,loc*4.)*loc)
        score,f0,mask,support=harmonic_evidence(x,ref)
        # Only structured excess is assigned to the source. Broadband excess stays
        # unassigned/background; this cannot recover a broadband source in general.
        source=np.where(mask,np.maximum(x-ref,0.),0.) if score>0 else np.zeros_like(x)
        bg=x-source
        # Track the smooth floor outside the union of supported line hypotheses.
        # A local hypothesis also protects cold-start lines even if the joint score is weak.
        if state is None: state=loc.copy()
        elif method!='local':
            protect=(mask if score>0 else np.zeros_like(mask)) | (local_mask if local_score>0 else np.zeros_like(mask))
            if method=='joint_no_protection': protect[:]=False
            target=np.where(protect,ref,x)
            # Smooth before update to prevent individual noisy bins dominating.
            target=local_floor(target)
            state=np.maximum(.85*ref+.15*target,EPS)
        source_power=float(source.sum()*DF); bg_power=float(bg.sum()*DF)
        rows.append(dict(score=score,decision=score>0,candidate_hz=f0,supported_harmonics=support,source_power=source_power,background_power=bg_power,source_fraction=source_power/max(source_power+bg_power,EPS),protected_fraction=float(mask.mean()) if score>0 else 0.))
        backgrounds.append(bg);sources.append(source)
    return pd.DataFrame(rows),np.stack(backgrounds),np.stack(sources)


def synthetic():
    """Known additive waveform mixtures, with generic harmonic source and confounds.
    Separate components are available ONLY to the scorer, not the estimator.
    """
    rng=np.random.default_rng(SEED);t=np.arange(FS)/FS;episodes=[]
    for snr in [-15,-5,5,15]:
        for scenario in ['source_arrival','source_at_start','background_level_step','harmonic_interference']:
            ys=[];bs=[];ss=[];meta=[]
            for i in range(45):
                active=(10<=i<35) if scenario in ('source_arrival','harmonic_interference') else scenario=='source_at_start' and i<30
                b=lfilter([1.],[1.,-.7],rng.normal(size=FS));b=b/(np.sqrt(np.mean(b*b))+EPS)*.02
                if scenario=='background_level_step' and 10<=i<35:b*=10**(12/20)
                f0=205+7*np.sin(i/8); phase=rng.uniform(0,2*np.pi,len(ORD))
                s=np.sum(np.sin(2*np.pi*f0*ORD[:,None]*t+phase[:,None])/np.sqrt(ORD[:,None]),axis=0)
                # Add a weak broadband component to expose the restricted source model.
                s+=.15*rng.normal(size=FS);s*=.02*10**(snr/20)/(np.sqrt(np.mean(s*s))+EPS)
                if not active:s*=0
                if scenario=='harmonic_interference':b=b+s;s=np.zeros_like(s)
                x=b+s;ys.append(psd(x));bs.append(psd(b));ss.append(psd(s));meta.append(dict(step=i,label='drone' if np.any(s) else 'background'))
            episodes.append((scenario,snr,np.stack(ys),np.stack(bs),np.stack(ss),pd.DataFrame(meta)))
    return episodes


def synthetic_eval(episodes):
    rows=[];traces=[];example=None
    for scenario,snr,p,b,s,q in episodes:
        for method in METHODS:
            d,bh,sh=estimate(p,method);active=q.label.eq('drone').to_numpy();bpow=b.sum(1)*DF;spow=s.sum(1)*DF
            # Component PSD normalized L1, not waveform separation SDR.
            d['background_nmae']=np.abs(bh-b).sum(1)/np.maximum(b.sum(1),EPS)
            d['source_nmae']=np.where(active,np.abs(sh-s).sum(1)/np.maximum(s.sum(1),EPS),np.nan)
            d['false_source_fraction']=np.where(~active,sh.sum(1)/np.maximum(p.sum(1),EPS),np.nan)
            d['true_source_power']=spow;d['true_background_power']=bpow
            d['step']=q.step;d['label']=q.label;d['scenario']=scenario;d['snr_db']=snr;d['method']=method
            traces.append(d)
            rows.append(dict(scenario=scenario,snr_db=snr,method=method,PD=float(d.loc[active,'decision'].mean()) if active.any() else np.nan,PFA=float(d.loc[~active,'decision'].mean()),background_nmae=float(d.background_nmae.mean()),source_nmae=float(d.source_nmae.mean()),false_source_fraction=float(d.false_source_fraction.mean())))
            if scenario=='source_arrival' and snr==5 and method=='joint':example=(p,b,s,bh,sh)
    return pd.DataFrame(rows),pd.concat(traces,ignore_index=True),example


def key(d,f):return (str(d),str(f))


def real_inputs(args):
    import evaluate_autonomous_acoustic_receiver as a
    import analyze_cross_dataset_failures as old
    import analyze_signal_root_causes as prior
    import validate_fifth_uavirbase as v
    from scipy.io import wavfile
    h={};check=lambda p,z=None:a.check(p,h,z)
    for mod in (a,old,prior,v):check(mod.__file__)
    check(__file__)
    prev=a.PREV;prov=a.read(check(prev/'provenance.json'))
    q=pd.read_csv(check(prev/'features.csv',prov['outputs']['features.csv']))
    require(q.groupby('domain').size().to_dict()=={'DDL':200,'ITU':824,'SEU':224,'Svanstrom':890,'UaVirBASE':716},'Archived inventory')
    require(not q.duplicated(['domain','filename']).any(),'Duplicate archived identity')
    olddata=old.load_all(); powers={};t0=time.perf_counter()
    fifth=a.FIFTH;done=a.read(check(fifth/'completed.json'));fp=a.read(check(fifth/'protocol.json',done['protocol_sha256']))
    require(fp['no_target_fit'] is True,'Unexpected fifth protocol')
    m=pd.read_csv(check(fifth/'manifest.csv',done['outputs_sha256']['manifest.csv']))
    pcm=np.load(check(fifth/'pcm_counts.npy',done['outputs_sha256']['pcm_counts.npy']),mmap_mode='r',allow_pickle=False)
    require(pcm.shape==(716,FS),'Fifth PCM shape')
    def get_fifth(i):
        x=pcm[i];require(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==m.waveform_sha256.iloc[i],'Fifth waveform hash');return x
    for dom,z in q.groupby('domain',sort=False):
        if dom=='UaVirBASE':manifest=m;get=get_fifth
        else:manifest=olddata[dom][0];get=prior.audio_loader(dom,manifest,old)
        require(manifest.filename.is_unique and set(manifest.filename)==set(z.filename),'Waveform identity '+dom)
        ix=pd.Index(manifest.filename).get_indexer(z.filename)
        for col in ['label','stratum','group']:
            require(np.array_equal(manifest.iloc[ix][col].astype(str).to_numpy(),z[col].astype(str).to_numpy()),'Metadata mismatch '+dom+'/'+col)
        for j,(fn,i) in enumerate(zip(z.filename,ix)):
            powers[key(dom,fn)]=psd(get(int(i)).astype(float)/32768.)
            if (j+1)%200==0 or j+1==len(z):print(f'{dom}: {j+1}/{len(z)} PSDs',flush=True)
    for path,z in old.H.items():check(path,z)
    streams=a.archived_streams(q)
    # Positive-only DDL is reported separately as independent windows.
    for _,z in q[q.domain=='DDL'].iterrows():
        streams.append(('positive_only_independent','DDL','independent',str(z.filename),pd.DataFrame([z])))
    if not args.archived_only:
        previous=a.OUT;pp=a.read(check(previous/'protocol_and_provenance.json'))
        scores=pd.read_csv(check(previous/'consecutive_scores.csv',pp['outputs']['consecutive_scores.csv']))
        selection=pd.read_csv(check(previous/'recording_selection.csv',pp['outputs']['recording_selection.csv']))
        require(len(selection)==20 and selection.group.is_unique and set(selection.group)==set(scores.group),'Consecutive selection mismatch')
        archive=Path(args.archive).resolve();check(archive,done['archive_sha256'])
        realpowers={}
        with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory() as td:
            inv=pd.DataFrame(v.inventory(z)).set_index('group')
            for j,r in enumerate(selection.itertuples(index=False)):
                info=inv.loc[r.group];f=Path(td)/'recording.wav'
                with z.open(info.wav) as src,f.open('wb') as dst:shutil.copyfileobj(src,dst,4*1024*1024)
                sr,x=wavfile.read(f,mmap=True)
                try:
                    require(sr==v.SRC_FS and x.ndim==2 and x.shape[1]==8 and x.dtype==np.int32,'Unexpected WAV format')
                    ss=scores[scores.group==r.group].sort_values('start_seconds');n=len(x)//sr
                    require(n==len(ss)==r.windows and np.array_equal(ss.start_seconds,np.arange(n)),'Consecutive identity')
                    require(ss.label.eq(info.label).all(),'Consecutive labels')
                    for row in ss.itertuples(index=False):
                        i=int(row.start_seconds);samples=np.array(x[i*sr:(i+1)*sr,v.CHANNEL],copy=True)
                        y=v.convert(samples,sr).astype(float)/32768.
                        realpowers[key('UaVirBASE',row.filename)]=psd(y)
                        # Verify new waveform path at saved fifth windows using exact PSD parity.
                        if i in (5,15,25,35) or info.label=='background':
                            match=m[(m.group==r.group)&(m.start_seconds==i)]
                            if len(match):np.testing.assert_allclose(realpowers[key('UaVirBASE',row.filename)],powers[key('UaVirBASE',match.filename.iloc[0])],rtol=1e-10,atol=1e-20)
                finally:
                    mm=getattr(x,'_mmap',None)
                    if mm is not None:mm.close()
                f.unlink();print(f'Consecutive PSD {j+1}/20: {n} windows',flush=True)
        require(not(set(powers)&set(realpowers)),'Archive/consecutive key collision')
        powers.update(realpowers);streams+=a.consecutive_streams(scores)
    print(f'Waveform inventory and PSD extraction complete ({time.perf_counter()-t0:.1f}s)',flush=True)
    return streams,powers,h


def evaluate_real(streams,powers,baseline=None):
    rows=[];timing=[]
    for kind,dom,scenario,sid,q in streams:
        q=q.reset_index(drop=True);p=np.stack([powers[key(dom,f)] for f in q.filename]);ready=np.arange(len(q))>=WARMUP if kind!='positive_only_independent' else np.ones(len(q),bool)
        meta=q[['filename','group','label','stratum']].copy();meta['kind']=kind;meta['domain']=dom;meta['scenario']=scenario;meta['stream']=sid;meta['step']=np.arange(len(q));meta['ready']=ready
        for method in METHODS:
            t=time.perf_counter();d,_,_=estimate(p,method);timing.append(dict(kind=kind,domain=dom,stream=sid,method=method,windows=len(q),seconds=time.perf_counter()-t))
            rows.append(pd.concat([meta,d.assign(method=method)],axis=1))
        if baseline is not None:
            for name in ['V1','Harmonic']:
                for pol in ['frozen','gated_timeout']:
                    if kind=='positive_only_independent' and pol!='frozen':continue
                    if pol=='frozen':d=pd.DataFrame(dict(score=q[name].to_numpy(),decision=q[name].to_numpy()>0))
                    else:
                        r=baseline.receive(q[name].to_numpy(),pol);d=pd.DataFrame(dict(score=r.margin,decision=r.decision))
                    rows.append(pd.concat([meta,d.assign(method=name+'_'+pol)],axis=1))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(timing)


def summarize(r):
    def stats(x):
        z=x[x.ready];y=z.label.eq('drone');p=z.decision.astype(bool);n=int(y.sum());m=int((~y).sum());tp=int((p&y).sum());fp=int((p&~y).sum());pd_=tp/n if n else np.nan;pf=fp/m if m else np.nan
        scores=z.score.to_numpy(float);require(np.isfinite(scores).all(),'Invalid evaluated score');auc=float((rankdata(scores)[y.to_numpy()].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan
        return dict(PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,AUC_descriptive=auc,TP=tp,FP=fp,positive_windows=n,negative_windows=m,coverage=len(z)/len(x))
    keys=['kind','domain','scenario','method'];rows=[];conds=[];events=[]
    for k,z in r.groupby(keys,sort=False):
        rows.append(dict(zip(keys,k),**stats(z)))
        for st,v in z.groupby('stratum'):conds.append(dict(zip(keys,k),stratum=st,**stats(v)))
        for sid,v in z.groupby('stream',sort=False):
            v=v.sort_values('step');y=v.label.eq('drone').to_numpy();start=np.flatnonzero(y&~np.r_[False,y[:-1]]);end=np.flatnonzero(y&~np.r_[y[1:],False])+1
            for a,b in zip(start,end):
                w=v.iloc[a:b];u=w[w.ready];hits=u[u.decision.astype(bool)]
                events.append(dict(zip(keys,k),stream=sid,start=a,length=b-a,evaluated=len(u),PD=float(u.decision.mean()) if len(u) else np.nan,late_PD=float(u.tail(max(1,len(u)//3)).decision.mean()) if len(u) else np.nan,first_hit=float(hits.step.iloc[0]-a) if len(hits) else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(conds),pd.DataFrame(events)


def figures(syn,st,ex,real,metrics,conditions,out):
    def save(fig,name):fig.savefig(out/name,dpi=150,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for a,(scenario,z) in zip(ax.ravel(),syn.groupby('scenario')):
        for method,v in z.groupby('method'):a.plot(np.arange(1,len(v)+1) if scenario=='background_level_step' else v.snr_db,v.PD if scenario.startswith('source') else v.PFA,'o-',label=method)
        a.set(title=scenario,ylabel='PD' if scenario.startswith('source') else 'PFA',xlabel='Replicate ID (no source)' if scenario=='background_level_step' else 'Nominal source/interferer SNR (dB)',ylim=(-.02,1.02));a.legend(fontsize=8);a.grid(alpha=.2)
    save(fig,'01_synthetic_detection.png')
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for a,col in zip(ax,['background_nmae','source_nmae']):
        z=syn[syn.scenario=='source_arrival'];
        for method,v in z.groupby('method'):a.plot(v.snr_db,v[col],'o-',label=method)
        a.set(xlabel='SNR (dB)',ylabel='Normalized PSD L1 error',title=col);a.legend();a.grid(alpha=.2)
    save(fig,'02_estimation_error.png')
    p,b,s,bh,sh=ex;fig,ax=plt.subplots(2,3,figsize=(14,7),layout='constrained');sel=(F>=80)&(F<=4500)
    # One common dB color scale across all panels; floor for display only.
    ref=10*np.log10(max(p.max(),EPS));lo=ref-65
    for a,z,title in zip(ax.ravel(),[p,b,s,p,bh,sh],['Mixture','True background','True source','Mixture','Estimated background','Estimated structured source']):
        im=a.pcolormesh(np.arange(len(z)),F[sel],10*np.log10(z[:,sel].T+EPS),shading='auto',vmin=lo,vmax=ref);a.set(title=title,xlabel='Window',ylabel='Hz')
    fig.colorbar(im,ax=ax,label='PSD (dB re numerical units)');save(fig,'03_synthetic_psd_decomposition.png')
    fig,ax=plt.subplots(2,2,figsize=(13,9),layout='constrained');z=metrics[metrics.kind=='archived_block_replay']
    for i,scenario in enumerate(['background_start','drone_start']):
        for j,col in enumerate(['PD','PFA']):
            a=ax[i,j];v=z[z.scenario==scenario]
            if len(v):v.pivot(index='domain',columns='method',values=col).plot.bar(ax=a,rot=20,legend=i==0 and j==0)
            a.set(title=scenario+' | '+col,ylim=(0,1.05));
            if col=='PFA':a.axhline(.05,ls=':',color='k')
    save(fig,'04_archived_replay.png')
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained');z=metrics[metrics.kind.isin(['natural_single_recording','stitched_consecutive_blocks','stitched_background_switch'])]
    for a,col in zip(ax,['PD','PFA']):
        if len(z):z.pivot(index='kind',columns='method',values=col).plot.bar(ax=a,rot=20,legend=col=='PD')
        else:a.text(.5,.5,'Consecutive inputs not requested',ha='center',transform=a.transAxes)
        a.set(title=col,ylim=(0,1.05));
        if col=='PFA':a.axhline(.05,ls=':',color='k')
    save(fig,'05_consecutive_metrics.png')
    fig,ax=plt.subplots(2,1,figsize=(11,7),layout='constrained');z=real[(real.kind=='stitched_consecutive_blocks')&(real.method.isin(METHODS))]
    if len(z):
        z=z[z.stream==sorted(z.stream.unique())[0]];a=z[z.method=='joint'].sort_values('step');mask=a.label.eq('drone').to_numpy()
        for aa in ax:aa.fill_between(a.step.to_numpy(),0,1,where=mask,transform=aa.get_xaxis_transform(),alpha=.12,label='Drone block')
        for method,v in z.groupby('method'):
            v=v.sort_values('step');ax[0].plot(v.step,v.score,label=method);ax[1].plot(v.step,v.source_fraction,label=method)
        ax[0].axhline(0,color='k',ls=':');ax[0].set(ylabel='Structured-source margin');ax[1].set(ylabel='Estimated source power fraction',xlabel='1-second window');ax[0].legend();ax[1].legend()
    else:
        for a in ax:a.text(.5,.5,'Consecutive inputs not requested',ha='center',transform=a.transAxes)
    save(fig,'06_real_episode_trace.png')


def selftest():
    rng=np.random.default_rng(42);p=np.stack([psd(rng.normal(size=FS)) for _ in range(12)])
    for method in METHODS:
        r,b,s=estimate(p,method);assert (b>=0).all() and (s>=0).all();np.testing.assert_allclose(b+s,p,rtol=1e-12,atol=EPS)
        rr,bb,ss=estimate(p[:6],method);pd.testing.assert_frame_equal(r.iloc[:6].reset_index(drop=True),rr);np.testing.assert_allclose(b[:6],bb);np.testing.assert_allclose(s[:6],ss)
        rr,bb,ss=estimate(np.zeros((2,len(F))),method);assert np.isfinite(rr.select_dtypes('number')).all().all() and not rr.decision.any()
    # Strong harmonic signal sanity check; noise-only ambiguity is not hidden.
    t=np.arange(FS)/FS;x=sum(np.sin(2*np.pi*215*k*t)/k for k in range(1,9));r,_,_=estimate(np.stack([psd(x)]), 'joint');assert r.decision.iloc[0]
    print('Causal prefix, nonnegative PSD conservation, silence, structured-source sanity: PASS',flush=True)
    import validate_fifth_uavirbase as v
    import evaluate_autonomous_acoustic_receiver as a
    from scipy.io import wavfile
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'test.wav';x=np.zeros((v.SRC_FS,8),dtype=np.int32)
        x[:,v.CHANNEL]=np.rint(2**27*np.sin(2*np.pi*215*np.arange(v.SRC_FS)/v.SRC_FS)).astype(np.int32)
        wavfile.write(f,v.SRC_FS,x);sr,mm=wavfile.read(f,mmap=True)
        try:
            y=v.convert(np.array(mm[:,v.CHANNEL],copy=True),sr).astype(float)/32768.
            np.testing.assert_allclose(psd(y),psd(v.convert(x[:,v.CHANNEL],v.SRC_FS)/32768.),rtol=1e-12,atol=EPS)
        finally:
            if getattr(mm,'_mmap',None) is not None:mm._mmap.close()
        f.unlink()
    q=pd.DataFrame(dict(filename=[str(i) for i in range(24)],group=['g']*24,label=['background']*12+['drone']*12,stratum=['background']*12+['drone']*12,V1=np.r_[np.zeros(12),np.ones(12)],Harmonic=np.r_[np.zeros(12),np.ones(12)]))
    p0=psd(y);r,_=evaluate_real([('natural_single_recording','UaVirBASE','cold_start','test',q)],{key('UaVirBASE',i):p0 for i in range(24)},a)
    z=r[r.method=='V1_gated_timeout'];np.testing.assert_array_equal(z.decision,a.receive(q.V1.to_numpy(),'gated_timeout').decision)
    m,_,_=summarize(r);assert len(m)==7 and np.allclose(m.coverage,14/24)
    print('Existing PCM32 converter, WAV cleanup and baseline decision parity: PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--archived-only',action='store_true');ap.add_argument('--archive',type=Path,default=ROOT/'data/external/uavirbase/Microphone_array.zip');args=ap.parse_args();selftest();t=time.perf_counter()
    if args.self_test:
        syn,st,ex=synthetic_eval(synthetic());p=np.stack([psd(np.random.default_rng(i).normal(size=FS)) for i in range(24)]);q=pd.DataFrame(dict(filename=[str(i) for i in range(24)],group=['g']*24,label=['background']*12+['drone']*12,stratum=['background']*12+['drone']*12));streams=[('archived_block_replay','ITU','background_start','test',q),('stitched_consecutive_blocks','ITU','background_drone_background','test',q)];r,_=evaluate_real(streams,{key('ITU',i):a for i,a in enumerate(p)});m,c,e=summarize(r)
        with tempfile.TemporaryDirectory() as td:figures(syn,st,ex,r,m,c,Path(td));assert len(list(Path(td).glob('*.png')))==6
        print('Synthetic mixture campaign, tables, six figures: PASS');return
    require(not OUT.exists(),'Output exists; preserve or rename before rerunning')
    import evaluate_autonomous_acoustic_receiver as a
    streams,powers,h=real_inputs(args);syn,st,ex=synthetic_eval(synthetic());r,rt=evaluate_real(streams,powers,a);m,c,e=summarize(r)
    # Historical labelled calibration is reported separately, not as a streaming comparison.
    prev=a.PREV;pv=a.read(prev/'provenance.json');p=a.check(prev/'metrics.csv',h,pv['outputs']['metrics.csv']);hist=pd.read_csv(p);hist=hist[(hist.arm=='V1')&(hist['mode']=='all_negatives')]
    for path,z in h.items():
        if path==args.archive.resolve():continue
        require(a.sha(path)==z,'Input changed '+str(path))
    OUT.mkdir(parents=True,exist_ok=False)
    for name,q in dict(synthetic_metrics=syn,synthetic_trace=st,real_window_trace=r,real_metrics=m,condition_metrics=c,event_runs=e,runtime=rt,historical_labelled_calibration=hist).items():q.to_csv(OUT/(name+'.csv'),index=False)
    np.savez_compressed(OUT/'synthetic_example_psd.npz',frequencies=F,mixture=ex[0],background_true=ex[1],source_true=ex[2],background_est=ex[3],source_est=ex[4]);figures(syn,st,ex,r,m,c,OUT)
    a.write(OUT/'protocol.json',dict(scope='exploratory all real domains previously examined; PSD estimation only; not waveform separation',parameters=dict(fs=FS,nfft=NFFT,overlap=OVERLAP,warmup=WARMUP,seed=SEED,frequency_local_percentile=35,frequency_local_bins=13,source_margin='minimum of median harmonic contrast minus 5 dB and fifth-largest contrast minus 4 dB; strict > 0',state_update=.15),methods=METHODS,calibration='fixed heuristic thresholds; no guaranteed PFA; previous labelled calibration separate',synthetic='known additive mixtures with harmonic interferer and background level step; not representative of all real sources',real='same archived and consecutive schedules as prior autonomous run; DDL independent positive-only',inputs={str(k):v for k,v in h.items()},outputs={x.name:a.sha(x) for x in OUT.iterdir()}))
    print('\nSYNTHETIC ESTIMATION\n'+syn.round(4).to_string(index=False));print('\nREAL DATA\n'+m.round(4).to_string(index=False));print(f'Saved {OUT}; elapsed {time.perf_counter()-t:.1f}s; previous archives unchanged.',flush=True)

if __name__=='__main__':main()
