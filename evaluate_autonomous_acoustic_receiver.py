"""One-run causal score-domain background adaptation study.
Uses archived features and (by default) consecutive windows from a fixed subset
of original UaVirBASE recordings. No retraining, downloads or archive edits.
All real domains have previously been examined. Replay timelines are constructed
experiments, not naturally observed transitions. Run beside previous scripts.
"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/autonomous_acoustic_receiver'
PREV=ROOT/'results/adaptive_acoustic_dsp'
FIFTH=ROOT/'results/fifth_uavirbase_frozen'
ARCHIVE=ROOT/'data/external/uavirbase/Microphone_array.zip'
DOMAINS=['ITU','Svanstrom','SEU','UaVirBASE']
SCORES=['V1','Harmonic','high_original']
POLICIES=['frozen','rolling','gated','gated_timeout']
WARMUP=10; HISTORY=30; PFA_TARGET=.05; HOLD=20; SEED=20261214

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def check(p,hashes,expected=None):
    p=Path(p).resolve(); h=sha(p)
    require(expected is None or h==expected,'Hash mismatch: '+str(p))
    require(p not in hashes or hashes[p]==h,'Input changed: '+str(p));hashes[p]=h
    return p

def threshold(history):
    x=np.sort(np.asarray(history,float)); n=len(x)
    # Strict > threshold; at most floor(alpha*n) exceedances in reference buffer.
    return float(x[n-int(np.floor(PFA_TARGET*n+1e-12))-1])

def receive(scores,policy):
    """Only scores and fixed policy enter the receiver; no labels/group IDs.
    Threshold is calculated BEFORE current score is added. No look-ahead.
    All methods abstain during common warm-up for fair comparison.
    """
    scores=np.asarray(scores,float); require(np.isfinite(scores).all(),'Invalid scores')
    require(policy in POLICIES,'Unknown receiver')
    ref=deque(maxlen=HISTORY); hold=0; out=[]
    for i,x in enumerate(scores):
        if i<WARMUP:
            if policy!='frozen':ref.append(x)
            out.append((np.nan,np.nan,False,policy!='frozen',False,len(ref)));continue
        t=0. if policy=='frozen' else threshold(ref)
        margin=x-t; decision=bool(margin>0); forced=False
        if policy=='frozen': update=False
        elif policy=='rolling': update=True
        elif not decision: update=True; hold=0
        else:
            hold+=1; forced=policy=='gated_timeout' and hold>=HOLD
            update=forced
            if forced: hold=0
        if update:ref.append(x)
        out.append((t,margin,decision,update,forced,len(ref)))
    a=pd.DataFrame(out,columns=['threshold','margin','decision','updated','forced_update','reference_count']);a['ready']=np.arange(len(a))>=WARMUP
    return a

def block_stream(q,scenario):
    """Use each archived window once per scenario; group blocks intact.
    Within-group filename sort is deterministic, not asserted chronological.
    Labels used only by the experiment scheduler, never receive().
    """
    rng=np.random.default_rng(SEED); pools={}
    for st,z in q.groupby('stratum',sort=True):
        groups=sorted(z.group.unique());rng.shuffle(groups)
        pools[st]=deque([z[z.group==g].sort_values('filename') for g in groups])
    first=['background','real_background'] if scenario=='background_start' else ['drone','quiet_outdoor','urban_outdoor']
    parts=[];n=0
    for st in first:
        while st in pools and pools[st] and n<WARMUP:
            a=pools[st].popleft();parts.append(a);n+=len(a)
    require(n>=WARMUP,'Insufficient startup windows')
    order=sorted(pools);rng.shuffle(order)
    while any(pools.values()):
        for st in order:
            if pools[st]:parts.append(pools[st].popleft())
    z=pd.concat(parts,ignore_index=True);require(len(z)==len(q) and z.filename.is_unique,'Replay identity')
    return z

def archived_streams(q):
    streams=[]
    for d in DOMAINS:
        a=q[q.domain==d]
        for scenario in ['background_start','drone_start']:
            z=block_stream(a,scenario);streams.append(('archived_block_replay',d,scenario,d+'_'+scenario,z))
    return streams

def extract_wav_features(path,converter,extractor,plan):
    """Use the frozen PCM32 converter and release the map even on exceptions."""
    from scipy.io import wavfile
    sr,x=wavfile.read(path,mmap=True)
    try:
        require(sr==converter.SRC_FS and x.ndim==2 and x.shape[1]==8 and x.dtype==np.int32,'Unexpected WAV format')
        n=len(x)//sr; require(n>WARMUP,'Recording too short')
        raw=[];prep=[];times=[]
        for sec in range(n):
            t=time.perf_counter()
            # Copy the selected channel to avoid retaining a view of the mmap.
            samples=np.array(x[sec*sr:(sec+1)*sr,converter.CHANNEL],copy=True)
            a=converter.convert(samples,sr)
            rr,pp=extractor.extract(a.astype(float)/32768.,plan)
            raw.append(rr);prep.append(pp);times.append(time.perf_counter()-t)
        return n,raw,prep,times
    finally:
        mapping=getattr(x,'_mmap',None)
        if mapping is not None: mapping.close()

def extract_consecutive(args,hashes,archive_features):
    # Existing verified frozen inference APIs; no target fitting.
    import validate_fifth_uavirbase as v
    import evaluate_receiver_sensitivity as receiver
    check(v.__file__,hashes);check(receiver.__file__,hashes)
    done=read(check(FIFTH/'completed.json',hashes));proto=read(check(FIFTH/'protocol.json',hashes,done['protocol_sha256']))
    require(proto['no_target_fit'] is True,'Unexpected fifth protocol')
    for p,h in proto['inputs_sha256'].items():check(ROOT/p,hashes,h)
    manifest=pd.read_csv(check(FIFTH/'manifest.csv',hashes,done['outputs_sha256']['manifest.csv']))
    archived=pd.read_csv(check(FIFTH/'decisions_scores.csv',hashes,done['outputs_sha256']['decisions_scores.csv']))
    require(manifest.filename.tolist()==archived.filename.tolist(),'Fifth row mismatch')
    expected=archived.set_index(['group','start_seconds'])
    archived_high=archive_features[archive_features.domain=='UaVirBASE'].set_index('filename')['high_original']
    require(archived_high.index.is_unique and set(archived_high.index)==set(archived.filename),'Archived high-band identities')
    archive=Path(args.archive).resolve();require(archive.is_file(),'Existing archive not found: '+str(archive))
    # Verify original archive once; no download or writes to it.
    print('Verifying local UaVirBASE archive SHA256...',flush=True)
    check(archive,hashes,done['archive_sha256'])
    ctx=receiver.load_context(args);ex=ctx['ex'];ev=ctx['ev'];plan=ctx['plan'];cfg=ctx['cfg']
    for p,h in ctx['h'].items():check(p,hashes,h)
    for mod in (ex,ev,ev.freeze):check(mod.__file__,hashes)
    allrows=[];timings=[];selection=[]
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as td:
        inv=pd.DataFrame(v.inventory(z)); drone=inv[inv.label=='drone']; bg=inv[inv.label=='background']; selected=[bg]
        # Four files per geometry, metadata-only sorted by original group ID.
        for _,g in drone.groupby(['distance_m','height_m'],sort=True):selected.append(g.sort_values('group').head(4))
        sel=pd.concat(selected,ignore_index=True);require(len(sel)==20,'Unexpected geometry/selection inventory')
        for j,r in sel.iterrows():
            f=Path(td)/'recording.wav'
            with z.open(r.wav) as src,f.open('wb') as dst:shutil.copyfileobj(src,dst,4*1024*1024)
            n,raw,prep,times=extract_wav_features(f,v,ex,plan)
            R={k:np.asarray(a,float) for k,a in pd.DataFrame(raw).items()};P={k:np.asarray(a,float) for k,a in pd.DataFrame(prep).items()}
            t=time.perf_counter();M=ev.freeze.margins(R,P,np.arange(n),cfg['base']);batch=time.perf_counter()-t
            q=pd.DataFrame(dict(V1=M['Overall'],Harmonic=M['Harmonic'],high_original=M['high_absolute_all']));require(np.isfinite(q.to_numpy()).all(),'Nonfinite consecutive score')
            for (g,sec),e in expected.loc[[r.group]].iterrows():
                require(0<=int(sec)<n,'Archived window outside recording')
                for name in ['V1','Harmonic']:np.testing.assert_allclose(q.loc[int(sec),name],e['score::'+name],rtol=1e-10,atol=1e-8,err_msg=f'{g}/{sec}/{name} parity')
                np.testing.assert_allclose(q.loc[int(sec),'high_original'],archived_high.loc[e.filename],rtol=1e-10,atol=1e-8,err_msg=f'{g}/{sec}/high_original parity')
            q['domain']='UaVirBASE';q['group']=r.group;q['label']=r.label;q['stratum']=r.stratum;q['start_seconds']=np.arange(n);q['filename']=[f'{r.group}/{s:04d}' for s in range(n)];allrows.append(q)
            selection.append(dict(group=r.group,label=r.label,distance_m=r.distance_m,height_m=r.height_m,windows=n));timings.extend(dict(group=r.group,start_seconds=s,extract_and_resample_s=t,batch_margin_share_s=batch/n) for s,t in enumerate(times))
            f.unlink();print(f'Consecutive UaVirBASE: {j+1}/{len(sel)} recordings; {n} windows; frozen score parity PASS',flush=True)
    return pd.concat(allrows,ignore_index=True),pd.DataFrame(selection),pd.DataFrame(timings)

def consecutive_streams(q):
    streams=[]; bg=[]; dr=[]
    for g,z in q.groupby('group',sort=True):
        z=z.sort_values('start_seconds').reset_index(drop=True);require(np.array_equal(z.start_seconds,np.arange(len(z))),'Nonconsecutive source')
        streams.append(('natural_single_recording','UaVirBASE','cold_start',g,z))
        (dr if z.label.iloc[0]=='drone' else bg).append(z)
    for j,z in enumerate(dr):
        b=bg[j%len(bg)];n=min(30,len(b)//2);require(n>=WARMUP,'Background prefix too short')
        # Nonoverlapping prefix/suffix within one episode; source background
        # recordings are reused across episodes, so these are dependent trials.
        joined=pd.concat([b.iloc[:n],z,b.iloc[-n:]],ignore_index=True)
        streams.append(('stitched_consecutive_blocks','UaVirBASE','background_drone_background',z.group.iloc[0],joined))
    for j,b in enumerate(bg):
        other=bg[(j+1)%len(bg)];n=min(30,len(b),len(other));require(n>=WARMUP,'Background switch too short')
        joined=pd.concat([b.iloc[:n],other.iloc[:n]],ignore_index=True)
        streams.append(('stitched_background_switch','UaVirBASE','background_to_background',b.group.iloc[0]+' -> '+other.group.iloc[0],joined))
    return streams

def synthetic_streams():
    rng=np.random.default_rng(SEED); b=rng.normal(-2,.25,40); elevated=rng.normal(3,.25,90); tail=rng.normal(-2,.25,40)
    streams=[]
    for scenario,label in [('persistent_signal','drone'),('background_step','background')]:
        x=np.r_[b,elevated,tail]; labels=['background']*len(b)+[label]*len(elevated)+['background']*len(tail)
        q=pd.DataFrame(dict(filename=[f'syn{i}' for i in range(len(x))],group=['base']*40+['step']*90+['tail']*40,label=labels,stratum=labels,**{k:x for k in SCORES}))
        streams.append(('synthetic_score_stress','synthetic',scenario,scenario,q))
    return streams

def evaluate(streams):
    outputs=[];runtime=[]
    for kind,d,scenario,sid,q in streams:
        for s in SCORES:
            for policy in POLICIES:
                t=time.perf_counter();r=receive(q[s].to_numpy(),policy);dt=time.perf_counter()-t
                a=q[['filename','group','label','stratum']].reset_index(drop=True).copy();a['step']=np.arange(len(a));a['input_score']=q[s].to_numpy();a['kind']=kind;a['domain']=d;a['scenario']=scenario;a['stream']=sid;a['score_name']=s;a['policy']=policy
                if 'start_seconds' in q:a['source_seconds']=q.start_seconds.to_numpy()
                outputs.append(pd.concat([a,r],axis=1));runtime.append(dict(kind=kind,domain=d,scenario=scenario,stream=sid,score_name=s,policy=policy,windows=len(q),batch_s=dt,us_per_window=dt/len(q)*1e6))
    return pd.concat(outputs,ignore_index=True),pd.DataFrame(runtime)

def rate(z):
    ready=z[z.ready];y=ready.label.eq('drone');p=ready.decision.astype(bool);tp=int((p&y).sum());fp=int((p&~y).sum());npos=int(y.sum());nneg=int((~y).sum())
    pd_=tp/npos if npos else np.nan;pf=fp/nneg if nneg else np.nan
    return dict(windows=len(z),evaluated=len(ready),warmup=len(z)-len(ready),positive_windows=npos,negative_windows=nneg,TP=tp,FP=fp,PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,coverage=len(ready)/len(z),update_rate=float(ready.updated.mean()) if len(ready) else np.nan,forced_updates=int(ready.forced_update.sum()))

def summarize(p):
    keys=['kind','domain','scenario','score_name','policy'];m=[];c=[];g=[];e=[]
    for k,z in p.groupby(keys,sort=False):
        m.append(dict(zip(keys,k),**rate(z)))
        for st,v in z.groupby('stratum'):c.append(dict(zip(keys,k),stratum=st,**rate(v)))
        for (sid,group),v in z.groupby(['stream','group']):g.append(dict(zip(keys,k),stream=sid,group=group,**rate(v)))
        # Event runs are label-contiguous stretches in constructed timelines,
        # not independently verified physical flight events.
        for sid,v in z.groupby('stream'):
            v=v.sort_values('step');labels=v.label.eq('drone').to_numpy();start=np.flatnonzero(labels & ~np.r_[False,labels[:-1]]);ends=np.flatnonzero(labels & ~np.r_[labels[1:],False])+1
            for a,b in zip(start,ends):
                w=v.iloc[a:b];r=w[w.ready];hits=r[r.decision];e.append(dict(zip(keys,k),stream=sid,event_start=int(w.step.iloc[0]),event_windows=len(w),evaluated=len(r),detected=bool(len(hits)),first_hit_steps=float(hits.step.iloc[0]-w.step.iloc[0]) if len(hits) else np.nan,PD=float(r.decision.mean()) if len(r) else np.nan,late_PD=float(r.tail(max(1,len(r)//3)).decision.mean()) if len(r) else np.nan))
    return tuple(map(pd.DataFrame,(m,c,g,e)))

def plots(p,m,c,e,out):
    def save(fig,name):fig.savefig(out/name,dpi=150,bbox_inches='tight');plt.close(fig)
    a=m[(m.kind=='archived_block_replay')&(m.scenario=='background_start')];fig,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for j,s in enumerate(SCORES):
        for i,col in enumerate(['PD','PFA']):
            q=a[a.score_name==s].pivot(index='domain',columns='policy',values=col).reindex(index=DOMAINS,columns=POLICIES);q.plot.bar(ax=ax[i,j],rot=20,legend=i==0 and j==0);ax[i,j].set(title=f'{s} | {col}',ylim=(0,1));
            if col=='PFA':ax[i,j].axhline(.05,ls=':',color='k')
    save(fig,'01_archived_replay_metrics.png')
    a=m[(m.kind=='archived_block_replay')&(m.score_name=='V1')];fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,scenario in enumerate(['background_start','drone_start']):
        for j,col in enumerate(['PD','PFA']):
            a[a.scenario==scenario].pivot(index='domain',columns='policy',values=col).reindex(index=DOMAINS,columns=POLICIES).plot.bar(ax=ax[i,j],rot=20,legend=i==0 and j==0);ax[i,j].set(title=f'{scenario} | {col}',ylim=(0,1))
    save(fig,'02_startup_contamination.png')
    a=p[(p.kind=='synthetic_score_stress')&(p.scenario=='persistent_signal')&(p.score_name=='V1')];fig,ax=plt.subplots(2,1,figsize=(12,7),sharex=True,layout='constrained')
    ax[0].plot(a[a.policy=='frozen'].step,a[a.policy=='frozen'].input_score,color='gray',alpha=.7,label='Input score')
    for pol,z in a.groupby('policy',sort=False):ax[0].plot(z.step,z.threshold,label=pol);ax[1].step(z.step,z.decision.astype(int),where='post',label=pol,alpha=.7)
    for x in ax:x.axvspan(40,130,alpha=.1,color='orange');x.legend(ncol=3,fontsize=8)
    ax[0].set(ylabel='Score / threshold',title='Identical scores: persistent source OR background step');ax[1].set(xlabel='Window index',ylabel='Positive decision');save(fig,'03_persistent_signal_stress.png')
    a=m[(m.kind.isin(['natural_single_recording','stitched_consecutive_blocks','stitched_background_switch']))];fig,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for j,s in enumerate(SCORES):
        for i,col in enumerate(['PD','PFA']):
            z=a[a.score_name==s]
            if len(z):z.pivot(index='kind',columns='policy',values=col).reindex(columns=POLICIES).plot.bar(ax=ax[i,j],rot=12,legend=i==0 and j==0)
            else:ax[i,j].text(.5,.5,'Consecutive extraction skipped',ha='center',transform=ax[i,j].transAxes)
            ax[i,j].set(title=f'{s} | {col}',ylim=(0,1))
    save(fig,'04_consecutive_recording_metrics.png')
    a=p[(p.kind=='stitched_consecutive_blocks')&(p.score_name=='V1')];fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    if len(a):
        sid=sorted(a.stream.unique())[0];z=a[a.stream==sid];b=z[z.policy=='frozen'];ax.plot(b.step,b.input_score,color='gray',label='Input score');mask=b.label.eq('drone');ax.axvspan(b.loc[mask,'step'].min(),b.loc[mask,'step'].max()+1,color='orange',alpha=.12,label='Drone recording block')
        for pol,w in z.groupby('policy',sort=False):ax.plot(w.step,w.threshold,label=pol)
        ax.legend(ncol=3);ax.set(title='One predetermined stitched recording episode',xlabel='Window index',ylabel='Score / threshold')
    else:ax.text(.5,.5,'Consecutive extraction skipped',ha='center',transform=ax.transAxes)
    save(fig,'05_consecutive_episode_trace.png')
    a=e[(e.kind=='stitched_consecutive_blocks')&(e.score_name=='V1')];fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    if len(a):a.groupby('policy')[['PD','late_PD']].mean().reindex(POLICIES).plot.bar(ax=ax,rot=15);ax.set(ylim=(0,1),ylabel='Mean event-window detection fraction',title='Persistent-source retention (stitched episodes)')
    else:ax.text(.5,.5,'Consecutive extraction skipped',ha='center',transform=ax.transAxes)
    save(fig,'06_persistence_retention.png')

def wav_extraction_selftest():
    from scipy.io import wavfile
    import validate_fifth_uavirbase as v
    class Probe:
        @staticmethod
        def extract(a,plan):
            require(a.shape==(v.FS,) and np.isfinite(a).all(),'Invalid converted window')
            return {'power':float(np.mean(a*a))},{'mean':float(np.mean(a))}
    class Failure:
        @staticmethod
        def extract(a,plan): raise RuntimeError('intentional extraction failure')
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'test.wav'
        x=np.zeros(((WARMUP+1)*v.SRC_FS,8),dtype=np.int32)
        x[:,v.CHANNEL]=np.tile(np.rint(2**28*np.sin(2*np.pi*200*np.arange(v.SRC_FS)/v.SRC_FS)).astype(np.int32),WARMUP+1)
        wavfile.write(f,v.SRC_FS,x)
        n,raw,prep,times=extract_wav_features(f,v,Probe,None)
        assert n==WARMUP+1 and len(raw)==len(prep)==len(times)==n
        expected=v.convert(x[:v.SRC_FS,v.CHANNEL],v.SRC_FS).astype(float)/32768.
        np.testing.assert_allclose(raw[0]['power'],np.mean(expected**2),rtol=1e-12)
        try: extract_wav_features(f,v,Failure,None)
        except RuntimeError as err: assert str(err)=='intentional extraction failure'
        else: raise AssertionError('Expected injected failure')
        f.unlink()  # Must also succeed on Windows after an exception.
    print('Actual PCM32 converter, channel selection and exception-safe WAV cleanup: PASS',flush=True)

def selftest():
    wav_extraction_selftest()
    assert threshold(np.arange(20))==18 and threshold(np.arange(10))==9
    x=np.r_[np.zeros(10),np.ones(50)*5];a=receive(x,'rolling');b=receive(x,'gated');assert a.decision.iloc[10] and not a.decision.iloc[-1] and b.decision.iloc[-1]
    for pol in POLICIES:
        a=receive(x,pol);z=receive(np.r_[x[:25],np.ones(10)*99],pol);pd.testing.assert_frame_equal(a.iloc[:25].reset_index(drop=True),z.iloc[:25].reset_index(drop=True));assert not a.ready.iloc[:10].any()
    p,_=evaluate(synthetic_streams());m,c,g,e=summarize(p)
    a=p[(p.scenario=='persistent_signal')&(p.score_name=='V1')];b=p[(p.scenario=='background_step')&(p.score_name=='V1')];np.testing.assert_array_equal(a.decision,b.decision);assert m[(m.scenario=='background_step')].PD.isna().all()
    # Fake four-domain archived table; group membership preserved and each window used once.
    rows=[]
    for d in DOMAINS:
        for lab in ['background','drone']:
            for i in range(24):rows.append(dict(domain=d,filename=f'{lab}{i}',group=f'{lab}{i//6}',label=lab,stratum=lab,**{k:float(i%6)+(10 if lab=='drone' else 0) for k in SCORES}))
    q=pd.DataFrame(rows);s=archived_streams(q);assert all(len(z)==48 and z.filename.nunique()==48 for *_,z in s)
    pp,_=evaluate(s+synthetic_streams());mm,cc,gg,ee=summarize(pp)
    with tempfile.TemporaryDirectory() as td:plots(pp,mm,cc,ee,Path(td));assert len(list(Path(td).glob('*.png')))==6
    print('Synthetic causal prefix invariance, threshold ties, persistent contamination, label blindness, replay inventory and six figures: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--archive',type=Path,default=ARCHIVE);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--archived-only',action='store_true',help='Skip consecutive waveform extraction (optional reduced experiment)');args=ap.parse_args();selftest()
    if args.self_test:return
    require(not OUT.exists(),'Output directory exists; preserve or rename before rerun');t0=time.perf_counter();h={};check(__file__,h);prov=read(check(PREV/'provenance.json',h));q=pd.read_csv(check(PREV/'features.csv',h,prov['outputs']['features.csv']))
    require(len(q)==2854 and not q.duplicated(['domain','filename']).any(),'Archived inventory');require(set(q.domain)==set(DOMAINS+['DDL']),'Unexpected domains');require(np.isfinite(q[SCORES].to_numpy()).all(),'Invalid score')
    require(q.groupby('domain').size().to_dict()=={'DDL':200,'ITU':824,'SEU':224,'Svanstrom':890,'UaVirBASE':716},'Domain counts')
    streams=archived_streams(q)+synthetic_streams();real=None
    if not args.archived_only:
        real,selection,extraction=extract_consecutive(args,h,q);streams+=consecutive_streams(real)
    p,rt=evaluate(streams);m,c,g,e=summarize(p)
    OUT.mkdir(parents=True,exist_ok=False)
    for name,v in dict(window_trace=p,metrics=m,condition_metrics=c,group_metrics=g,event_runs=e,receiver_timing=rt).items():v.to_csv(OUT/(name+'.csv'),index=False)
    if real is not None:
        for name,v in dict(consecutive_scores=real,recording_selection=selection,extraction_timing=extraction).items():v.to_csv(OUT/(name+'.csv'),index=False)
    plots(p,m,c,e,OUT)
    # Archive already verified via full hash; avoid a second 13.8 GB read.
    # No writer opens the ZIP; other inputs get full post-run checks.
    for path,expected in h.items():
        if not args.archived_only and path==args.archive.resolve():continue
        require(sha(path)==expected,'Input changed '+str(path))
    write(OUT/'protocol_and_provenance.json',dict(scope='exploratory score-domain causal study; all domains previously examined; not field validation',warmup_windows=WARMUP,history_windows=HISTORY,nominal_reference_tail=PFA_TARGET,gate_timeout_windows=HOLD,strict_greater=True,seed=SEED,score_names=SCORES,policies=POLICIES,archived='each binary domain and startup scenario uses each archived window once; deterministic shuffled group blocks; not chronological',consecutive='fixed channel 0, all 4 ambient plus first 4 metadata-sorted drone recordings per geometry; complete 1 s windows independently resampled; single-label recordings plus artificial stitched drone and background-switch episodes; background reused across episodes',ddl='positive only, excluded from adaptive binary benchmark',labels='used only to construct scenarios and evaluate; receiver gets only scalar scores',statistics='descriptive window rates conditional on readiness; no independent-event or guaranteed CFAR claim; no tuning',elapsed_s=time.perf_counter()-t0,inputs={str(k):v for k,v in h.items()},outputs={x.name:sha(x) for x in OUT.iterdir()}))
    print('\nCAUSAL ARCHIVED REPLAY (V1)\n'+m[(m.kind=='archived_block_replay')&(m.score_name=='V1')][['domain','scenario','policy','PD','PFA','BA','coverage','update_rate']].round(4).to_string(index=False))
    print('\nCONSECUTIVE RECORDING AND STITCHED RESULTS\n'+m[m.kind.isin(['natural_single_recording','stitched_consecutive_blocks','stitched_background_switch'])][['kind','score_name','policy','PD','PFA','BA','coverage']].round(4).to_string(index=False))
    print('Saved:',OUT,'; elapsed:',round(time.perf_counter()-t0,1),'s; no model changes.',flush=True)

if __name__=='__main__':main()
