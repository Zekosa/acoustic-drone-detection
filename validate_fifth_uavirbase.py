"""Independent UaVirBASE validation, using frozen repository models only.
Run in acoustic-drone-dsp root. Default download is 13.8 GB; --archive accepts a local original zip.
No fifth-dataset model fitting, threshold calibration, or tuning.
"""
import argparse, hashlib, json, shutil, subprocess, tempfile, time, zipfile
from pathlib import Path, PurePosixPath
from math import gcd
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/fifth_uavirbase_frozen'
DATA=ROOT/'data/external/uavirbase'
URL='https://zenodo.org/records/15391924/files/Microphone_array.zip?download=1'
MD5='3c4081511630f8045fda0347cac45534'
SIZE=13783664678
FS=22050; SRC_FS=96000; CHANNEL=0
ARMS=('background_only','background_helicopter','background_replay','all_specialists','soft_veto')
FOCUS=('V1','Harmonic','ACF','Temporal','RF_fit_robust','Depth4_cal2','ITU_argmax','Hybrid_cal2','fusion3_frozen','task_all_specialists_vote3','task_soft_veto_vote3')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def digest(p,alg='sha256'):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()
def get_archive(p):
    if not p.exists() or p.stat().st_size!=SIZE:
        require(p.stat().st_size<SIZE if p.exists() else True,'Unexpected archive size; restore original file')
        p.parent.mkdir(parents=True,exist_ok=True)
        curl=shutil.which('curl.exe') or shutil.which('curl')
        require(curl,'curl not available: download original archive from '+URL+' and pass --archive')
        print('Downloading original 13.8 GB archive; resume supported:',p,flush=True)
        subprocess.run([curl,'--fail','--location','--retry','5','--retry-delay','5','--continue-at','-','--output',str(p),URL],check=True)
    require(p.stat().st_size==SIZE,'Incomplete archive; rerun to resume')
    print('Verifying published archive MD5...',flush=True)
    require(digest(p,'md5')==MD5,'Archive MD5 mismatch; do not use this file')
    return digest(p)
def inventory(z):
    names=z.namelist();require(len(names)==len(set(names)),'Duplicate ZIP member')
    rows=[]
    for name in sorted(n for n in names if PurePosixPath(n).name=='label.json'):
        parent=PurePosixPath(name).parent;wav=str(parent/'output.wav')
        if wav not in names:continue
        raw=z.read(name);meta=json.loads(raw);d=meta['drone'];source=d['sound_source'].strip().lower()
        require(source in ('drone','ambient noise'),'Unrecognized metadata label: '+source)
        label='drone' if source=='drone' else 'background'
        if label=='drone':require(str(d.get('type','')).strip().lower()=='dji mavic 3 cine','Unexpected drone type')
        rows.append(dict(group=str(parent),wav=wav,metadata=name,metadata_sha256=hashlib.sha256(raw).hexdigest(),label=label,stratum=label,distance_m=float(d['distance']) if label=='drone' else None,height_m=float(d['height']) if label=='drone' else None))
    require(len(rows)==132 and sum(r['label']=='drone' for r in rows)==128,'Expected 128 drone + 4 ambient recordings')
    require(len({r['group'] for r in rows})==132,'Group duplication')
    return rows

def starts(label,seconds):
    # Prespecified without inspecting scores: four interior seconds per 40-s drone file;
    # ordinary background sampled every two seconds, with a one-second edge guard.
    if label=='drone':
        require(seconds>=36,'Drone recording shorter than declared sampling protocol')
        return [5,15,25,35]
    return list(range(1,int(seconds)-1,2))

def convert(x,sr):
    require(x.ndim==1 and x.dtype==np.int32 and sr==SRC_FS and len(x)==sr,'Expected one second PCM32 at 96 kHz')
    g=gcd(sr,FS);a=resample_poly(x.astype(np.float64)/2147483648.,FS//g,sr//g)*32768.
    require(a.shape==(FS,) and np.isfinite(a).all(),'Resampling failure')
    # Use continuous-valued PCM counts, like earlier external SEU/DDL; no peak normalization.
    return a

def prepare(archive,rows,out):
    v=[];pcm=[]
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=DATA) as td:
        for i,r in enumerate(rows):
            f=Path(td)/'recording.wav'
            with z.open(r['wav']) as src,f.open('wb') as dst:shutil.copyfileobj(src,dst,4*1024*1024)
            sr,x=wavfile.read(f,mmap=True)
            require(sr==SRC_FS and x.ndim==2 and x.shape[1]==8 and x.dtype==np.int32,'Unexpected WAV format '+r['wav'])
            for sec in starts(r['label'],len(x)/sr):
                y=convert(x[sec*sr:(sec+1)*sr,CHANNEL],sr)
                v.append(dict(filename=f"{i:03d}_{sec:04d}.wav",group=r['group'],label=r['label'],stratum=r['stratum'],source_wav=r['wav'],start_seconds=sec,distance_m=r['distance_m'],height_m=r['height_m'],channel=CHANNEL,waveform_sha256=hashlib.sha256(y.tobytes()).hexdigest()))
                pcm.append(y)
            del x;f.unlink()
            if (i+1)%10==0 or i+1==len(rows):print(f'Prepared {i+1}/{len(rows)} recordings; {len(v)} windows',flush=True)
    q=pd.DataFrame(v);a=np.stack(pcm);require(q.filename.is_unique and len(q)==len(a),'Window inventory')
    q.to_csv(out/'manifest.csv',index=False);np.save(out/'pcm_counts.npy',a,allow_pickle=False)
    return q,a

def check_output(folder,name):
    p=folder/name;prov=read(folder/'provenance.json');require(digest(p)==prov['outputs'][name],'Archive output mismatch '+str(p));return p

def frozen_configs(task,old):
    tf=ROOT/'results/task_aware_dsp';ff=ROOT/'results/final_bounded_detector';of=ROOT/'results/dsp_local_transfer_study'
    tp=read(tf/'provenance.json');op=read(of/'provenance.json')
    require(digest(Path(task.__file__))==tp['script_sha256'],'Task-aware script changed')
    require(digest(Path(old.__file__))==op['inputs'][str(Path(old.__file__).resolve().relative_to(ROOT))],'Optimizer script changed')
    cat=check_output(tf,'candidate_catalog.json');require(read(cat)==json.loads(json.dumps(old.CAT)),'Catalog differs')
    bundles=read(check_output(tf,'fold_architectures.json'));final=read(check_output(ff,'frozen_primary_candidate.json'))
    for rel,expected in final.get('source_sha256',{}).items():
        require(digest(ROOT/rel)==expected,'Final fusion source changed: '+rel)
    # The task-aware folds for DDL were fitted only on the three binary development domains.
    # Reuse those exact banks and thresholds; a three-fold majority is declared now, before data access.
    selected={}
    for arm in ARMS:
        a=sorted([b for b in bundles if b['target']=='DDL' and b['mode']=='pooled_group_held_out' and b['arm']==arm],key=lambda b:b['fold'])
        require([b['fold'] for b in a]==[0,1,2] and all(set(b['sources'])=={'ITU','Svanstrom','SEU'} for b in a),'Missing archived task-aware folds')
        selected[arm]=a
    return selected,final['model'],[tf/'provenance.json',tf/'fold_architectures.json',cat,ff/'provenance.json',ff/'frozen_primary_candidate.json',of/'provenance.json']

def task_scores(task,features,bundles):
    s={}
    for arm,folds in bundles.items():
        margins=[]
        for b in folds:
            branch=task.branch_scores(features,b['bank']);require(task.use_tasks(arm,branch)==b['active_tasks'],'Active tasks mismatch')
            margins.append(task.combined(branch,b['active_tasks'],arm)-b['threshold'])
        a=np.stack(margins);s['task_'+arm+'_vote3']=np.median(a,axis=0)
        require(np.array_equal(s['task_'+arm+'_vote3']>0,(a>0).sum(axis=0)>=2),'Vote parity')
        for k,r in enumerate(a):s[f'task_{arm}_fold{k}']=r
    return s

def auc(y,s):
    y=np.asarray(y,bool);n=y.sum();m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m))

def metrics(q,d,s):
    y=q.label.eq('drone').to_numpy();rng=np.random.default_rng(42);rows=[];groups=[]
    ix={cl:[np.flatnonzero(q.group.eq(g).to_numpy()) for g in sorted(q.loc[q.label.eq(cl),'group'].unique())] for cl in ('drone','background')}
    draws={cl:rng.integers(len(a),size=(2000,len(a))) for cl,a in ix.items()}
    for n,p in d.items():
        p=np.asarray(p,bool);rate=[];ci=[];macro=[]
        for cl,a in ix.items():
            count=np.array([p[z].sum() for z in a]);size=np.array([len(z) for z in a]);k=draws[cl];rate.append(count.sum()/size.sum());macro.append(np.mean(count/size));ci.extend(np.quantile(count[k].sum(1)/size[k].sum(1),[.025,.975]))
            for z,c,N in zip(a,count,size):groups.append(dict(model=n,group=q.group.iloc[z[0]],label=cl,windows=N,positive=c,rate=c/N))
        rows.append(dict(model=n,PD=rate[0],PFA=rate[1],BA=(rate[0]+1-rate[1])/2,AUC=auc(y,s[n]) if n in s else np.nan,PD_group_macro=macro[0],PFA_group_macro=macro[1],PD_lo=ci[0],PD_hi=ci[1],PFA_lo=ci[2],PFA_hi=ci[3]))
    return pd.DataFrame(rows),pd.DataFrame(groups)

def plots(m,g,q,s,out):
    z=m.set_index('model').loc[[n for n in FOCUS if n in m.model.values]];fig,ax=plt.subplots(1,3,figsize=(17,6),layout='constrained')
    for a,col in zip(ax,['PD','PFA','AUC']):a.barh(z.index,z[col]);a.set(xlim=(0,1),title=col);a.invert_yaxis();a.grid(axis='x',alpha=.2)
    fig.suptitle('UaVirBASE: frozen operating points and ROC-AUC');fig.savefig(out/'01_frozen_metrics.png',dpi=150);plt.close(fig)
    y=q.label.eq('drone').to_numpy();fig,ax=plt.subplots(figsize=(8,7),layout='constrained')
    for n in z.index:
        v=s[n];order=np.argsort(-v,kind='stable');v=v[order];yy=y[order];end=np.r_[np.flatnonzero(np.diff(v)),len(v)-1];ax.plot(np.r_[0,np.cumsum(~yy)[end]/sum(~y)],np.r_[0,np.cumsum(yy)[end]/sum(y)],label=n);ax.scatter(z.loc[n,'PFA'],z.loc[n,'PD'],s=15)
    ax.plot([0,1],[0,1],'--',color='gray');ax.axvline(.05,ls=':',color='gray');ax.set(xlabel='PFA',ylabel='PD',title='Retrospective ROC; dots = frozen decisions',xlim=(0,1),ylim=(0,1.02));ax.legend(fontsize=8);fig.savefig(out/'02_roc.png',dpi=150);plt.close(fig)
    bg=g[(g.label=='background')&g.model.isin(z.index)];fig,ax=plt.subplots(figsize=(12,6),layout='constrained');bg.pivot(index='model',columns='group',values='rate').loc[z.index].plot.bar(ax=ax);ax.set(ylabel='PFA',ylim=(0,1),title='Four background recordings, separately');ax.legend(fontsize=7);fig.savefig(out/'03_background_recordings.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained');p=q[q.label=='drone'].copy();
    for n in z.index:p[n]=(s[n][y]>0).astype(float)
    p.groupby(['distance_m','height_m'])[list(z.index)].mean().plot.bar(ax=ax);ax.set(ylabel='PD',ylim=(0,1),title='Detection by recording geometry (descriptive)');ax.legend(fontsize=7);fig.savefig(out/'04_conditions.png',dpi=150);plt.close(fig)

def selftest():
    t=np.arange(SRC_FS)/SRC_FS;x=(np.sin(2*np.pi*250*t)*.1*2**31).astype(np.int32);p=convert(x,SRC_FS);assert p.shape==(FS,) and .069<np.sqrt(np.mean((p/32768)**2))<.072
    assert starts('drone',40)==[5,15,25,35] and starts('background',6)==[1,3]
    q=pd.DataFrame(dict(label=['drone','drone','background','background'],group=['a','b','c','d']));s={'x':np.array([2.,1.,-1.,-2.])};m,g=metrics(q,{'x':s['x']>0},s);assert m.PD.iloc[0]==1 and m.PFA.iloc[0]==0 and m.AUC.iloc[0]==1 and len(g)==4;assert auc([True,False],[0,0])==.5
    print('Synthetic resampling, selection, tied AUC and group metrics: PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,default=DATA/'Microphone_array.zip');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    require(not (OUT/'completed.json').exists(),'Completed independent evaluation exists: preserve it')
    import evaluate_receiver_sensitivity as receiver
    import evaluate_gain_sensitivity as gain
    import evaluate_all_frozen_test as ref
    import optimize_dsp_all_domains as old
    import evaluate_task_aware_dsp as task
    import evaluate_physics_features as phy
    import evaluate_final_bounded_detector as final
    ctx=receiver.load_context(a);h=ctx['h'];bundles,model,paths=frozen_configs(task,old)
    for p in [Path(__file__),Path(receiver.__file__),Path(gain.__file__),Path(ref.__file__),Path(old.__file__),Path(task.__file__),Path(phy.__file__),Path(final.__file__),*paths]:ref.add(h,p)
    ref.verify(h);DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(dataset='UaVirBASE v1.0, DOI 10.5281/zenodo.15391924',archive_md5=MD5,archive_bytes=SIZE,channel=CHANNEL,source_fs=SRC_FS,target_fs=FS,drone_start_seconds=[5,15,25,35],ambient_rule='1 s windows starting at 1,3,5,... with 1 s end guard',preprocess='PCM32 to full-scale float, resample_poly independently per window, multiply by 32768; no gain normalization',primary_models=list(FOCUS),historical_policies=ctx['families'],fusion3=model,task_aware_bundles=bundles,task_aware_rule='median of three archived signed fold margins; strict >0 (majority); report each fold too',no_target_fit=True,negative_recordings=4,bootstrap='2000 recording-level resamples by class; only four negative recordings, descriptive',inputs_sha256={str(k):v for k,v in h.items()})
    lock=OUT/'protocol.json'
    if lock.exists():require(read(lock)==protocol,'Existing protocol differs; preserve it')
    else:write(lock,protocol)
    lh=digest(lock);print('Frozen protocol SHA256:',lh,flush=True)
    t0=time.perf_counter();a.archive=a.archive.resolve();require(a.archive.exists() or a.archive== (DATA/'Microphone_array.zip').resolve(),'Custom archive not found')
    archive_sha=get_archive(a.archive);t1=time.perf_counter()
    with zipfile.ZipFile(a.archive) as z:rows=inventory(z)
    write(OUT/'recordings.json',rows);q,pcm=prepare(a.archive,rows,OUT);t2=time.perf_counter()
    # Gain inference does not receive target labels: supply only row identities.
    d,s,F=gain.infer(ctx,q[['filename']].copy(),pcm);require(len(d)==35,'Historical policy count mismatch')
    for n in ('Harmonic','ACF','Temporal'):s[n]=F['margin::'+n].to_numpy();d[n]=s[n]>0
    t3=time.perf_counter();features=pd.DataFrame([phy.extract(x) for x in pcm]);features['harmonic_margin']=s['Harmonic'];s['fusion3_frozen']=final.score(model,features)-model['threshold'];d['fusion3_frozen']=s['fusion3_frozen']>0
    t4=time.perf_counter();new=pd.DataFrame([old.extract(x) for x in pcm],columns=old.NEW);s.update(task_scores(task,new,bundles));d.update({n:v>0 for n,v in s.items() if n.startswith('task_')});t5=time.perf_counter()
    require(set(s)<=set(d) and set(FOCUS)<=set(s) and all(np.isfinite(v).all() for v in s.values()),'Scores incomplete/nonfinite');require(all(np.array_equal(s[n]>0,d[n]) for n in s),'Score parity')
    m,g=metrics(q,d,s);m.to_csv(OUT/'metrics.csv',index=False);g.to_csv(OUT/'recording_metrics.csv',index=False);pd.concat([q,pd.DataFrame(s).add_prefix('score::'),pd.DataFrame(d).add_prefix('decision::')],axis=1).to_csv(OUT/'decisions_scores.csv',index=False);plots(m,g,q,s,OUT)
    timing={'download_and_hash_s':t1-t0,'preparation_s':t2-t1,'historical_shared_batch_s':t3-t2,'fusion3_extra_batch_s':t4-t3,'task_aware_full_feature_bank_batch_s':t5-t4,'windows':len(q),'note':'Batch runtime including feature extraction; not optimized single-policy embedded latency.'};write(OUT/'timing.json',timing)
    ref.verify(h);require(digest(lock)==lh,'Protocol changed');write(OUT/'completed.json',dict(protocol_sha256=lh,archive_sha256=archive_sha,outputs_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name!='completed.json'},timing=timing))
    print('\nINDEPENDENT UAVIRBASE RESULTS\n'+m[m.model.isin(FOCUS)].round(4).to_string(index=False));print('All frozen inputs unchanged; saved',OUT,flush=True)
if __name__=='__main__':main()
