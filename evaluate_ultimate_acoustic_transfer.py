"""Bounded acoustic transfer-learning campaign. Run beside the prior verified scripts.
All five domains are development-exposed. No earlier result is modified.
Default: one supervisor, 6h wall-clock budget, checkpointed subprocess stages.
Public pretrained checkpoints are downloaded as safetensors; no remote code.
Optional external manifest is evaluated once, with source-only selection.
"""
from pathlib import Path
import argparse, sys, os, time, json, hashlib, subprocess, traceback, zipfile, shutil, platform, math
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
import evaluate_cnn_feature_discovery as c
import evaluate_domain_invariant_acoustic_features as d
import evaluate_joint_acoustic_estimation as j

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ultimate_acoustic_transfer'
MODELS={'ast':'MIT/ast-finetuned-audioset-10-10-0.4593','clap':'laion/clap-htsat-unfused'}
BANDS=[(80,300),(300,1500),(1500,4500),(4500,6500),(6500,8000)]
SEED=20261214
BASE=c.BASE
DSP=d.CAND+['rms_dbfs','spectral_flatness','local_score','source_fraction','residual_high_relative','source_spacing','supported_harmonics']
# Historical frozen scores are never used as trainable features: may have ITU training exposure.
FUSION_BASE='Harmonic'  # historical comparator; hybrid using this is labeled separately

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def js(p,v):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def csv(p,q):
    p=Path(p);t=p.with_suffix('.tmp');q.to_csv(t,index=False);t.replace(p)

def npz(p,**kw):
    p=Path(p);t=p.with_suffix('.tmp');
    with t.open('wb') as f:np.savez_compressed(f,**kw)
    t.replace(p)

def npy(p,x):
    p=Path(p);t=p.with_suffix('.tmp')
    with t.open('wb') as f:np.save(f,x,allow_pickle=False)
    t.replace(p)

def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype=np.float32).tobytes()).hexdigest()

def concepts(x):
    maps,v=d.expanded_maps(x);p=j.psd(x);r,b,s=j.estimate(p[None,:],'local');r=r.iloc[0];band=(j.F>=4500)&(j.F<6500)
    v.update(local_score=float(r.score),source_fraction=float(r.source_fraction),residual_high_relative=float(b[0,band].sum()/max(b.sum(),j.EPS)),source_spacing=float(r.candidate_hz),supported_harmonics=float(r.supported_harmonics))
    return maps,v

def load_external(path,seen):
    # Explicit, user-provided provenance; no automated inference of labels from names.
    from scipy.io import wavfile
    p=Path(path).resolve();m=pd.read_csv(p);required={'path','label','group','stratum','source','sha256'}
    require(required<=set(m),'External manifest columns: '+str(sorted(required)))
    require(m[list(required)].notna().all().all(),'Missing external provenance')
    require(set(m.label)=={'drone','background'},'External requires both binary labels')
    require(m.path.is_unique,'Duplicate external file')
    rows=[];xx=[]
    for r in m.itertuples(index=False):
        fp=(p.parent/str(r.path)).resolve();require(fp.is_relative_to(p.parent),'External path escapes manifest directory');require(sha(fp)==str(r.sha256),'External hash mismatch')
        fs,a=wavfile.read(fp);require(a.dtype in (np.dtype('int16'),np.dtype('int32'),np.dtype('float32'),np.dtype('float64')),'External unsupported WAV format')
        if a.ndim==2:a=a[:,0]
        if a.dtype.kind=='i':a=a.astype(np.float64)/(2**(8*a.dtype.itemsize-1))
        else:a=a.astype(np.float64)
        require(np.isfinite(a).all() and np.max(np.abs(a))<=1.01,'External non-normalized WAV')
        g=math.gcd(int(fs),c.FS);a=resample_poly(a,c.FS//g,int(fs)//g)
        n=len(a)//c.FS;require(n>0,'External WAV shorter than one second')
        # Up to 8 evenly spaced full windows per recording, fixed before scoring.
        for k in np.unique(np.linspace(0,n-1,min(n,8)).astype(int)):
            x=np.asarray(a[k*c.FS:(k+1)*c.FS],np.float32);h=digest(x);require(h not in seen,'Exact duplicate external PCM');seen.add(h)
            _,v=concepts(x);rows.append(dict(domain='External',filename=f'{r.path}#{k}',group=str(r.group),group_key='External|'+str(r.group),label=r.label,stratum=r.stratum,fold=-1,source=str(r.source),waveform_hash=h,**v));xx.append(x)
    q=pd.DataFrame(rows);require(q.groupby('label').group_key.nunique().min()>=2,'External needs at least two groups per label')
    return q,np.stack(xx)

def prepare(out,external=None):
    marker=out/'inventory.json'
    if marker.exists():
        meta=read(marker);require(meta['external_manifest']==(str(Path(external).resolve()) if external else None),'External setting changed; use new output');
        for f,h in meta['cache_hashes'].items():require(sha(out/f)==h,'Inventory cache corrupted '+f)
        for f,h in meta['input_hashes'].items():require(sha(f)==h,'Prior input changed '+f)
        print('Verified existing inventory cache',flush=True);return
    wave=[];original=c.maps_and_concepts
    def grab(x):
        wave.append(np.asarray(x,np.float32));return concepts(x)
    try:
        c.maps_and_concepts=grab;q,_,h=c.load_real()
    finally:c.maps_and_concepts=original
    for mod in (d,j):h[Path(mod.__file__).resolve()]=sha(mod.__file__)
    x=np.stack(wave);require(len(x)==len(q)==2854,'Unexpected archive size');q['waveform_hash']=[digest(v) for v in x]
    q['source']='historical archive';seen=set(q.waveform_hash)
    if external:
        e,ex=load_external(external,seen);q=pd.concat([q,e],ignore_index=True);x=np.concatenate([x,ex]);h[Path(external).resolve()]=sha(external)
    require(np.isfinite(q[DSP].to_numpy(float)).all(),'Nonfinite DSP features')
    csv(out/'inventory.csv',q);npy(out/'pcm.npy',x)
    js(marker,{'external_manifest':str(Path(external).resolve()) if external else None,'cache_hashes':{f:sha(out/f) for f in ('inventory.csv','pcm.npy')},'input_hashes':{str(k):v for k,v in h.items()},'script_sha256':sha(__file__)})
    print('Inventory and waveform cache complete',len(q),flush=True)

def inventory(out):
    meta=read(out/'inventory.json');require(meta['script_sha256']==sha(__file__),'Script changed after inventory; choose new output')
    q=pd.read_csv(out/'inventory.csv');x=np.load(out/'pcm.npy',mmap_mode='r',allow_pickle=False);require(x.shape==(len(q),c.FS),'PCM inventory shape');return q,x

def transform(x,view,i=0):
    x=np.array(x,np.float64,copy=True)
    if view=='raw':return x.astype(np.float32)
    if view.startswith('rawgain'):return (x*10**(int(view[7:])/20)).astype(np.float32)
    # Global RMS gain centering, no clipping. Very weak signals capped at +40 dB.
    x=x-x.mean();r=np.sqrt(np.mean(x*x));x*=min(100.,.05/max(r,1e-10))
    if view=='norm':return x.astype(np.float32)
    if view=='aug':
        rng=np.random.default_rng(SEED+i);f=np.fft.rfftfreq(len(x),1/c.FS);u=2*f/(c.FS/2)-1
        h=10**((rng.uniform(-7,7)*u+rng.uniform(-4,4)*np.cos(np.pi*u+rng.uniform(-np.pi,np.pi)))/20)
        x=np.fft.irfft(np.fft.rfft(x)*h,n=len(x));noise=rng.standard_normal(len(x));noise=np.fft.irfft(np.fft.rfft(noise)/(1+f/500)**rng.uniform(0,1.3),n=len(x));snr=rng.uniform(8,25);x+=noise*np.sqrt(np.mean(x*x))/max(np.sqrt(np.mean(noise*noise)),1e-10)*10**(-snr/20)
        return x.astype(np.float32)
    if view.startswith('occ'):
        lo,hi=BANDS[int(view[3:])];f=np.fft.rfftfreq(len(x),1/c.FS);z=np.fft.rfft(x);z[(f>=lo)&(f<hi)]=0;return np.fft.irfft(z,n=len(x)).astype(np.float32)
    raise ValueError(view)

def model_dir(out,name):
    from huggingface_hub import HfApi,snapshot_download
    info=out/(name+'_revision.json')
    if info.exists():rev=read(info)['revision']
    else:
        rev='79b58ed25fc00386262a2bea4b19fd21dc4310a0' if name=='clap' else HfApi().model_info(MODELS[name]).sha;js(info,{'repo':MODELS[name],'revision':rev})
    # Explicitly disallow pickle checkpoints and downloaded source code.
    p=Path(snapshot_download(MODELS[name],revision=rev,allow_patterns=['config.json','preprocessor_config.json','model.safetensors','model.safetensors.index.json','model-*.safetensors']))
    require(any(p.glob('*.safetensors')),'No safetensors checkpoint '+name)
    meta=read(info);files={v.name:sha(v) for v in p.glob('*.safetensors')};require('files' not in meta or meta['files']==files,'Pretrained checkpoint hash changed');meta['files']=files;js(info,meta);return p

def get_model(out,name,device):
    from transformers import AutoFeatureExtractor
    if name=='ast':
        from transformers import ASTModel as cls
    else:
        from transformers import ClapAudioModelWithProjection as cls
    p=model_dir(out,name);processor=AutoFeatureExtractor.from_pretrained(p,trust_remote_code=False,local_files_only=True)
    net,loading=cls.from_pretrained(p,use_safetensors=True,local_files_only=True,output_loading_info=True)
    require(not loading.get('missing_keys') and not loading.get('mismatched_keys') and not loading.get('error_msgs'),'Checkpoint missing or mismatched parameters: '+str(loading));net=net.to(device).eval()
    return net,processor,int(processor.sampling_rate)

def batch_inputs(proc,sr,xx,device,name):
    g=math.gcd(c.FS,sr);a=[resample_poly(v,sr//g,c.FS//g).astype(np.float32) for v in xx]
    kw={'sampling_rate':sr,'return_tensors':'pt'}
    if name=='clap':kw.update(padding='repeatpad',truncation='rand_trunc')
    return {k:v.to(device) for k,v in proc(a,**kw).items() if torch.is_tensor(v)}

def extract(net,proc,sr,xx,device,name):
    inputs=batch_inputs(proc,sr,xx,device,name)
    result=net(**inputs)
    return result.pooler_output if name=='ast' else result.audio_embeds

def occlusion_indices(q):
    # Deterministic recording representatives, stratified by group and label, no score selection.
    z=q[q.domain.ne('External')].sort_values(['domain','group_key','label','filename']);return np.sort(z.drop_duplicates(['group_key','label']).index.to_numpy())

def embeddings(out,name,view,device,batch):
    q,x=inventory(out);ids=occlusion_indices(q) if view.startswith(('occ','rawgain')) else np.arange(len(q));path=out/f'{name}_{view}.npz';chunks=out/f'{name}_{view}_chunks_b{batch}';chunks.mkdir(exist_ok=True)
    if path.exists():
        stamp=out/f'{name}_{view}_sha256.json'
        if stamp.exists():
            meta=read(stamp);require(meta['sha256']==sha(path) and meta['inventory_sha256']==sha(out/'inventory.csv'),'Embedding cache hash mismatch')
        with np.load(path,allow_pickle=False) as z:require(np.array_equal(z['ids'],ids) and np.isfinite(z['emb']).all(),'Bad final embedding cache')
        return
    net,proc,sr=get_model(out,name,device);t=time.monotonic();parts=[];dur=[]
    for a in range(0,len(ids),batch):
        ix=ids[a:a+batch];fp=chunks/f'{a:06d}.npz'
        if fp.exists():
            with np.load(fp,allow_pickle=False) as z:require(np.array_equal(z['ids'],ix),'Chunk identity');e=z['emb']
        else:
            bt=time.monotonic()
            with torch.inference_mode():e=extract(net,proc,sr,[transform(x[i],view,int(i)) for i in ix],device,name).cpu().float().numpy()
            dur.append((time.monotonic()-bt)/len(ix))
            require(np.isfinite(e).all() and e.shape[0]==len(ix),'Bad embedding');npz(fp,ids=ix,emb=e)
        parts.append(e)
        if (a//batch)%20==0:print(f'{name}/{view}: {min(a+batch,len(ids))}/{len(ids)}; {time.monotonic()-t:.1f}s',flush=True)
    npz(path,ids=ids,emb=np.concatenate(parts));js(out/f'{name}_{view}_sha256.json',{'sha256':sha(path),'inventory_sha256':sha(out/'inventory.csv')});js(out/f'{name}_{view}_timing.json',{'seconds_this_invocation':time.monotonic()-t,'windows':len(ids),'batch':batch,'device':device,'uncached_batches':len(dur),'median_seconds_per_window_in_uncached_batch':float(np.median(dur)) if dur else None,'p95_seconds_per_window_in_uncached_batch':float(np.quantile(dur,.95)) if dur else None,'note':'Batch-average latency includes resampling and preprocessing, not acquisition or embedded execution.'})

def complete_embeddings(out,q):
    data={}
    for name in MODELS:
        for view in ['raw','norm','aug','rawgain-12','rawgain+12']+[f'occ{i}' for i in range(len(BANDS))]:
            p=out/f'{name}_{view}.npz'
            if p.exists():
                stamp=out/f'{name}_{view}_sha256.json'
                if stamp.exists():
                    meta=read(stamp);require(meta['sha256']==sha(p) and meta['inventory_sha256']==sha(out/'inventory.csv'),'Embedding cache hash mismatch')
                with np.load(p,allow_pickle=False) as z:
                    ids=z['ids'];e=z['emb'];require(np.isfinite(e).all(),'Invalid embedding cache');require(np.array_equal(ids,occlusion_indices(q) if view.startswith(('occ','rawgain')) else np.arange(len(q))),'Cache index mismatch');data[name+'_'+view]=(ids,e)
    return data

def half_groups(q,tr):
    z=q.iloc[tr];rng=np.random.default_rng(SEED);keep=set()
    for _,v in z.groupby(['domain','label']):
        gs=np.array(sorted(v.group_key.unique()));rng.shuffle(gs);keep.update(gs[:max(1,len(gs)//2)])
    return tr[z.group_key.isin(keep).to_numpy()]

def standard_fit(x,tr,w):
    s=StandardScaler().fit(x[tr],sample_weight=w);return s

def train_probe(x,q,tr,ca,ev,aug=None,kind='linear'):
    w=c.weights(q.iloc[tr]);y=q.label.eq('drone').to_numpy(np.int64);s=standard_fit(x,tr,w);a=s.transform(x[tr]);b=s.transform(x[ca]);e=s.transform(x[ev]);yy=y[tr];ww=w*len(w)
    if aug is not None:a=np.concatenate([a,s.transform(aug[tr])]);yy=np.tile(yy,2);ww=np.tile(ww,2)
    if kind=='pca':
        p=PCA(n_components=min(32,a.shape[0]-1,a.shape[1]),random_state=SEED,svd_solver='randomized').fit(a);a,b,e=p.transform(a),p.transform(b),p.transform(e)
    else:p=None
    if kind=='adapter':
        torch.manual_seed(SEED);net=nn.Sequential(nn.Linear(a.shape[1],64),nn.LayerNorm(64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01);rng=np.random.default_rng(SEED)
        for _ in range(8):
            for k in np.array_split(rng.choice(len(a),len(a),replace=True,p=ww/ww.sum()),max(1,int(np.ceil(len(a)/64)))):
                opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(net(torch.tensor(a[k],dtype=torch.float32)).flatten(),torch.tensor(yy[k],dtype=torch.float32));loss.backward();opt.step()
        net.eval()
        def score(z):
            with torch.inference_mode():return net(torch.tensor(z,dtype=torch.float32)).flatten().numpy()
        return score(b),score(e),lambda z:score(s.transform(z)),dict(type=kind,scale=s,net=net.state_dict())
    net=LogisticRegression(C=.1,max_iter=500,random_state=SEED).fit(a,yy,sample_weight=ww)
    def score(z):
        z=s.transform(z);return net.decision_function(p.transform(z) if p is not None else z)
    return net.decision_function(b),net.decision_function(e),score,dict(type=kind,scale=s,pca=p,net=net)

def fuse(cq,sc,se,tc,te):
    neg=cq.label.ne('drone').to_numpy();out=[]
    for a,b in [(sc,se),(tc,te)]:
        v=a[neg];q1,m,q3=np.quantile(v,[.25,.5,.75]);s=max((q3-q1)/1.349,np.std(v)*.1,1e-8);out.append((np.clip((a-m)/s,-20,20),np.clip((b-m)/s,-20,20)))
    return (out[0][0]+out[1][0])/2,(out[0][1]+out[1][1])/2

def macro(q,s):return c.macro_auc(q,s)

def score_cal(q,s):
    th=c.threshold(q,s);rates=[]
    for dom,z in q.groupby('domain'):
        y=z.label.eq('drone').to_numpy();v=s[q.index.get_indexer(z.index)];
        if y.any() and (~y).any():rates.append(float((v[y]>th).mean()))
    return (min(rates) if rates else 0.,float(macro(q,s)),float(th))

def partitions(q):
    dev=q.domain.ne('External');sub=q[dev].reset_index(drop=True);ix=np.flatnonzero(dev)
    for name,protocol,tr,ca,ev in c.partitions(sub):yield name,protocol,ix[tr],ix[ca],ix[ev]
    if (~dev).any():yield 'external_frozen','external',np.flatnonzero(dev&q.fold.ne(0)),np.flatnonzero(dev&q.fold.eq(0)),np.flatnonzero(~dev)

def add_preds(pred,eq,split,protocol,method,cs,es,cq,frozen=False):
    th=0. if frozen else c.threshold(cq,cs);z=eq[['domain','filename','group_key','label','stratum']].copy();z=z.assign(split=split,protocol=protocol,method=method,score=es,threshold=th,decision=es>th);pred.append(z)

def historical_cnn(out,splits):
    """Import only already recorded summary metrics, after hash and exact split checks."""
    import io
    p=ROOT/'results/domain_invariant_acoustic_features/review_bundle.zip'
    if not p.is_file():return
    with zipfile.ZipFile(p) as z:
        proto=json.loads(z.read('protocol.json'))
        for f in ('seed_summary.csv','splits.json'):
            require(hashlib.sha256(z.read(f)).hexdigest()==proto['outputs'][f],'Historical bundle hash mismatch '+f)
        old=json.loads(z.read('splits.json'));new={r['split']:r for r in splits}
        require(len(old)==8,'Historical split inventory')
        for v in old:
            n=new[v['split']]
            for k,kk in [('train','train'),('calibration','cal'),('evaluation','eval')]:require(set(v[k])==set(n[kk]),'Historical split mismatch '+v['split']+'/'+k)
        q=pd.read_csv(io.BytesIO(z.read('seed_summary.csv')));q=q[q.method.eq('CNN')].copy();q['comparison_note']='Historical two-seed scratch CNN; same recording split, architecture and training budget differ';csv(out/'historical_cnn.csv',q);js(out/'historical_cnn_provenance.json',{'bundle_sha256':sha(p),'splits_match':True,'metrics_sha256':proto['outputs']['seed_summary.csv']})

def analyze(out,bootstrap=250):
    import joblib
    root=out;q,_=inventory(root);data=complete_embeddings(root,q);out=root/'analysis_work';
    if out.exists():shutil.rmtree(out)
    out.mkdir(exist_ok=True);X=q[DSP].to_numpy(float);pred=[];calpred=[];select=[];attrs=[];probes=[];corr=[];splits=[];t0=time.monotonic();modelout=out/'fitted_probes';modelout.mkdir(exist_ok=True)
    for name,proto,tr,ca,ev in partitions(q):
        c.validate_split(q,tr,ca,ev);cq=q.iloc[ca];eq=q.iloc[ev];splits.append(dict(split=name,protocol=proto,train=sorted(set(q.iloc[tr].group_key)),cal=sorted(set(cq.group_key)),eval=sorted(set(eq.group_key))))
        scores={}; fitted={}; sc,se,fn,model=train_probe(X,q,tr,ca,ev);scores['DSP_linear']=(sc,se);fitted['DSP_linear']=model
        _,col,sgn=c.select_dsp(cq,DSP);scores['DSP_single']=(sgn*cq[col].to_numpy(),sgn*eq[col].to_numpy());select.append(dict(split=name,method='DSP_single',feature=col,sign=sgn,cal_AUC=macro(cq,scores['DSP_single'][0])))
        for k in BASE:
            if eq[k].notna().all():scores[k+'_frozen']=(cq[k].to_numpy(),eq[k].to_numpy());scores[k+'_calibrated']=(cq[k].to_numpy(),eq[k].to_numpy())
        neural=[]
        for key,(ids,e) in data.items():
            if not key.endswith(('_raw','_norm')):continue
            for kind in ('linear','pca','adapter'):
                tag=key+'_'+kind;cs,es,predict,model=train_probe(e,q,tr,ca,ev,kind=kind);scores[tag]=(cs,es);fitted[tag]=model;neural.append(tag)
                if kind!='linear':continue
                if key.endswith('_raw'):
                    half=half_groups(q,tr);cs2,es2,_,mm=train_probe(e,q,half,ca,ev);scores[tag+'_half_groups']=(cs2,es2);fitted[tag+'_half_groups']=mm
                    select.append(dict(split=name,method=tag+'_half_groups',feature='half source groups per domain/label',train_groups=q.iloc[half].group_key.nunique(),full_train_groups=q.iloc[tr].group_key.nunique(),cal_AUC=macro(cq,cs2)))
                    for gv in ('rawgain-12','rawgain+12'):
                        kk=key.split('_')[0]+'_'+gv
                        if kk not in data:continue
                        oi,oe=data[kk]
                        for role,ix in [('calibration',np.intersect1d(ca,oi)),('evaluation',np.intersect1d(ev,oi))]:
                            if not len(ix):continue
                            z=q.iloc[ix];before=predict(e[ix]);after=predict(oe[np.searchsorted(oi,ix)]);attrs.append(dict(split=name,model=key,role=role,band=gv,AUC_drop=macro(z,before)-macro(z,after),mean_abs_logit_change=float(np.mean(abs(before-after))),windows=len(ix)))
                if proto=='pooled':probes.extend(dict(split=name,model=key,**r) for r in c.domain_probe(cq,eq,e[ca],e[ev]))
                corrval=c.ranks_corr(cq[DSP].to_numpy(),cs[:,None]).ravel()
                for col,v in zip(DSP,corrval):corr.append(dict(split=name,model=key,feature=col,source_calibration_spearman=float(v)))
                scores[tag+'_DSP_late']=fuse(cq,cs,es,sc,se)
                if eq.Harmonic.notna().all():scores[tag+'_historical_harmonic']=fuse(cq,cs,es,cq.Harmonic.to_numpy(),eq.Harmonic.to_numpy())
                # Early fusion equal block RMS after per-feature train-only scaling.
                searly=standard_fit(e,tr,c.weights(q.iloc[tr]));sdearly=standard_fit(X,tr,c.weights(q.iloc[tr]));a=searly.transform(e)/np.sqrt(e.shape[1]);b=sdearly.transform(X)/np.sqrt(X.shape[1]);
                Z=np.column_stack([a,b]);y=q.label.eq('drone').to_numpy(int);net=LogisticRegression(C=1.,max_iter=500,random_state=SEED).fit(Z[tr],y[tr],sample_weight=c.weights(q.iloc[tr])*len(tr));scores[tag+'_DSP_early']=(net.decision_function(Z[ca]),net.decision_function(Z[ev]));fitted[tag+'_DSP_early']=dict(type='early_fusion',neural_scale=searly,dsp_scale=sdearly,neural_dim=e.shape[1],dsp_dim=X.shape[1],net=net)
                modelname=key.split('_')[0];augkey=modelname+'_aug'
                if key.endswith('_norm') and augkey in data:
                    augdata=data[augkey][1]
                    cs2,es2,afn,mm=train_probe(e,q,tr,ca,ev,aug=augdata)
                    for role,ix in [('calibration',ca),('evaluation',ev)]:
                        z=q.iloc[ix];base=predict(e[ix]);after=predict(augdata[ix]);baseaug=afn(e[ix]);afteraug=afn(augdata[ix]);attrs.append(dict(split=name,model=key,role=role,band='synthetic_channel_noise',AUC_drop=macro(z,base)-macro(z,after),mean_abs_logit_change=float(np.mean(abs(base-after))),windows=len(ix)));attrs.append(dict(split=name,model=key+'_augtrain',role=role,band='synthetic_channel_noise',AUC_drop=macro(z,baseaug)-macro(z,afteraug),mean_abs_logit_change=float(np.mean(abs(baseaug-afteraug))),windows=len(ix)))
                    scores[tag+'_augtrain']=(cs2,es2);scores[tag+'_augtrain_DSP']=fuse(cq,cs2,es2,sc,se);fitted[tag+'_augtrain']=mm
                if key.endswith('_norm'):
                    impact=[]
                    for bi,(lo,hi) in enumerate(BANDS):
                        k=f'{modelname}_occ{bi}'
                        if k not in data:continue
                        oi,oe=data[k];ci=np.intersect1d(ca,oi);ei=np.intersect1d(ev,oi)
                        for role,ix in [('calibration',ci),('evaluation',ei)]:
                            if not len(ix):continue
                            z=q.iloc[ix];before=predict(e[ix]);after=predict(oe[np.searchsorted(oi,ix)]);delta=macro(z,before)-macro(z,after);attrs.append(dict(split=name,model=key,role=role,band=f'{lo}-{hi}',AUC_drop=delta,mean_abs_logit_change=float(np.mean(abs(before-after))),windows=len(ix)))
                            if role=='calibration' and np.isfinite(delta):impact.append((delta,lo,hi))
                    if len(impact)==len(BANDS):
                        top=sorted(impact,reverse=True)[:2];allowed=[]
                        for _,lo,hi in top:
                            for f in d.CAND:
                                l,h=map(int,f.split('Hz:')[0].split('-'))
                                if l>=lo and h<=hi:allowed.append(f)
                        if allowed:
                            _,cl,sign=c.select_dsp(cq,allowed);a=sign*cq[cl].to_numpy();b=sign*eq[cl].to_numpy();scores[tag+'_guided_DSP']=(a,b);scores[tag+'_guided_DSP_fusion']=fuse(cq,a,b,cq.local_score.to_numpy(),eq.local_score.to_numpy());select.append(dict(split=name,method=tag+'_guided_DSP',feature=cl,sign=sign,cal_AUC=macro(cq,a),bands=str(top)))
        # Matched DSP control, same original feature family, same source calibration.
        _,cl,sign=c.select_dsp(cq,d.CAND);a=sign*cq[cl].to_numpy();b=sign*eq[cl].to_numpy();scores['DSP_band_control']=(a,b);scores['DSP_band_control_fusion']=fuse(cq,a,b,cq.local_score.to_numpy(),eq.local_score.to_numpy())
        # Automatic follow-up: source-calibrated top-two ensemble; never select using held data.
        if len(neural)>1:
            ns=sorted(neural,key=lambda k:score_cal(cq,scores[k][0])[:2],reverse=True)[:2];scores['neural_ensemble']=fuse(cq,*scores[ns[0]],*scores[ns[1]]);scores['neural_ensemble_DSP']=fuse(cq,*scores['neural_ensemble'],sc,se);select.append(dict(split=name,method='neural_ensemble',feature=';'.join(ns)))
        eligible={k:v for k,v in scores.items() if not k.endswith('_frozen') and 'historical' not in k and not k.endswith('_calibrated') and not k.endswith('_half_groups')}
        ranked=sorted([(score_cal(cq,v[0])[:2],k) for k,v in eligible.items()],reverse=True)
        for (minpd,auc),k in ranked:select.append(dict(split=name,method=k,cal_min_PD=minpd,cal_AUC=auc,selected=k==ranked[0][1]))
        choice=ranked[0][1];scores['SOURCE_SELECTED']=scores[choice];select.append(dict(split=name,method='SOURCE_SELECTED',feature=choice,cal_AUC=macro(cq,scores[choice][0]),cal_min_PD=ranked[0][0][0],source_operating_target_met=ranked[0][0][0]>=.8))
        best_auc=max(eligible,key=lambda k:macro(cq,scores[k][0]));scores['SOURCE_SELECTED_AUC']=scores[best_auc];select.append(dict(split=name,method='SOURCE_SELECTED_AUC',feature=best_auc,cal_AUC=macro(cq,scores[best_auc][0])))
        for k,(a,b) in scores.items():
            add_preds(pred,eq,name,proto,k,a,b,cq,k.endswith('_frozen'));add_preds(calpred,cq,name,proto,k,a,a,cq,k.endswith('_frozen'))
        for k,m in fitted.items():joblib.dump(m,modelout/f'{name}__{k}.joblib',compress=2)
        print(f'{name}: {len(scores)} methods; source choice {choice}',flush=True)
    # Optional actual backbone tune results are generated separately, never used to choose other candidates.
    for fp in sorted(root.glob('tuned_*.csv')):pred.append(pd.read_csv(fp))
    p=pd.concat(pred,ignore_index=True);require(not p.duplicated(['protocol','split','method','domain','filename']).any(),'Duplicate evaluation prediction')
    csv(out/'predictions.csv',p);csv(out/'selection.csv',pd.DataFrame(select));csv(out/'attribution.csv',pd.DataFrame(attrs));csv(out/'domain_probe.csv',pd.DataFrame(probes));csv(out/'concept_correlations.csv',pd.DataFrame(corr));js(out/'splits.json',splits)
    csv(out/'calibration_predictions.csv',pd.concat(calpred,ignore_index=True));summary(p,out,bootstrap)
    try:historical_cnn(out,splits)
    except Exception as e:js(out/'historical_cnn_provenance.json',{'included':False,'reason':str(e)})
    files=[f for f in out.iterdir() if f.is_file()];snap={f.name:sha(f) for f in files}
    for f in files:f.replace(root/f.name)
    # Checkpoints are local artifacts, never loaded from downloaded pickle files.
    dest=root/'fitted_probes';dest.mkdir(exist_ok=True)
    for f in modelout.iterdir():f.replace(dest/f.name)
    js(root/'analysis_complete.json',{'embedding_keys':sorted(data),'tuned_splits':[f.name for f in sorted(root.glob('tuned_*.csv'))],'files':snap})
    print(f'Analysis completed in {time.monotonic()-t0:.1f}s',flush=True)

def tune(out,device,batch,which):
    """Actual AST last encoder block + layer norm + linear head, source-only.
    Fixed small training budget; not a full-network fine tune. Optional stage."""
    q,x=inventory(out);sel=[v for v in partitions(q) if v[0]==which];require(len(sel)==1,'Unknown tuning split');name,proto,tr,ca,ev=sel[0];c.validate_split(q,tr,ca,ev)
    fp=out/f'tuned_{name}.csv'
    if fp.exists():print('Tuned split already completed',name);return
    net,proc,sr=get_model(out,'ast',device);net.requires_grad_(False)
    layers=None
    for path in ('encoder.layer','encoder.layers','layers'):
        obj=net
        try:
            for k in path.split('.'):obj=getattr(obj,k)
            if isinstance(obj,(nn.ModuleList,nn.Sequential,list,tuple)) and len(obj):layers=obj;break
        except AttributeError:pass
    require(layers is not None,'Unsupported AST encoder layout; frozen campaign remains valid')
    last=layers[-1];last.requires_grad_(True);ln=getattr(net,'layernorm',None)
    if ln is not None:ln.requires_grad_(True)
    torch.manual_seed(SEED);head=nn.Linear(net.config.hidden_size,1).to(device);params=[p for p in net.parameters() if p.requires_grad]+list(head.parameters());opt=torch.optim.AdamW(params,lr=2e-5,weight_decay=.01);rng=np.random.default_rng(SEED);w=c.weights(q.iloc[tr]);y=q.label.eq('drone').to_numpy(float);history=[]
    # Real source-background mixing uses only training groups, and only explicit ordinary background.
    neg=tr[q.iloc[tr].label.ne('drone').to_numpy() & q.iloc[tr].stratum.astype(str).str.lower().str.contains('background').to_numpy() & ~q.iloc[tr].stratum.astype(str).str.lower().str.contains('replay|heli').to_numpy()]
    def train_audio(i,augment):
        a=transform(x[i],'norm',int(i))
        if augment:
            a=transform(x[i],'aug',int(i))
            if len(neg) and y[i]==1:
                z=transform(x[int(rng.choice(neg))],'norm');a=a+z*np.sqrt(np.mean(a*a))/max(np.sqrt(np.mean(z*z)),1e-8)*10**(-rng.uniform(10,25)/20)
        return a
    bs=max(1,min(batch,4));net.eval();last.train();head.train()
    for ep in range(2):
        ids=rng.choice(tr,min(160,len(tr)),replace=True,p=w);losses=[]
        for k in range(0,len(ids),bs):
            ix=ids[k:k+bs];inputs=batch_inputs(proc,sr,[train_audio(int(i),ep==1) for i in ix],device,'ast');opt.zero_grad(set_to_none=True);s=head(net(**inputs).pooler_output).flatten();loss=nn.functional.binary_cross_entropy_with_logits(s,torch.tensor(y[ix],dtype=torch.float32,device=device));loss.backward();opt.step();losses.append(float(loss.item()))
        history.append(float(np.mean(losses)));print(f'AST tune {name} epoch {ep+1}: {history[-1]:.4f}',flush=True)
    net.eval();head.eval()
    def infer(ids):
        vals=[]
        with torch.inference_mode():
            for k in range(0,len(ids),max(1,batch)):
                ix=ids[k:k+batch];inputs=batch_inputs(proc,sr,[transform(x[i],'norm') for i in ix],device,'ast');vals.append(head(net(**inputs).pooler_output).flatten().cpu().numpy())
        return np.concatenate(vals)
    cs,es=infer(ca),infer(ev);cq=q.iloc[ca];eq=q.iloc[ev];pred=[];add_preds(pred,eq,name,proto,'AST_last_block_tuned',cs,es,cq)
    ds, de,_,_=train_probe(q[DSP].to_numpy(float),q,tr,ca,ev);a,b=fuse(cq,cs,es,ds,de);add_preds(pred,eq,name,proto,'AST_last_block_tuned_DSP',a,b,cq)
    # Save only changed weights; original backbone pinned by the model revision metadata.
    from safetensors.torch import save_file
    save_file({**{'backbone.'+k:v.detach().cpu().contiguous() for k,v in net.named_parameters() if v.requires_grad},**{'head.'+k:v.detach().cpu().contiguous() for k,v in head.state_dict().items()}},str(out/f'tuned_{name}.safetensors'))
    js(out/f'tuned_{name}_history.json',{'loss':history,'training_examples_per_epoch':min(160,len(tr)),'epochs':2,'training_background_pool':len(neg),'trainable_parameters':sum(v.numel() for v in params),'train_groups':sorted(set(q.iloc[tr].group_key)),'cal_groups':sorted(set(cq.group_key))})
    csv(fp,pd.concat(pred,ignore_index=True))

def metric(z):
    y=z.label.eq('drone').to_numpy();b=z.decision.astype(bool).to_numpy();pd_=b[y].mean() if y.any() else np.nan;pf=b[~y].mean() if (~y).any() else np.nan;aa=[];ww=[]
    for _,g in z.groupby('split'):
        yy=g.label.eq('drone').to_numpy();w=int(yy.sum()*(~yy).sum())
        if w:aa.append(c.auc(yy,g.score));ww.append(w)
    pd_g=[float(g.decision.mean()) for _,g in z[z.label.eq('drone')].groupby('group_key')];pf_g=[float(g.decision.mean()) for _,g in z[z.label.ne('drone')].groupby('group_key')]
    oracle=[];pw=[]
    for _,g in z.groupby('split'):
        yy=g.label.eq('drone').to_numpy();ss=g.score.to_numpy(float);n=int((~yy).sum())
        if n and yy.any():
            v=np.sort(ss[~yy]);th=v[n-int(np.floor(.05*n))-1];oracle.append(float((ss[yy]>th).mean()));pw.append(int(yy.sum()))
    return dict(PD=pd_,PFA=pf,group_macro_PD=float(np.mean(pd_g)) if pd_g else np.nan,group_macro_PFA=float(np.mean(pf_g)) if pf_g else np.nan,retrospective_PD_at_5pct_PFA=float(np.average(oracle,weights=pw)) if pw else np.nan,BA=(pd_+1-pf)/2,AUC=float(np.average(aa,weights=ww)) if ww else np.nan,TP=int(b[y].sum()),FP=int(b[~y].sum()),positives=int(y.sum()),negatives=int((~y).sum()),groups=z.group_key.nunique(),windows=len(z))

def bootstrap_delta(z,a,b,reps,rng):
    w=z[z.method.isin([a,b])].pivot(index=['filename','group_key','label'],columns='method',values='score').dropna().reset_index()
    if not {a,b}<=set(w):return None
    y=w.label.eq('drone').to_numpy();sa=w[a].to_numpy();sb=w[b].to_numpy();g=[v.index.to_numpy() for _,v in w.groupby('group_key')]
    if not y.any() or y.all():return None
    delta=c.auc(y,sa)-c.auc(y,sb);ds=[]
    for _ in range(reps):
        ix=np.concatenate([g[i] for i in rng.integers(len(g),size=len(g))]);yy=y[ix]
        if yy.any() and (~yy).any():ds.append(c.auc(yy,sa[ix])-c.auc(yy,sb[ix]))
    if not ds:return None
    lo,hi=np.quantile(ds,[.025,.975]);return dict(candidate=a,reference=b,delta_AUC=delta,CI_low=lo,CI_high=hi,valid_replicates=len(ds),groups=len(g))

def summary(p,out,reps):
    rows=[];conditions=[];boot=[];rng=np.random.default_rng(SEED)
    for (proto,dom,method),z in p.groupby(['protocol','domain','method']):
        rows.append(dict(protocol=proto,domain=dom,method=method,**metric(z)))
        for st,g in z.groupby('stratum'):
            conditions.append(dict(protocol=proto,domain=dom,method=method,stratum=st,positive_rate=float(g.decision.mean()),windows=len(g),groups=g.group_key.nunique(),label=';'.join(sorted(g.label.unique()))))
    m=pd.DataFrame(rows);csv(out/'metrics.csv',m);csv(out/'conditions.csv',pd.DataFrame(conditions))
    for (proto,dom),z in p[p.protocol.isin(['leave_domain_out','external'])].groupby(['protocol','domain']):
        methods=set(z.method);pairs=[('SOURCE_SELECTED','DSP_linear'),('SOURCE_SELECTED','Harmonic_frozen'),('SOURCE_SELECTED','V1_frozen')]
        for model in MODELS:
            a=model+'_raw_linear';b=model+'_norm_linear';pairs +=[(a,a+'_half_groups'),(b,a),(b+'_augtrain',b),(b+'_DSP_late',b),(b+'_guided_DSP','DSP_band_control'),(b+'_guided_DSP_fusion','DSP_band_control_fusion'),(b+'_adapter',b)] # adapter actual name is model_norm_adapter; corrected below
            pairs[-1]=(model+'_norm_adapter',b)
        pairs += [('neural_ensemble_DSP','neural_ensemble'),('AST_last_block_tuned','ast_norm_linear'),('AST_last_block_tuned_DSP','AST_last_block_tuned')]
        for a,b in pairs:
            if a in methods and b in methods:
                r=bootstrap_delta(z,a,b,reps,rng)
                if r:boot.append(dict(protocol=proto,domain=dom,**r))
    csv(out/'bootstrap.csv',pd.DataFrame(boot))
    l=m[m.protocol.eq('leave_domain_out')&m.domain.ne('DDL')];stats=l.groupby('method').agg(domains=('domain','nunique'),mean_AUC=('AUC','mean'),worst_AUC=('AUC','min'),mean_PD=('PD','mean'),worst_PD=('PD','min'),max_PFA=('PFA','max')).reset_index();stats['joint_target_pass']=(stats.domains==4)&(stats.worst_PD>=.8)&(stats.max_PFA<=.05)&(stats.mean_AUC>=.85)&(stats.worst_AUC>=.75);csv(out/'macro_transfer.csv',stats)
    # Source-selected target outcomes are descriptive, never used to re-select a candidate.
    hypotheses=[]
    for name in MODELS:
        raw=name+'_raw_linear';norm=name+'_norm_linear';aug=norm+'_augtrain'
        for hypothesis,a,b in [('more source recording groups improve transfer',raw,raw+'_half_groups'),('gain normalization improves transfer',norm,raw),('augmentation improves transfer',aug,norm),('late DSP fusion adds complementary evidence',norm+'_DSP_late',norm),('pretrained guidance beats conventional DSP selection',norm+'_guided_DSP','DSP_band_control')]:
            A=l[l.method.eq(a)].set_index('domain');B=l[l.method.eq(b)].set_index('domain');ix=A.index.intersection(B.index)
            if len(ix):
                delta=A.loc[ix,'AUC']-B.loc[ix,'AUC'];hypotheses.append(dict(model=name,hypothesis=hypothesis,comparison=a+' vs '+b,domains=len(ix),mean_delta_AUC=float(delta.mean()),domains_improved=int((delta>0).sum()),interpretation='descriptive support' if (delta>0).sum()>=3 and delta.mean()>0 else 'mixed or unsupported'))
            else:hypotheses.append(dict(model=name,hypothesis=hypothesis,comparison=a+' vs '+b,domains=0,interpretation='not completed'))
    csv(out/'hypotheses.csv',pd.DataFrame(hypotheses));figures(m,stats,out)

def figures(m,stats,out):
    methods=['V1_frozen','Harmonic_frozen','DSP_linear','ast_raw_linear','ast_norm_linear','ast_norm_linear_augtrain','clap_raw_linear','clap_norm_linear','ast_norm_linear_DSP_late','clap_norm_linear_DSP_late','neural_ensemble_DSP','AST_last_block_tuned','SOURCE_SELECTED','SOURCE_SELECTED_AUC'];l=m[m.protocol.eq('leave_domain_out')];doms=c.DOMAINS
    def bars(col,name):
        fig,ax=plt.subplots(figsize=(13,5));used=[k for k in methods if k in set(l.method)];x=np.arange(len(doms));w=.8/max(1,len(used))
        for i,k in enumerate(used):
            z=l[l.method.eq(k)].set_index('domain')[col].reindex(doms);ax.bar(x+(i-(len(used)-1)/2)*w,z,width=w,label=k)
        ax.set_xticks(x,doms);ax.set_ylim(0,1.04);ax.set_ylabel(col);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.10));
        if col=='PFA':ax.axhline(.05,linestyle=':',color='black')
        fig.savefig(out/name,dpi=130,bbox_inches='tight');plt.close(fig)
    for col,name in [('AUC','01_transfer_auc.png'),('PD','02_transfer_pd.png'),('PFA','03_transfer_pfa.png')]:bars(col,name)
    s=stats[stats.domains.eq(4)].sort_values('mean_AUC').tail(20);fig,ax=plt.subplots(figsize=(10,7));ax.barh(s.method,s.mean_AUC,label='Mean AUC');ax.scatter(s.worst_AUC,np.arange(len(s)),marker='|',s=90,color='black',label='Worst-domain AUC');ax.set_xlim(0,1);ax.legend();ax.grid(axis='x',alpha=.2);fig.savefig(out/'04_macro_comparison.png',dpi=130,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6));z=l[l.method.isin(methods)&l.PFA.notna()];
    for k,g in z.groupby('method'):ax.scatter(g.PFA,g.PD,label=k,s=26)
    ax.axvline(.05,ls=':',color='black');ax.axhline(.8,ls=':',color='black');ax.set(xlabel='PFA',ylabel='PD',xlim=(-.02,1.02),ylim=(-.02,1.02));ax.legend(fontsize=6,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2);fig.savefig(out/'05_operating_points.png',dpi=130,bbox_inches='tight');plt.close(fig)
    def optional_csv(name):
        try:return pd.read_csv(out/name)
        except (FileNotFoundError,pd.errors.EmptyDataError):return pd.DataFrame()
    a=optional_csv('attribution.csv')
    if len(a):
        g=a.groupby(['model','role','band']).AUC_drop.mean().unstack('band');fig,ax=plt.subplots(figsize=(10,4));g.plot.bar(ax=ax);ax.set_ylabel('Mean AUC drop (matched group representatives)');ax.axhline(0,color='black',lw=.8);fig.savefig(out/'06_attribution.png',dpi=130,bbox_inches='tight');plt.close(fig)
    b=optional_csv('domain_probe.csv')
    if len(b):
        g=b.groupby(['model','label']).balanced_accuracy.mean().unstack();fig,ax=plt.subplots(figsize=(9,4));g.plot.bar(ax=ax);ax.set_ylim(0,1);ax.set_ylabel('Within-class dataset balanced accuracy');fig.savefig(out/'07_domain_probe.png',dpi=130,bbox_inches='tight');plt.close(fig)
    b=optional_csv('bootstrap.csv')
    if len(b):
        g=b[b.candidate.eq('SOURCE_SELECTED')].copy();
        if len(g):
            fig,ax=plt.subplots(figsize=(9,5));y=np.arange(len(g));ax.hlines(y,g.CI_low,g.CI_high);ax.scatter(g.delta_AUC,y);ax.set_yticks(y,g.domain+' vs '+g.reference);ax.axvline(0,ls=':',color='black');ax.set_xlabel('Paired group-bootstrap delta AUC');fig.savefig(out/'08_selected_uncertainty.png',dpi=130,bbox_inches='tight');plt.close(fig)

def make_bundle(out):
    out.mkdir(parents=True,exist_ok=True);status=read(out/'stage_status.json') if (out/'stage_status.json').exists() else []
    meta={'experiment':'bounded final transfer-learning study','models':MODELS,'seed':SEED,'budget_note':'Optional stages can be skipped or timed out; inspect status.','limitations':['All five historical domains influenced development.','No claim that general audio pretraining excludes all matching recordings.','External evaluation requires a user-provided verified manifest; exact PCM hashes do not exclude near-duplicates or common recording sessions.','Frozen historical baselines are not symmetric held-domain training controls.','One primary training seed; bootstrap conditional on fitted models.','Calibration empirical 5% PFA target is not a guarantee.','One-second audio is shorter than typical AST/CLAP pretraining context; resampling cannot recover missing bandwidth.','DSP residual is unexplained power, not verified background.','CPU timings are not embedded latency.'],'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'script_sha256':sha(__file__),'statuses':status}
    try:
        import importlib.metadata as im
        meta['packages']={p:im.version(p) for p in ['numpy','scipy','pandas','scikit-learn','torch','transformers','huggingface_hub','safetensors'] if any(v.metadata['Name'].lower().replace('_','-')==p.replace('_','-') for v in im.distributions())}
    except Exception:pass
    meta['analysis_snapshot']=read(out/'analysis_complete.json') if (out/'analysis_complete.json').exists() else None;meta['analysis_snapshot_verified']=bool(meta['analysis_snapshot'] and all((out/k).is_file() and sha(out/k)==v for k,v in meta['analysis_snapshot']['files'].items()));meta['completed_embeddings']=[p.name for p in out.glob('*.npz') if p.stem.split('_')[0] in MODELS];meta['completed_tuning']=[p.name for p in out.glob('tuned_*.csv')];js(out/'campaign_protocol.json',meta)
    lines=['# Final acoustic transfer-learning campaign','','## Scope','Frozen general-purpose audio embeddings, source-only probes, DSP fusion, feature discovery and optional actual AST last-block tuning. All historical domains are development-exposed.','', '## Stages']
    for r in status:lines.append(f"- {r['stage']}: {r['status']} ({r.get('seconds',0):.1f} s) {r.get('detail','')}")
    if not meta['analysis_snapshot_verified']:lines+=['','WARNING: No fully verified completed analysis snapshot; inspect logs and stage status before interpreting results.']
    if meta['analysis_snapshot_verified'] and (out/'macro_transfer.csv').exists():
        m=pd.read_csv(out/'macro_transfer.csv');m=m[m.domains.eq(4)].sort_values('mean_AUC',ascending=False);lines+=['','## Descriptive four-domain results (not a target-driven selection)','', '| Method | Mean AUC | Worst AUC | Worst PD | Max PFA | All targets met |','|---|---:|---:|---:|---:|---|']
        for r in m.itertuples():lines.append(f'| {r.method} | {r.mean_AUC:.4f} | {r.worst_AUC:.4f} | {r.worst_PD:.4f} | {r.max_PFA:.4f} | {r.joint_target_pass} |')
        lines+=['','SOURCE_SELECTED is the model chosen separately for each split from source calibration only. The table ranking is retrospective and must not be used to claim blind model selection.']
    if meta['analysis_snapshot_verified'] and (out/'historical_cnn.csv').exists():
        q=pd.read_csv(out/'historical_cnn.csv');q=q[q.protocol.eq('leave_domain_out')&q.domain.ne('DDL')];g=q.groupby('arm').AUC_mean.mean();lines+=['','## Historical scratch CNN references (two-seed means; same verified partitions)']+[f'- {k}: {v:.4f} mean AUC' for k,v in g.items()];lines+=['Not a controlled pretraining ablation: architectures and budgets differ.']
    if meta['analysis_snapshot_verified'] and (out/'hypotheses.csv').exists():
        lines+=['','## Hypotheses (exploratory)']
        for r in pd.read_csv(out/'hypotheses.csv').itertuples():lines.append(f'- {r.model}: {r.hypothesis} — {r.interpretation}; matched domains {r.domains}.')
    lines+=['','## Remaining limitations']+['- '+v for v in meta['limitations']]+['','## External data candidates (not automatically downloaded or declared independent)','- https://zenodo.org/records/23613504 — 16-channel recordings, 20.4 GB archive; requires recording-level provenance audit.','- https://research-data.westernsydney.edu.au/published/1f8cceb0801b11f189a547c836cf5bee/ — contains ambient recordings; verify session labels and overlap before use.','','## Method references','- https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593','- https://huggingface.co/laion/clap-htsat-unfused','- https://arxiv.org/abs/2605.31329','', 'All detailed CSVs, figures, split definitions and checkpoint metadata are retained locally. Fitted probe checkpoints and waveform/embedding caches are not included in the review ZIP.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');
    names=['metrics.csv','conditions.csv','macro_transfer.csv','selection.csv','bootstrap.csv','hypotheses.csv','attribution.csv','domain_probe.csv','concept_correlations.csv','splits.json','stage_status.json','campaign_protocol.json','REPORT.md','analysis_complete.json','historical_cnn.csv','historical_cnn_provenance.json']
    files=[out/n for n in names if (out/n).is_file()]+sorted(out.glob('*.png'))+sorted(out.glob('*_revision.json'))+sorted(out.glob('*_timing.json'))+sorted(out.glob('*_sha256.json'))+sorted(out.glob('tuned_*_history.json'))
    # Keep failure log tails rather than huge progress logs in review bundle.
    tails={}
    for r in status:
        if r['status'] in ('failed','timeout'):
            name=r.get('detail','').split(';')[-1].strip()
            if not name.endswith('.log'):name=r.get('detail','').split(';')[0].strip()
            f=out/'logs'/name
            if name.endswith('.log') and f.is_file():
                with f.open('rb') as h:h.seek(max(0,f.stat().st_size-12000));tails[r['stage']]=h.read().decode('utf-8',errors='replace')
    js(out/'failure_log_tails.json',tails);files.append(out/'failure_log_tails.json')
    # Compact input provenance (full per-file input hashes stay local in inventory.json).
    if (out/'inventory.json').exists():
        p=read(out/'inventory.json');js(out/'inventory_summary.json',{'cache_hashes':p['cache_hashes'],'input_files_verified':len(p['input_hashes']),'external_manifest':p['external_manifest'],'script_sha256':p['script_sha256']});files.append(out/'inventory_summary.json')
    js(out/'bundle_hashes.json',{p.name:sha(p) for p in files});files.append(out/'bundle_hashes.json')
    tmp=out/'review_bundle.tmp';
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.name)
    tmp.replace(out/'review_bundle.zip');print('Review bundle:',out/'review_bundle.zip',flush=True)

def synthetic_test():
    import tempfile
    rng=np.random.default_rng(SEED);rows=[];waves=[]
    t=np.arange(c.FS)/c.FS
    for dom in c.DOMAINS:
        for f in range(3):
            for label in (['drone'] if dom=='DDL' else ['drone','background']):
                for g in range(2):
                    for i in range(2):
                        x=.02*rng.normal(size=len(t));
                        if label=='drone':x+=.02*np.sin(2*np.pi*(170+g*20)*t)+.01*np.sin(2*np.pi*340*t)
                        _,v=concepts(x);base={k:float(v['local_score']+rng.normal()) for k in BASE};group=f'{f}_{label}_{g}';rows.append(dict(domain=dom,filename=f'{group}_{i}.wav',group=group,group_key=dom+'|'+group,label=label,stratum=label,fold=f,**base,**v));waves.append(x.astype(np.float32))
    q=pd.DataFrame(rows);x=np.stack(waves);a=transform(x[0],'norm');b=transform(x[0]*2,'norm');require(np.allclose(a,b,atol=1e-6),'Gain centering');require(np.isfinite(transform(np.zeros(c.FS),'aug')).all(),'Silence augmentation');require(np.array_equal(transform(x[0],'aug',7),transform(x[0],'aug',7)),'Aug repeat');
    for _,_,tr,ca,ev in partitions(q):c.validate_split(q,tr,ca,ev)
    with tempfile.TemporaryDirectory() as td:
        o=Path(td);csv(o/'inventory.csv',q);npy(o/'pcm.npy',x);js(o/'inventory.json',{'script_sha256':sha(__file__),'cache_hashes':{},'input_hashes':{},'external_manifest':None})
        y=q.label.eq('drone').to_numpy(float);z=rng.normal(size=(len(q),12)).astype(np.float32);z[:,0]+=2*y
        ids=np.arange(len(q));oi=occlusion_indices(q)
        for name in ['ast','clap']:
            for view in ['raw','norm','aug']:npz(o/f'{name}_{view}.npz',ids=ids,emb=z+rng.normal(0,.1,z.shape).astype(np.float32))
            for bi in range(len(BANDS)):npz(o/f'{name}_occ{bi}.npz',ids=oi,emb=z[oi]+rng.normal(0,.5,(len(oi),z.shape[1])).astype(np.float32))
            for gv in ('rawgain-12','rawgain+12'):npz(o/f'{name}_{gv}.npz',ids=oi,emb=z[oi]+rng.normal(0,.5,(len(oi),z.shape[1])).astype(np.float32))
        analyze(o,bootstrap=8);m=pd.read_csv(o/'metrics.csv');require(m[m.domain.eq('DDL')].PFA.isna().all(),'Positive-only PFA');require(set(m.protocol)=={'pooled','leave_domain_out'},'Protocol inventory');require('SOURCE_SELECTED' in set(m.method),'Selection missing');make_bundle(o);require(zipfile.is_zipfile(o/'review_bundle.zip'),'Bundle');
        with zipfile.ZipFile(o/'review_bundle.zip') as f:
            hashes=json.loads(f.read('bundle_hashes.json'));require(all(hashlib.sha256(f.read(k)).hexdigest()==v for k,v in hashes.items()),'Bundle hash mismatch')
    print('Synthetic integration PASS: actual DSP features, mock pretrained embeddings, source-only splits, probes, fusion, occlusion, bootstrap, figures and ZIP. No downloaded pretrained inference tested.',flush=True)

def worker(args):
    torch.set_num_threads(args.threads);np.random.seed(SEED);torch.manual_seed(SEED)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    dev=args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    if args.worker=='prepare':prepare(out,args.external_manifest)
    elif args.worker=='embed':embeddings(out,args.model,args.view,dev,args.batch)
    elif args.worker=='analyze':analyze(out,args.bootstrap)
    elif args.worker=='tune':tune(out,dev,args.batch,args.split)
    elif args.worker=='selftest':synthetic_test()
    else:raise ValueError(args.worker)

def supervise(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic();deadline=start+args.hours*3600;reserve=min(1200,max(90,args.hours*3600*.08));history=read(out/'stage_status.json') if (out/'stage_status.json').exists() else [];logs=out/'logs';logs.mkdir(exist_ok=True)
    common=[sys.executable,str(Path(__file__).resolve()),'--out',str(out),'--threads',str(args.threads),'--batch',str(args.batch),'--device',args.device,'--bootstrap',str(args.bootstrap)]
    if args.external_manifest:common+=['--external-manifest',str(Path(args.external_manifest).resolve())]
    def record(stage,status,seconds=0,detail=''):
        history.append(dict(stage=stage,status=status,seconds=seconds,detail=detail));js(out/'stage_status.json',history);print(f'[{stage}] {status}: {detail}',flush=True)
    def call(stage,cmd,maxmin,final=False):
        left=deadline-time.monotonic()-(0 if final else reserve);limit=min(maxmin*60,left-30)
        if limit<10:record(stage,'skipped',detail='Wall-clock budget');return False
        t=time.monotonic();log=logs/f'{len(history):03d}_{stage}.log';print(f'[{stage}] starting (cap {limit/60:.1f} min); log {log}',flush=True)
        try:
            with log.open('w',encoding='utf-8') as f:
                r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=limit,env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':str(args.threads),'OPENBLAS_NUM_THREADS':str(args.threads),'MKL_NUM_THREADS':str(args.threads),'NUMEXPR_NUM_THREADS':str(args.threads),'HF_HUB_DOWNLOAD_TIMEOUT':'60','HF_HUB_ETAG_TIMEOUT':'20'})
            ok=r.returncode==0;record(stage,'complete' if ok else 'failed',time.monotonic()-t,f'return {r.returncode}; {log.name}');return ok
        except subprocess.TimeoutExpired:record(stage,'timeout',time.monotonic()-t,f'{log.name}; completed cache chunks retained');return False
        except Exception as e:record(stage,'failed',time.monotonic()-t,str(e));return False
    try:
        # Preparation and DSP-only result are available even if model download fails.
        if not call('prepare',common+['--worker','prepare'],20):return
        call('DSP_initial',common+['--worker','analyze'],12)
        imp=[sys.executable,'-c','import transformers, safetensors']
        ok=call('dependency_check',imp,2)
        if not ok and args.install_deps:
            call('install_dependencies',[sys.executable,'-m','pip','install','transformers','safetensors'],15);ok=call('dependency_recheck',imp,2)
        if not ok:record('pretrained','skipped',detail='Transformers dependencies unavailable; DSP results retained');return
        stages=[('ast','raw',75),('ast','norm',65),('clap','raw',60),('ast','aug',45),('clap','norm',40),('clap','aug',35)]
        def emb(name,view,cap):
            if view!='raw' and not (out/f'{name}_raw.npz').exists():record(name+'_'+view,'skipped',detail='Raw reference incomplete');return False
            return call(name+'_'+view,common+['--worker','embed','--model',name,'--view',view],cap)
        for name,view,cap in stages:emb(name,view,cap)
        call('frozen_comparison',common+['--worker','analyze'],18)
        for name in MODELS:
            if not (out/f'{name}_norm.npz').exists():record(name+'_occlusion','skipped',detail='Normalized reference incomplete');continue
            for bi in range(len(BANDS)):emb(name,f'occ{bi}',10)
            for gv in ('rawgain-12','rawgain+12'):emb(name,gv,8)
        # Attempt actual held-domain fine tuning after attribution if time permits.
        if (out/'ast_norm.npz').exists() and not args.no_tune:
            for split in ['held_SEU','held_Svanstrom','held_ITU','held_UaVirBASE','held_DDL']:
                if deadline-time.monotonic()-reserve<600:record('tune_'+split,'skipped',detail='Less than 10 min remaining');continue
                call('tune_'+split,common+['--worker','tune','--split',split],25)
        else:record('partial_finetune','skipped',detail='Disabled or normalized AST reference incomplete')
        call('final_analysis',common+['--worker','analyze'],19,final=True)
    finally:
        if not args.external_manifest:record('sixth_dataset','not_run',detail='No verified independent local manifest supplied')
        else:record('sixth_dataset','conditional',detail='See external metrics; provenance and pretraining overlap remain unverified')
        make_bundle(out)
        print(f'Elapsed {(time.monotonic()-start)/60:.1f} min; prior experiment folders unchanged.',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default=str(OUT));p.add_argument('--hours',type=float,default=6.);p.add_argument('--threads',type=int,default=min(6,os.cpu_count() or 2));p.add_argument('--batch',type=int,default=4);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--bootstrap',type=int,default=250);p.add_argument('--install-deps',action='store_true');p.add_argument('--external-manifest');p.add_argument('--no-tune',action='store_true');p.add_argument('--selftest',action='store_true');p.add_argument('--worker',choices=['prepare','embed','analyze','tune','selftest']);p.add_argument('--model',choices=list(MODELS));p.add_argument('--view');p.add_argument('--split');args=p.parse_args();require(args.hours>0 and args.batch>0 and args.threads>0 and args.bootstrap>0,'Invalid arguments')
    if args.selftest:args.worker='selftest'
    if args.worker:worker(args)
    else:supervise(args)
if __name__=='__main__':main()
