"""SEU v1.1.0 bounded binary zero-shot benchmark. Run from repository root.
Requires the completed audit_external_seu.py and existing frozen inference scripts.
No model training, calibration, or score-based audio selection.
"""
import argparse, collections, hashlib, io, json, time, zipfile
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.stats import rankdata
import audit_external_seu as audit
from evaluate_external_ddl import req, sha, digest, read, write

ROOT=Path(__file__).resolve().parent
AUD=ROOT/'data/external/seu/audit_v1'
DATA=ROOT/'data/external/seu/prepared_binary_v1'
OUT=ROOT/'results/external_seu_binary_zero_shot'
TARGET={'quiet_outdoor':28,'urban_outdoor':28,'real_background':28,'controlled_replay':28}
EXPECTED={'real_uav':200,'real_background':28,'replayed_non_uav':45}
CHANNEL=0
FS=48000
FOCUS=['V1','Recovery4','Harmonic','ACF','Temporal','Original6','Multiband4','linear_6','rbf_pool4','RF_fit_robust','GB_final_pool','Depth4_cal2','ITU_argmax','ITU_cal4','Hybrid_cal2','Hybrid_cal4']

def read_index(meta, name, folder):
    m=[r for r in meta['copied_metadata'] if r['member']=='dataset/metadata/'+name]
    req(len(m)==1,'Missing/ambiguous audited index '+name)
    p=folder/'metadata'/m[0]['local']; req(sha(p)==m[0]['sha256'],'Metadata hash mismatch '+name)
    return pd.read_csv(p,dtype=str,keep_default_na=False),p

def rr_order(rows, keys):
    # Deterministic metadata-only round robin across nested strata.
    if not keys:return sorted(rows,key=lambda r: digest(('seu-v1|'+r['recording_id']).encode()))
    by=collections.defaultdict(list)
    for r in rows:by[r[keys[0]]].append(r)
    qs=[collections.deque(rr_order(by[k],keys[1:])) for k in sorted(by)]
    out=[]
    while qs:
        for q in qs:out.append(q.popleft())
        qs=[q for q in qs if q]
    return out

def select(rows):
    out=[]
    for cl,n in TARGET.items():
        candidates=[r for r in rows if r['stratum']==cl]
        keys=['horizontal_distance_m','acquisition_batch_id','height_m','azimuth_deg'] if cl in ('quiet_outdoor','urban_outdoor') else ['scene_type','split_group_id']
        ordered=rr_order(candidates,keys)
        req(len(ordered)>=n,'Insufficient recordings in '+cl)
        out.extend(ordered[:n])
    req(len(out)==112 and len({r['recording_id'] for r in out})==112,'Selection count mismatch')
    return out

def plan(folder):
    meta=read(folder/'audit.json');req(meta['source_url']==audit.URL and meta['expected_sha256']==audit.SHA256 and meta['dataset_wav']==meta['all_wav']==4368 and meta['wav_parent_folders']==273,'Unexpected SEU audit')
    tables={};paths=[]
    for n in ('recordings.csv','files.csv','legacy_id_mapping.csv','experimental_design.csv','recommended_splits.csv','sessions.csv'):
        tables[n],p=read_index(meta,n,folder);paths.append(p)
    rec=tables['recordings.csv'];f=tables['files.csv'];legacy=tables['legacy_id_mapping.csv'].set_index('recording_id',verify_integrity=True);des=tables['experimental_design.csv'].set_index('recording_id',verify_integrity=True);spl=tables['recommended_splits.csv'].set_index('recording_id',verify_integrity=True)
    req(len(rec)==273 and rec.recording_id.is_unique and len(f)==4368 and not f.duplicated(['recording_id','channel_index']).any() and f.relative_path.is_unique,'Invalid recording or channel inventory')
    ids=set(rec.recording_id);req(ids==set(f.recording_id)==set(legacy.index)==set(des.index)==set(spl.index),'Index join mismatch')
    req(set(rec.session_id)<=set(tables['sessions.csv'].session_id),'Unknown session')
    req(legacy.category.value_counts().to_dict()==EXPECTED,'Unexpected category counts')
    inv=pd.read_csv(folder/'archive_inventory.csv',dtype=str,keep_default_na=False).set_index('member',verify_integrity=True);paths.extend([folder/'audit.json',folder/'archive_inventory.csv'])
    req(len(inv)==meta['archive_members'],'Archive inventory count mismatch')
    by=f.groupby('recording_id');rows=[]
    for r in rec.to_dict('records'):
        rid=r['recording_id'];c=legacy.loc[rid];d=des.loc[rid];sp=spl.loc[rid];cat=c.category;sid=r['session_id'];q=by.get_group(rid)
        req(set(q.channel_index)==set(map(str,range(16))) and len(q)==16,'Channel index mismatch '+rid)
        req(c.session_id==sp.session_id==sid and d.split_group_id==sp.split_group_id,'Group metadata mismatch '+rid)
        req(r['sample_rate_hz']=='48000' and r['bit_depth']=='16' and r['channel_count']=='16' and r['qc_status'] in ('pass','pass_with_warning') and r['is_duplicate_file']==d.is_duplicate_file=='false','Recording format/QC mismatch '+rid)
        positive=cat=='real_uav';replay=cat=='replayed_non_uav'
        req(r['has_uav']==('true' if positive else 'false') and r['data_origin']==('controlled_replay' if replay else 'self_collected'),'Label mismatch '+rid)
        req((not positive) or (r['uav_model']=='Flip' and r['scene_type'] in ('quiet_outdoor','urban_outdoor')),'Drone metadata mismatch '+rid)
        expected_scope={'real_uav':'uav_condition_grid','real_background':'background_recording','replayed_non_uav':'controlled_replay_negative_control'}[cat]
        req(d.design_scope==expected_scope,'Design scope mismatch '+rid)
        for a in q.to_dict('records'):
            ch=int(a['channel_index']);name=f'dataset/data/{cat}/{sid}/{rid}/{rid}__ch-{ch:02d}.wav'
            req('dataset/'+a['relative_path']==name and name in inv.index and int(inv.loc[name,'bytes'])==int(a['file_size_bytes']),'Path/size mismatch '+name)
        a=q[q.channel_index==str(CHANNEL)].iloc[0].to_dict();member='dataset/'+a['relative_path'];samples=int(a['sample_count']);req(samples>=4*FS and abs(samples/FS-float(r['duration_seconds']))<.002,'Duration mismatch '+rid)
        req(len(a['sha256'])==64,'Invalid source SHA256 '+rid)
        group=sp.split_group_id or sid # for group-aware summaries, not independent trial count
        rows.append(dict(**r,category=cat,stratum=r['scene_type'] if positive else 'controlled_replay' if replay else 'real_background',label='drone' if positive else 'background',split_group_id=sp.split_group_id,group=group,member=member,source_sha256=a['sha256'],source_bytes=int(a['file_size_bytes']),compressed_bytes=int(inv.loc[member,'compressed_bytes']),crc32=inv.loc[member,'crc32'],sample_count=samples))
    return meta,select(rows),paths

def cut(payload,r):
    req(len(payload)==r['source_bytes'] and digest(payload)==r['source_sha256'],'Source WAV SHA256/size mismatch '+r['recording_id'])
    fs,x=wavfile.read(io.BytesIO(payload));req(fs==FS and x.dtype==np.int16 and x.ndim==1 and len(x)==r['sample_count'],'Native WAV format mismatch '+r['recording_id'])
    # Fixed one-second starts at 1/3 and 2/3 of the usable start range.
    starts=[(len(x)-FS)//3,2*(len(x)-FS)//3];req(starts[1]-starts[0]>=FS,'Recording too short for fixed windows')
    pcm=[];stats=[]
    for start in starts:
        native=x[start:start+FS].astype(np.float64)/32768.0
        y=resample_poly(native,147,320);req(y.shape==(22050,) and np.isfinite(y).all(),'Resampling failure')
        z=y*32768.0;pcm.append(z)
        stats.append(dict(start_sample=int(start),start_seconds=start/FS,native_rms_dbfs=float(10*np.log10(max(np.mean(native*native),1e-30))),rms_dbfs=float(10*np.log10(max(np.mean(y*y),1e-30))),peak_abs=float(np.max(np.abs(y))),overrange_fraction=float(np.mean((y<-1)|(y>32767/32768))),waveform_sha256=digest(z.tobytes())))
    return np.stack(pcm),stats

def extract(z,r,cache):
    rid=r['recording_id'];p=cache/(rid+'.npy');j=cache/(rid+'.json')
    q=z.getinfo(r['member']);req(q.file_size==r['source_bytes'] and f'{q.CRC:08x}'==r['crc32'] and q.compress_size==r['compressed_bytes'],'Archive member differs from audit '+rid)
    if j.exists():
        a=read(j);req(a['source_sha256']==r['source_sha256'] and a['member']==r['member'] and p.exists() and sha(p)==a['cache_sha256'],'Cache provenance/integrity mismatch '+rid)
        pcm=np.load(p,allow_pickle=False);req(pcm.shape==(2,22050) and pcm.dtype==np.float64 and np.isfinite(pcm).all(),'Invalid cached waveforms')
        req([digest(x.tobytes()) for x in pcm]==[s['waveform_sha256'] for s in a['stats']],'Cached waveform hash mismatch')
        return pcm,a['stats']
    pcm,stats=cut(z.read(q),r) # zip CRC and published SHA256 both verified
    tmp=p.with_suffix('.tmp');
    with tmp.open('wb') as f:np.save(f,pcm,allow_pickle=False)
    tmp.replace(p);write(j,dict(source_sha256=r['source_sha256'],member=r['member'],cache_sha256=sha(p),stats=stats));return pcm,stats

def prepare(meta,rows,paths,archive):
    DATA.mkdir(parents=True,exist_ok=True);cache=DATA/'cache';cache.mkdir(exist_ok=True)
    protocol=dict(source_url=audit.URL,source_sha256=audit.SHA256,channel=CHANNEL,targets=TARGET,selection='metadata-only round robin; two fixed nonoverlapping 1s windows per recording',preprocessing='PCM16 full scale; polyphase 147/320; float PCM-count units; no gain correction',audit_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},script_sha256=sha(__file__),sources=rows)
    p=DATA/'protocol.json'
    if p.exists():req(read(p)==protocol,'Preparation protocol changed; preserve old data')
    else:write(p,protocol)
    def run(z):
        req(len([q for q in z.infolist() if not q.is_dir()])==meta['archive_members'],'Archive count changed')
        vals={};print('Selected compressed audio size (MB):',round(sum(r['compressed_bytes'] for r in rows)/1e6,1),flush=True)
        # Read in archive order to reduce network seeks; output in frozen selection order.
        for i,r in enumerate(sorted(rows,key=lambda r:z.getinfo(r['member']).header_offset),1):
            vals[r['recording_id']]=extract(z,r,cache)
            if i%10==0 or i==len(rows):print(f'Verified recordings {i}/{len(rows)}',flush=True)
        return vals
    if archive:
        req(sha(archive)==audit.SHA256,'Full archive SHA256 mismatch')
        with zipfile.ZipFile(archive) as z:vals=run(z)
        transferred=None
    else:
        with audit.RangeZIP(audit.URL) as f:
            req(f.size==20351796153,'Remote archive size changed');f.block=4*1024*1024
            with zipfile.ZipFile(f) as z:vals=run(z)
            transferred=f.bytes_read
    manifest=[];arrays=[]
    for r in rows:
        pcm,stats=vals[r['recording_id']]
        for i,s in enumerate(stats):
            manifest.append(dict(filename=r['recording_id']+f'_w{i}.npy',partition='external_test',channel_index=CHANNEL,window_index=i,**r,**s));arrays.append(pcm[i])
    v=pd.DataFrame(manifest);pcm=np.stack(arrays);req(len(v)==224 and v.filename.is_unique and v.waveform_sha256.is_unique,'Unexpected count or exact duplicate waveform; investigate before scoring')
    v.to_csv(DATA/'manifest.csv',index=False);np.save(DATA/'pcm_counts.npy',pcm,allow_pickle=False)
    write(DATA/'prepared.json',dict(protocol_sha256=sha(p),manifest_sha256=sha(DATA/'manifest.csv'),pcm_sha256=sha(DATA/'pcm_counts.npy'),windows=len(v),remote_bytes_this_run=transferred,full_archive_verified=bool(archive)))
    return v,pcm

def auc(y,s):
    n=int(y.sum());b=int((~y).sum());return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*b)) if n and b else np.nan

def metrics(v,d,s):
    y=v.label.eq('drone').to_numpy();bg=v.stratum.eq('real_background').to_numpy();rp=v.stratum.eq('controlled_replay').to_numpy();rows=[];details=[]
    for n,z in d.items():
        p=np.asarray(z,dtype=bool);req(p.shape==y.shape,'Decision shape mismatch');tp=int((p&y).sum());fp=int((p&~y).sum());pd_=p[y].mean();pfa=p[~y].mean();sc=s.get(n)
        rows.append(dict(model=n,TP=tp,FN=int(y.sum())-tp,FP=fp,TN=int((~y).sum())-fp,PD=pd_,PFA=pfa,BA=(pd_+1-pfa)/2,AUC=auc(y,sc) if sc is not None else np.nan,PFA_field=p[bg].mean(),PFA_replay=p[rp].mean(),BA_field=(pd_+1-p[bg].mean())/2,AUC_field=auc(y[y|bg],sc[y|bg]) if sc is not None else np.nan,PD_quiet=p[v.stratum.eq('quiet_outdoor')].mean(),PD_urban=p[v.stratum.eq('urban_outdoor')].mean()))
        a=v.assign(positive=p.astype(int));
        for field in ('stratum','scene_type','group','recording_id','acquisition_batch_id','horizontal_distance_m','height_m'):
            q=a[y] if field in ('horizontal_distance_m','height_m') else a
            for key,b in q.groupby(field,sort=True):details.append(dict(model=n,dimension=field,value=key,windows=len(b),recordings=b.recording_id.nunique(),drone_windows=int(b.label.eq('drone').sum()),positive=int(b.positive.sum()),rate=b.positive.mean()))
    return pd.DataFrame(rows),pd.DataFrame(details)

def plots(m,g,out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    names=[n for n in FOCUS if n in set(m.model)];a=m.set_index('model').loc[names]
    fig,ax=plt.subplots(figsize=(12,8),layout='constrained');(100*a[['PD','PFA','BA']]).plot.barh(ax=ax);ax.set(xlim=(0,105),xlabel='Percent',title='SEU frozen binary benchmark: all negatives');fig.savefig(out/'01_binary_metrics.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(14,8),layout='constrained');(100*a[['PD_quiet','PD_urban']]).plot.barh(ax=ax[0]);(100*a[['PFA_field','PFA_replay']]).plot.barh(ax=ax[1]);ax[0].set(xlim=(0,105),xlabel='PD [%]',title='Drone environments');ax[1].set(xlim=(0,105),xlabel='PFA [%]',title='Natural vs replayed negatives');fig.savefig(out/'02_condition_metrics.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained');q=g[g.dimension.eq('horizontal_distance_m')].copy();q['distance']=q.value.astype(float)
    for n in names:
        if n not in ['V1','Recovery4','Harmonic','RF_fit_robust','GB_final_pool','Depth4_cal2','Hybrid_cal2','ITU_argmax']:continue
        b=q[q.model.eq(n)].sort_values('distance');ax.plot(b.distance,100*b.rate,'o-',label=n)
    if len(q):
        b=q[q.model.eq(names[0])].sort_values('distance');ax.set_xticks(b.distance,[f'{d:g}\nn={k}' for d,k in zip(b.distance,b.windows)])
    ax.set(xlabel='Reported horizontal distance [m]; n = windows',ylabel='PD [%]',ylim=(0,105),title='Descriptive distance dependence (conditions confounded)');ax.legend(fontsize=8);fig.savefig(out/'03_distance_detection.png',dpi=150);plt.close(fig)

def selftest():
    import tempfile
    t=np.arange(4*FS)/FS;x=np.rint(.1*32768*np.sin(2*np.pi*250*t)).astype(np.int16);b=io.BytesIO();wavfile.write(b,FS,x);payload=b.getvalue();r=dict(source_bytes=len(payload),source_sha256=digest(payload),recording_id='test',sample_count=len(x),member='test.wav',compressed_bytes=len(payload),crc32='')
    p,stats=cut(payload,r);req(p.shape==(2,22050) and stats[1]['start_sample']-stats[0]['start_sample']>=FS and abs(stats[0]['rms_dbfs']-20*np.log10(.1/np.sqrt(2)))<.03,'Waveform check')
    v=pd.DataFrame(dict(label=['drone','drone','background','background'],stratum=['quiet_outdoor','urban_outdoor','real_background','controlled_replay'],scene_type=['a','b','c','d'],group=['a','b','c','d'],recording_id=['a','b','c','d'],acquisition_batch_id=['a','b','c','d'],horizontal_distance_m=['5','10','',''],height_m=['5','10','','']))
    m,g=metrics(v,{'V1':np.array([1,1,0,1])},{'V1':np.array([.8,.7,.1,.9])});req(m.PD.iloc[0]==1 and m.PFA.iloc[0]==.5 and m.BA.iloc[0]==.75 and m.AUC.iloc[0]==.5 and m.PFA_field.iloc[0]==0 and m.PFA_replay.iloc[0]==1,'Metric check')
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);zpath=folder/'test.zip'
        with zipfile.ZipFile(zpath,'w') as z:z.writestr('test.wav',payload)
        with zipfile.ZipFile(zpath) as z:
            r['crc32']=f'{z.getinfo("test.wav").CRC:08x}';a,_=extract(z,r,folder);c,_=extract(z,r,folder);req(np.array_equal(a,c),'Cache replay check')
        plots(m,g,folder);req(len(list(folder.glob('*.png')))==3,'Plot check')
    print('SEU synthetic waveform, binary metrics, cache and plots: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();selftest()
    if a.self_test:return
    req(Path.cwd().resolve()==ROOT and a.threads>0,'Run from repo root; threads must be positive');start=time.perf_counter();req(not (OUT/'completed.json').exists(),'Completed evaluation exists; preserve it')
    meta,rows,paths=plan(AUD);print('Metadata validation PASS. Selection:',dict(collections.Counter(r['stratum'] for r in rows)),flush=True)
    v,pcm=prepare(meta,rows,paths,a.archive);print('SEU PREPARATION PASS\n',v.groupby('stratum').agg(windows=('filename','size'),recordings=('recording_id','nunique'),rms_median=('rms_dbfs','median')).to_string(),flush=True)
    if a.prepare_only:return
    import evaluate_receiver_sensitivity as receiver
    import evaluate_gain_sensitivity as gain
    import evaluate_all_frozen_test as ref
    ctx=receiver.load_context(a);h=ctx['h'];
    for p in [DATA/'prepared.json',DATA/'protocol.json',DATA/'manifest.csv',DATA/'pcm_counts.npy',Path(__file__),Path(audit.__file__),Path(receiver.__file__),Path(gain.__file__),Path(ref.__file__),*paths]:ref.add(h,p)
    OUT.mkdir(parents=True,exist_ok=True);protocol=dict(prepared_sha256=sha(DATA/'prepared.json'),scope='binary_zero_shot',policies=ctx['families'],inputs_sha256={str(k):z for k,z in h.items()});write(OUT/'protocol.json',protocol);print('SEU EVALUATION PROTOCOL SHA256:',sha(OUT/'protocol.json'),flush=True)
    d,s,F=gain.infer(ctx,v,pcm)
    req(set(d)==set(ctx['families']) and len(d)==35,'Frozen policy count')
    for n in ['ACF','Harmonic','Temporal']:d[n]=F['margin::'+n].to_numpy()>0;s[n]=F['margin::'+n].to_numpy()
    m,g=metrics(v,d,s);m.to_csv(OUT/'binary_metrics.csv',index=False);g.to_csv(OUT/'condition_rates.csv',index=False)
    pd.concat([v,pd.DataFrame(d).add_prefix('decision::'),pd.DataFrame(s).add_prefix('score::')],axis=1).to_csv(OUT/'decisions_scores.csv',index=False);pd.concat([v[['filename']],F],axis=1).to_csv(OUT/'features.csv',index=False)
    plots(m,g,OUT);ref.verify(h);print('\nSEU BINARY ZERO-SHOT BENCHMARK (combined PFA primary):\n',m.to_string(index=False,float_format=lambda x:f'{x:.4f}'),flush=True)
    write(OUT/'completed.json',dict(protocol_sha256=sha(OUT/'protocol.json'),windows=len(v),policies=35,component_diagnostics=3,outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='completed.json'},elapsed_s=time.perf_counter()-start));print('Frozen inputs unchanged. Saved:',OUT,flush=True)

if __name__=='__main__':main()
