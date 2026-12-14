"""Bounded DDL positive-only benchmark; use audit_v3 and frozen 35-policy inference.
No training, threshold changes or hardware/channel selection using scores.
Run from repository root. --prepare-only stops before any inference.
Interrupted extraction resumes from individually hashed cache entries.
"""
import argparse, collections, hashlib, io, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly
import audit_external_ddl_v3 as audit

ROOT=Path(__file__).resolve().parent
AUD=ROOT/'data/external/ddl/audit_v3'
DATA=ROOT/'data/external/ddl/prepared_positive_v1'
OUT=ROOT/'results/external_ddl_positive_zero_shot'
CLASSES=('MINI','PRO4'); TARGET=100; CHANNEL=0; MODAL=307244
EXPECTED={'MINI':37249,'PRO4':24854}
HIGHLIGHT=['V1','Recovery4','Harmonic','ACF','Original6','Multiband4','linear_6','rbf_pool4','RF_fit_robust','GB_final_pool','GB_final_robust','Depth4_cal2','Hybrid_cal2','ITU_argmax']

def req(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)

def candidate_order(rows):
    """Round robin sessions; in each session round robin range bins; evenly spread time within bins."""
    def spread(seq):
        if not seq:return []
        q=collections.deque([(0,len(seq))]);out=[]
        while q:
            a,b=q.popleft();i=(a+b)//2;out.append(seq[i])
            if a<i:q.append((a,i))
            if i+1<b:q.append((i+1,b))
        return out
    def rr(d):
        queues=[collections.deque(d[k]) for k in sorted(d)];out=[]
        while queues:
            for q in queues:out.append(q.popleft())
            queues=[q for q in queues if q]
        return out
    by=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in rows:
        raw=r['range_raw_start'];b=int(raw)//50 if raw.isdigit() else 9999
        by[r['group']][b].append(r)
    return rr({g:rr({b:spread(sorted(rs,key=lambda r:r['start_sequence'])) for b,rs in bins.items()}) for g,bins in by.items()})

def load_plan(folder):
    meta=read(folder/'audit.json');req(meta['benchmark_scope']=='positive_only' and meta['classes']==EXPECTED and meta['wav_members']==62103 and meta['source_url']==audit.URL and meta['expected_md5']==audit.MD5,'Unexpected DDL audit')
    inv=pd.read_csv(folder/'inventory.csv',dtype=str,keep_default_na=False).set_index('member',verify_integrity=True)
    c=pd.read_csv(folder/'candidate_windows.csv',dtype=str,keep_default_na=False)
    req(len(c)==5795,'Unexpected candidate count')
    rows=[];seen=set()
    for r in c.to_dict('records'):
        names=json.loads(r['members_json']);crcs=json.loads(r['zip_crc32_json']);req(len(names)==len(crcs)==10 and len(set(names))==10,'Invalid member list')
        req(not (seen & set(names)),'Overlapping candidate windows');seen.update(names)
        z=inv.loc[names];seq=z.sequence.astype(int).to_numpy();t=z.timestamp_ms.astype('int64').to_numpy()
        req(np.array_equal(seq,np.arange(int(r['start_sequence']),int(r['start_sequence'])+10)) and seq[-1]==int(r['end_sequence']),'Sequence mismatch')
        req(z.archive_folder.eq(r['archive_folder']).all() and z.flight.eq(r['flight']).all() and z.session.eq(r['session']).all() and z.source_class.eq(r['source_class']).all() and z.label.eq('drone').all(),'Group/label mismatch')
        req(z.zip_crc32.tolist()==crcs and z.range_raw.iloc[0]==r['range_raw_start'] and z.range_raw.iloc[-1]==r['range_raw_end'],'Metadata mismatch')
        req(np.isin(np.diff(t),[0,1000]).all() and t[-1]-t[0] in (0,1000),'Timestamp discontinuity')
        # Avoid all nonstandard member sizes, including anomalously long recordings.
        if not z.uncompressed_bytes.astype(int).eq(MODAL).all():continue
        r.update(start_sequence=int(r['start_sequence']),end_sequence=int(r['end_sequence']),group=r['flight']+'-'+r['session'],members=names,crcs=crcs,id=digest('\n'.join(names).encode())[:24])
        rows.append(r)
    req(len({r['id'] for r in rows})==len(rows),'Candidate identity collision')
    plan={cl:candidate_order([r for r in rows if r['source_class']==cl]) for cl in CLASSES}
    req(all(len(v)>=TARGET for v in plan.values()),'Insufficient standard-size windows')
    return meta,plan

class InvalidAudio(ValueError):pass

def reconstruct(payloads):
    pieces=[]
    for payload in payloads:
        try:fs,x=wavfile.read(io.BytesIO(payload))
        except (ValueError,EOFError,OSError,NotImplementedError) as e:raise InvalidAudio(str(e)) from e
        if fs!=96000 or x.shape!=(9600,8) or x.dtype!=np.int32:raise InvalidAudio(f'Unexpected WAV {fs} {x.shape} {x.dtype}')
        pieces.append(x[:,CHANNEL])
    req(len(pieces)==10,'Expected 10 segments')
    native=np.concatenate(pieces).astype(np.float64)/2147483648.0
    # 96 kHz -> 22.05 kHz = 147/640; anti-alias and concatenate BEFORE resampling.
    y=resample_poly(native,147,640)
    req(y.shape==(22050,) and np.isfinite(y).all(),'Resampling failed')
    # Float PCM-count units accepted by the verified gain experiment inference adapter.
    # Preserve full-scale amplitude; no gain normalization or new quantization.
    return (y*32768.0).astype(np.float64),dict(native_rms_dbfs=float(10*np.log10(max(np.mean(native*native),1e-30))),rms_dbfs=float(10*np.log10(max(np.mean(y*y),1e-30))),peak_abs=float(np.max(np.abs(y))),overrange_fraction=float(np.mean((y<-1)|(y>32767/32768))))

def extract_candidate(z,r,cache):
    p=cache/(r['id']+'.npy');j=cache/(r['id']+'.json')
    if j.exists():
        item=read(j);req(item['id']==r['id'] and item['members']==r['members'] and item['crcs']==r['crcs'],'Cache provenance mismatch')
        if item['status']=='invalid':return item,None
        req(p.exists() and sha(p)==item['npy_sha256'],'Cache waveform mismatch');x=np.load(p,allow_pickle=False);req(x.shape==(22050,) and x.dtype==np.float64 and np.isfinite(x).all(),'Bad cache waveform');return item,x
    payloads=[]
    for name,crc in zip(r['members'],r['crcs']):
        q=z.getinfo(name);req(q.file_size==MODAL and f'{q.CRC:08x}'==crc,'ZIP directory differs from audit: '+name)
        payloads.append(z.read(q)) # ZIP CRC and transport failures propagate; do not silently replace.
    item={**r,'source_sha256':[digest(b) for b in payloads]}
    try:x,stats=reconstruct(payloads)
    except InvalidAudio as e:
        item.update(status='invalid',reason=str(e));write(j,item);return item,None
    tmp=p.with_suffix('.tmp');
    with tmp.open('wb') as f:np.save(f,x,allow_pickle=False)
    tmp.replace(p);item.update(status='valid',npy_sha256=sha(p),waveform_sha256=digest(x.tobytes()),**stats);write(j,item);return item,x

def prepare(meta,plan,archive_path):
    DATA.mkdir(parents=True,exist_ok=True);cache=DATA/'cache';cache.mkdir(exist_ok=True)
    protocol=dict(source=audit.URL,expected_md5=audit.MD5,full_archive_verified=bool(archive_path),channel_index=CHANNEL,per_class=TARGET,scale='int32 / 2**31; float PCM-count units after polyphase 147/640',selection='metadata only; session round robin, 50-unit range bins, time spread; reject nonstandard audio and exact duplicate waveform',audit_sha256={n:sha(AUD/n) for n in ('audit.json','inventory.csv','candidate_windows.csv')},script_sha256=sha(__file__),audit_code_sha256=sha(audit.__file__),candidate_order={cl:[r['id'] for r in plan[cl]] for cl in CLASSES})
    pp=DATA/'protocol.json'
    if pp.exists():
        old=read(pp);# allow switching transport modes; not selection or preprocessing
        req({k:v for k,v in old.items() if k!='full_archive_verified'}=={k:v for k,v in protocol.items() if k!='full_archive_verified'},'Preparation protocol changed; preserve old directory')
    else:write(pp,protocol)
    if archive_path:
        print('Checking local full archive MD5...',flush=True)
        with archive_path.open('rb') as f:req(hashlib.file_digest(f,'md5').hexdigest()==audit.MD5,'Local archive MD5 mismatch')
    def run(z):
        req(len([q for q in z.infolist() if not q.is_dir()])==meta['wav_members'],'Archive inventory count changed')
        chosen=[];arrays=[];excluded=[];seen=set()
        for cl in CLASSES:
            n=0
            for r in plan[cl]:
                item,x=extract_candidate(z,r,cache)
                if x is None:excluded.append(item);continue
                if item['waveform_sha256'] in seen:excluded.append({**item,'status':'duplicate','reason':'Exact prepared waveform duplicate'});continue
                seen.add(item['waveform_sha256']);chosen.append(item);arrays.append(x);n+=1
                if n%10==0 or n==TARGET:print(f'{cl}: {n}/{TARGET} verified windows',flush=True)
                if n==TARGET:break
            req(n==TARGET,'Not enough valid unique windows for '+cl)
        return chosen,np.stack(arrays),excluded
    # Cache reads remain verified, although archive central directory is reopened on resume.
    if archive_path:
        with zipfile.ZipFile(archive_path) as z:chosen,pcm,excluded=run(z)
        transferred=None
    else:
        with audit.RangeZIP(audit.URL) as r:
            req(r.size==12628837686,'Remote archive size changed')
            with zipfile.ZipFile(r) as z:chosen,pcm,excluded=run(z)
            transferred=r.bytes_read
    rows=[]
    for x in chosen:
        a=x['range_raw_start'];b=x['range_raw_end'];dist=(int(a)+int(b))/2 if a.isdigit() and b.isdigit() else np.nan
        rows.append(dict(filename=x['id']+'.npy',label='drone',partition='external_test',group=x['group'],source_class=x['source_class'],flight=x['flight'],session=x['session'],start_sequence=x['start_sequence'],end_sequence=x['end_sequence'],range_raw_start=a,range_raw_end=b,range_code_mid=dist,channel_index=CHANNEL,rms_dbfs=x['rms_dbfs'],native_rms_dbfs=x['native_rms_dbfs'],peak_abs=x['peak_abs'],overrange_fraction=x['overrange_fraction'],waveform_sha256=x['waveform_sha256'],npy_sha256=x['npy_sha256']))
    v=pd.DataFrame(rows);req(v.filename.is_unique and v.waveform_sha256.is_unique and len(v)==2*TARGET,'Prepared inventory mismatch')
    v.to_csv(DATA/'manifest.csv',index=False);write(DATA/'selected_sources.json',chosen);write(DATA/'excluded_candidates.json',excluded)
    np.save(DATA/'pcm_counts.npy',pcm,allow_pickle=False)
    write(DATA/'prepared.json',dict(protocol_sha256=sha(pp),manifest_sha256=sha(DATA/'manifest.csv'),pcm_sha256=sha(DATA/'pcm_counts.npy'),selected_sources_sha256=sha(DATA/'selected_sources.json'),excluded_sha256=sha(DATA/'excluded_candidates.json'),windows=len(v),remote_bytes_this_run=transferred,full_archive_verified=bool(archive_path)))
    return v,pcm

def summarize(v,dec):
    rows=[];groups=[];ranges=[]
    # Session bootstrap is descriptive: sessions share only two flight dates.
    for name,p in dec.items():
        p=np.asarray(p);req(p.shape==(len(v),) and np.isin(p,[0,1]).all(),'Invalid decisions')
        d=v.assign(positive=p.astype(int));g=d.groupby(['source_class','group'],sort=True).positive.agg(['sum','count']).reset_index();g['PD']=g['sum']/g['count'];g['model']=name;groups.append(g)
        for cl in ['all',*CLASSES]:
            a=d if cl=='all' else d[d.source_class==cl];q=g if cl=='all' else g[g.source_class==cl]
            rows.append(dict(model=name,source_class=cl,windows=len(a),TP=int(a.positive.sum()),FN=int(len(a)-a.positive.sum()),PD=float(a.positive.mean()),sessions=len(q),session_macro_PD=float(q.PD.mean()),worst_session_PD=float(q.PD.min())))
        # Distance raw codes as documented metadata, not measured acoustic distance.
        for (cl,b),a in d.assign(range_bin=pd.cut(d.range_code_mid,[-np.inf,25,50,100,150,200,np.inf],right=False)).groupby(['source_class','range_bin'],observed=True):
            ranges.append(dict(model=name,source_class=cl,range_bin=str(b),windows=len(a),sessions=a.group.nunique(),PD=float(a.positive.mean())))
    return pd.DataFrame(rows),pd.concat(groups,ignore_index=True),pd.DataFrame(ranges)

def plots(m,g,r,v,out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    names=[n for n in HIGHLIGHT if n in set(m.model)]
    p=m.pivot(index='model',columns='source_class',values='PD').loc[names, list(CLASSES)]
    fig,ax=plt.subplots(figsize=(11,8),layout='constrained');(100*p).plot.barh(ax=ax);ax.set(xlim=(0,105),xlabel='Drone detection [%]',title='DDL positive-only benchmark: frozen policies');fig.savefig(out/'01_detection_by_drone.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(14,7),layout='constrained')
    for a,cl in zip(ax,CLASSES):
        q=g[g.source_class.eq(cl)].pivot(index='model',columns='group',values='PD').loc[names];im=a.imshow(100*q,aspect='auto',vmin=0,vmax=100,cmap='viridis');a.set_xticks(range(len(q.columns)),q.columns,rotation=90,fontsize=7);a.set_yticks(range(len(names)),names,fontsize=8);a.set_title(cl+' detection by session [%]');fig.colorbar(im,ax=a)
    fig.savefig(out/'02_session_detection.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained');edges=[-np.inf,25,50,100,150,200,np.inf];bins=[str(b) for b in pd.IntervalIndex.from_breaks(edges,closed='left')];focus=['V1','Recovery4','Harmonic','RF_fit_robust','GB_final_pool','Depth4_cal2','Hybrid_cal2','ITU_argmax']
    for a,cl in zip(ax,CLASSES):
        for n in focus:
            q=r[(r.model==n)&(r.source_class==cl)].set_index('range_bin').reindex(bins);a.plot(range(len(bins)),100*q.PD,marker='o',label=n)
        counts=v[v.source_class.eq(cl)].assign(b=pd.cut(v[v.source_class.eq(cl)].range_code_mid,edges,right=False)).groupby('b',observed=False).size().to_numpy();a.set_xticks(range(len(bins)),[f'{b}\nn={k}' for b,k in zip(bins,counts)],rotation=30,ha='right',fontsize=8);a.set(ylim=(0,105),ylabel='Detection [%]',xlabel='Filename range code bins (not controlled range test)',title=cl);a.legend(fontsize=7)
    fig.savefig(out/'03_detection_by_range.png',dpi=150);plt.close(fig)

def selftest():
    t=np.arange(96000)/96000;x=np.zeros((96000,8),np.int32);x[:,0]=np.rint(.1*np.sin(2*np.pi*250*t)*2**31).astype(np.int32);x[:,1]=np.rint(.3*np.sin(2*np.pi*500*t)*2**31).astype(np.int32)
    b=[]
    for a in np.split(x,10):
        f=io.BytesIO();wavfile.write(f,96000,a);b.append(f.getvalue());req(len(b[-1])==MODAL,'Unexpected synthetic WAV size')
    y,s=reconstruct(b);req(abs(s['rms_dbfs']-20*np.log10(.1/np.sqrt(2)))<.03 and abs(np.argmax(np.abs(np.fft.rfft(y)))-250)<=1,'Channel/gain/resampling check')
    f=io.BytesIO();wavfile.write(f,96000,x[:0]);
    try:reconstruct([f.getvalue()]+b[1:]);raise AssertionError('Empty WAV accepted')
    except InvalidAudio:pass
    rr=[dict(group=g,range_raw_start=str(i*10),start_sequence=i) for g in ['A','B'] for i in range(10)];o=candidate_order(rr);req(len(o)==20 and len({(r['group'],r['start_sequence']) for r in o})==20 and o[0]['group']!=o[1]['group'],'Session selection check')
    v=pd.DataFrame(dict(source_class=['MINI']*2+['PRO4']*2,group=['a','a','b','b'],range_code_mid=[10,20,50,70]));m,g,r=summarize(v,{'V1':np.array([1,0,1,1],bool)});req(m.iloc[0].PD==.75 and m.iloc[0].FN==1 and len(g)==2,'Positive-only metric check')
    print('DDL checks (channel isolation, amplitude, resampling, invalid WAV, metadata selection, positive-only metrics): PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();selftest()
    if a.self_test:return
    req(Path.cwd().resolve()==ROOT,'Run from repository root');req(a.threads>0,'Invalid threads');t=time.perf_counter()
    if not a.prepare_only:req(not (OUT/'completed.json').exists(),'Completed benchmark already exists; preserve it')
    meta,plan=load_plan(AUD);print('Standard-size candidates:',{c:len(q) for c,q in plan.items()},flush=True)
    v,pcm=prepare(meta,plan,a.archive);print('DDL PREPARATION PASS:',v.groupby('source_class').agg(windows=('filename','size'),sessions=('group','nunique'),rms_median=('rms_dbfs','median')).to_string(),flush=True);print('Prepared:',DATA,flush=True)
    if a.prepare_only:return
    import evaluate_receiver_sensitivity as receiver
    import evaluate_gain_sensitivity as gain
    import evaluate_all_frozen_test as ref
    ctx=receiver.load_context(a);h=ctx['h'];
    for p in (DATA/'prepared.json',DATA/'protocol.json',DATA/'manifest.csv',DATA/'pcm_counts.npy',DATA/'selected_sources.json',DATA/'excluded_candidates.json',Path(__file__),Path(audit.__file__)):ref.add(h,p)
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(prepared_sha256=sha(DATA/'prepared.json'),scope='positive_only',policies=ctx['families'],component_diagnostics=['ACF','Harmonic','Temporal'],inputs_sha256={str(k):z for k,z in h.items()})
    write(OUT/'protocol.json',protocol);print('DDL EVALUATION PROTOCOL SHA256:',sha(OUT/'protocol.json'),flush=True)
    d,s,F=gain.infer(ctx,v,pcm);req(set(d)==set(ctx['families']) and len(d)==35,'Frozen policy count')
    for n in ['ACF','Harmonic','Temporal']:d[n]=F['margin::'+n].to_numpy()>0;s[n]=F['margin::'+n].to_numpy()
    m,g,r=summarize(v,d);m.to_csv(OUT/'detection_metrics.csv',index=False);g.to_csv(OUT/'session_rates.csv',index=False);r.to_csv(OUT/'range_rates.csv',index=False)
    pd.concat([v,pd.DataFrame(d).add_prefix('decision::'),pd.DataFrame(s).add_prefix('score::')],axis=1).to_csv(OUT/'decisions_scores.csv',index=False);pd.concat([v[['filename']],F],axis=1).to_csv(OUT/'features.csv',index=False)
    plots(m,g,r,v,OUT);ref.verify(h)
    print('\nDDL POSITIVE-ONLY DETECTION (35 frozen policies + 3 DSP components)');print(m.pivot(index='model',columns='source_class',values='PD').to_string(float_format=lambda x:f'{x:.4f}'))
    print('\nCounts and session summary:');print(m[m.source_class.eq('all')].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    write(OUT/'completed.json',dict(protocol_sha256=sha(OUT/'protocol.json'),windows=len(v),policies=35,component_diagnostics=3,outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='completed.json'},elapsed_s=time.perf_counter()-t))
    print('No PFA, BA or AUC: no verified real negatives. Frozen inputs unchanged. Saved:',OUT,flush=True)

if __name__=='__main__':main()
