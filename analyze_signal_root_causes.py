"""Post-hoc signal diagnosis. Run beside analyze_cross_dataset_failures.py.
No training, detector inference, threshold fitting, downloads or archive changes.
"""
import argparse, hashlib, io, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft, welch, correlate
from scipy.ndimage import median_filter, maximum_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FS=22050
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/signal_root_cause_analysis'
DOMAINS=['ITU','Svanstrom','DDL','SEU']
EPS=1e-30

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def wav(root,name,expected,check):
    p=(root/name).resolve(); require(p.is_relative_to(root.resolve()),'Unsafe audio path')
    check(p,expected); fs,x=wavfile.read(io.BytesIO(p.read_bytes()))
    require(fs==FS and x.dtype==np.int16 and x.shape==(FS,),f'Bad WAV {p}')
    return x

def audio_loader(domain,v,old):
    folder=ROOT/'results'/old.FOLDERS[domain]
    protocol=read(folder/'protocol.json')
    if domain=='ITU':
        done=read(folder/'completed.json'); h=read(old.checked(folder/'audio_sha256.json',done['outputs_sha256']['audio_sha256.json']))
        require(h==protocol['test_audio_expected_sha256'] and set(h)==set(v.filename),'ITU audio identity')
        return lambda i:wav(ROOT/'data/itu',v.filename.iloc[i],h[v.filename.iloc[i]],old.checked)
    if domain=='Svanstrom':
        base=ROOT/'data/external/svanstrom/prepared_v1'
        m=pd.read_csv(old.checked(base/'manifest.csv',protocol['manifest_sha256']))
        m=old.aligned(m,v.filename.tolist())
        for k in ['label','group']: require(m[k].astype(str).equals(v[k].astype(str)),f'Svanstrom {k} mismatch')
        return lambda i:wav(base,v.filename.iloc[i],m.sha256.iloc[i],old.checked)
    base=ROOT/'data/external'/('ddl/prepared_positive_v1' if domain=='DDL' else 'seu/prepared_binary_v1')
    p=old.checked(base/'prepared.json',protocol['prepared_sha256']); meta=read(p)
    m=pd.read_csv(old.checked(base/'manifest.csv',meta['manifest_sha256']))
    a=np.load(old.checked(base/'pcm_counts.npy',meta['pcm_sha256']),allow_pickle=False)
    require(a.shape==(len(v),FS) and a.dtype==np.float64 and np.isfinite(a).all(),'Invalid prepared PCM')
    require(m.filename.is_unique and set(m.filename)==set(v.filename),'Prepared identity')
    ix=pd.Index(m.filename).get_indexer(v.filename); m=m.iloc[ix].reset_index(drop=True)
    for k in ['label','group','waveform_sha256']:
        require(m[k].astype(str).equals(v[k].astype(str)),f'{domain} {k} mismatch')
    def get(i):
        x=a[ix[i]]; require(hashlib.sha256(x.tobytes()).hexdigest()==m.waveform_sha256.iloc[i],'PCM hash mismatch'); return x
    return get

def diagnose(pcm):
    x=pcm.astype(float)/32768.; centered=x-x.mean()
    f,p=welch(centered,FS,window='hann',nperseg=4096,noverlap=3072,scaling='density')
    sf,t,z=stft(centered,FS,window='hann',nperseg=2048,noverlap=1536,boundary=None,padded=False)
    power=np.abs(z)**2
    # Same descriptive comb scan as previous experiment (not a frozen detector).
    # Use uncentered signal to match previous probe exactly.
    _,_,zc=stft(x,FS,window='hann',nperseg=2048,noverlap=1536,boundary=None,padded=False)
    P=np.abs(zc)**2; P=P[:int(np.ceil(8*500/(FS/2048)))+20]
    floor=median_filter(P,size=(15,1),mode='nearest')
    contrast=maximum_filter1d(10*np.log10(np.maximum(P,EPS)/np.maximum(floor,EPS)),size=3,axis=0)
    f0=np.arange(80.,501.,2.); bins=np.rint(f0[:,None]*np.arange(1,9)[None,:]/(FS/2048)).astype(int)
    frame_comb=contrast[bins].mean(axis=1); profile=np.median(frame_comb,axis=1)
    inside=(f0>=170)&(f0<=350); best=int(np.argmax(profile)); candidate=f0[best]
    ac=correlate(centered,centered,mode='full',method='fft')[len(x)-1:]; ac=ac[:int(.025*FS)+1]/max(ac[0],EPS)
    lag=np.arange(len(ac))/FS; search=(lag>=1/500)&(lag<=1/80); aci=np.flatnonzero(search)[np.argmax(ac[search])]
    def band(lo,hi): return float(p[(f>=lo)&(f<hi)].sum()*(f[1]-f[0]))
    total=band(0,FS/2+1)
    metrics=dict(rms_dbfs=20*np.log10(max(np.sqrt(np.mean(x*x)),1e-15)),peak_abs=np.max(np.abs(x)),digital_rail_fraction=np.mean((pcm==-32768)|(pcm==32767)) if pcm.dtype==np.int16 else np.nan,overrange_fraction=np.mean((x<-1)|(x>32767/32768)),candidate_hz=candidate,comb_db=profile[best],in_band_comb_db=profile[inside].max(),out_minus_in_db=profile[~inside].max()-profile[inside].max(),candidate_outside=int(not inside[best]),acf_peak=ac[aci],acf_candidate_hz=1/lag[aci],relative_4500_6500=band(4500,6500)/max(total,EPS),band_80_1500_fraction=band(80,1500)/max(total,EPS))
    return metrics,(x,f,p,sf,t,power,f0,profile,lag,ac,frame_comb)

def select_examples(table,n=2):
    # Extremes of agreement within each original stratum; separate groups per cohort.
    rows=[]
    for (d,s),q in table.groupby(['domain','stratum'],sort=True):
        require(q.label.nunique()==1,'Mixed label stratum')
        pos=q.label.iloc[0]=='drone'; used=set()
        for easy in (False,True):
            ordered=q.sort_values(['policies_wrong','filename'],ascending=[easy,True]); picked=0
            # Prefer different recording groups across both cohorts; relax only if unavailable.
            local=set()
            for avoid in (True,False):
                for _,r in ordered.iterrows():
                    if picked>=n: break
                    if r.group in local or (avoid and r.group in used): continue
                    if any(z['domain']==d and z['filename']==r.filename for z in rows): continue
                    z=r.to_dict();z['cohort']='easy' if easy else 'hard';z['harmonic_case']=('TP' if pos else 'FP') if str(r.get('harmonic',False)).lower() in ('true','1','1.0') else ('FN' if pos else 'TN');z['selection_note']='policy agreement extreme, not an individual detector outcome'; rows.append(z);local.add(r.group);used.add(r.group);picked+=1
                if picked>=n: break
    # Ensure available harmonic true/false outcomes are represented per stratum,
    # even when agreement extremes happen to have the same harmonic decision.
    if 'harmonic' in table:
        for (d,s),q in table.groupby(['domain','stratum'],sort=True):
            flags=q.harmonic.astype(str).str.lower().isin(['true','1','1.0'])
            for pred in (False,True):
                case=('TP' if q.label.iloc[0]=='drone' else 'FP') if pred else ('FN' if q.label.iloc[0]=='drone' else 'TN')
                if any(z['domain']==d and z['stratum']==s and z['harmonic_case']==case for z in rows):continue
                candidates=q[flags==pred].sort_values(['policies_wrong','filename'],ascending=[False,True])
                if len(candidates):
                    z=candidates.iloc[0].to_dict();z.update(cohort='harmonic_'+case,harmonic_case=case,selection_note='additional actual harmonic decision outcome');rows.append(z)
    return pd.DataFrame(rows)

def panel(row,a,path):
    x,f,p,sf,t,power,f0,profile,lag,ac,comb=a
    fig,ax=plt.subplots(3,2,figsize=(12,9),layout='constrained')
    fig.suptitle(f"{row.domain} | {row.stratum} | {row.cohort} | {row.policies_wrong}/35 wrong\n{row.filename}",fontsize=12)
    ax[0,0].plot(np.arange(len(x))/FS,x,lw=.6);ax[0,0].set(xlabel='Time (s)',ylabel='Full-scale amplitude',title='Waveform (not peak normalized)',ylim=(-max(1.05,np.max(np.abs(x))*1.05),max(1.05,np.max(np.abs(x))*1.05)))
    ax[0,1].plot(f,10*np.log10(np.maximum(p,EPS)),lw=.8);ax[0,1].set(xlim=(0,8000),ylim=(-150,0),xlabel='Frequency (Hz)',ylabel='dB re FS²/Hz',title='Welch PSD (absolute digital level)')
    db=10*np.log10(np.maximum(power,EPS));im=ax[1,0].pcolormesh(t,sf,db,shading='auto',vmin=-100,vmax=-20);ax[1,0].set(ylim=(0,8000),xlabel='Time (s)',ylabel='Frequency (Hz)',title='STFT power (fixed digital scale)');fig.colorbar(im,ax=ax[1,0],label='dB re FS²')
    ax[1,1].plot(f0,profile);ax[1,1].axvspan(170,350,alpha=.15,label='Original search band');ax[1,1].axvline(row.candidate_hz,ls='--',label='Descriptive candidate');ax[1,1].set(xlabel='Candidate spacing (Hz)',ylabel='Local contrast (dB)',title='Median harmonic comb response');ax[1,1].legend(fontsize=8)
    ax[2,0].plot(lag[1:]*1000,ac[1:]);ax[2,0].axvspan(1000/500,1000/80,alpha=.12);ax[2,0].set(xlabel='Lag (ms)',ylabel='Normalized ACF',ylim=(-1,1),title='Autocorrelation (DC removed)')
    im=ax[2,1].pcolormesh(t,f0,comb,shading='auto',vmin=-5,vmax=20);ax[2,1].axhline(170,ls='--',color='white');ax[2,1].axhline(350,ls='--',color='white');ax[2,1].set(xlabel='Time (s)',ylabel='Candidate spacing (Hz)',title='Comb contrast across time');fig.colorbar(im,ax=ax[2,1],label='dB')
    fig.savefig(path,dpi=130);plt.close(fig)

def overview(q,out):
    metrics=['rms_dbfs','comb_db','out_minus_in_db','acf_peak','relative_4500_6500','candidate_hz']
    fig,axes=plt.subplots(3,2,figsize=(14,11),layout='constrained')
    for k,ax in zip(metrics,axes.flat):
        labels=[];values=[];colors=[]
        for d in DOMAINS:
            for label in ('drone','background','helicopter'):
                x=q[(q.domain==d)&(q.label==label)][k].dropna()
                if len(x):labels.append(d+'\n'+label);values.append(x);colors.append(label)
        b=ax.boxplot(values,showfliers=False,patch_artist=True);ax.set_xticks(range(1,len(labels)+1),labels,rotation=35,ha='right',fontsize=8)
        for box,label in zip(b['boxes'],colors):box.set_facecolor({'drone':'#6baed6','background':'#bdbdbd','helicopter':'#fdae6b'}[label])
        ax.set_title(k);ax.grid(axis='y',alpha=.2)
    fig.suptitle('All frozen windows | descriptive signal metrics (not independent observations)');fig.savefig(out/'01_all_window_distributions.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    for d,ax in zip(DOMAINS,axes.flat):
        z=q[q.domain==d]
        for s,g in z.groupby('stratum'):
            ax.scatter(g.comb_db,g.policies_wrong,s=12,alpha=.5,label=s)
        ax.set(title=d,xlabel='Broad harmonic comb contrast (dB)',ylabel='Policies wrong',ylim=(-1,36));ax.legend(fontsize=8)
    fig.savefig(out/'02_comb_vs_policy_failures.png',dpi=150);plt.close(fig)

def selftest():
    t=np.arange(FS)/FS;x=sum(np.cos(2*np.pi*k*250*t)/k for k in range(1,9))*.1
    p=np.rint(x*32768).astype(np.int16);m,a=diagnose(p)
    require(abs(m['candidate_hz']-250)<=12 and m['acf_peak']>.8,'Synthetic periodicity check')
    z,_=diagnose(np.zeros(FS,dtype=np.int16));require(z['acf_peak']==0 and np.isfinite(list(z.values())).all(),'Silence check')
    q=pd.DataFrame(dict(domain=['ITU']*4,stratum=['drone']*4,label=['drone']*4,filename=list('abcd'),group=list('abcd'),policies_wrong=[0,5,30,35]));s=select_examples(q,1);require(s.filename.tolist()==['d','a'],'Selection order')
    with tempfile.TemporaryDirectory() as td:
        r=pd.Series({**s.iloc[0].to_dict(),**m});panel(r,a,Path(td)/'test.png');require((Path(td)/'test.png').stat().st_size>10000,'Plot test')
    print('Synthetic comb, ACF, silence, selection and plot: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--examples',type=int,default=2);args=ap.parse_args();require(args.examples>=1,'Examples must be positive');selftest()
    if args.self_test:return
    import analyze_cross_dataset_failures as old
    require(not OUT.exists(),'Output exists; preserve or rename it before re-running')
    data=old.load_all(); prev=old.OUT; provenance=read(old.checked(prev/'provenance.json'))
    e=pd.read_csv(old.checked(prev/'window_errors.csv',provenance['outputs']['window_errors.csv']))
    require(len(e)==2138 and not e.duplicated(['domain','filename']).any(),'Cohort inventory')
    records=[]; arrays={}; selected=select_examples(e,args.examples);keys=set(zip(selected.domain,selected.filename))
    for d,(v,D,S,F) in data.items():
        cohort=e[e.domain==d].set_index('filename').loc[v.filename].reset_index();y=v.label.eq('drone').to_numpy();pol=D.drop(columns=old.COMP).to_numpy(bool);wrong=np.sum(pol!=y[:,None],axis=1)
        require(np.array_equal(wrong,cohort.policies_wrong),'Frozen error alignment '+d)
        for k in ['label','group','stratum']:require(cohort[k].astype(str).equals(v[k].astype(str)),f'{d} {k} alignment')
        get=audio_loader(d,v,old)
        for i,row in cohort.iterrows():
            m,a=diagnose(get(i));r={**row.to_dict(),**m};records.append(r)
            if (d,row.filename) in keys: arrays[d,row.filename]=a
        print(f'{d}: {len(v)} verified windows analyzed',flush=True)
    q=pd.DataFrame(records);require(len(q)==2138,'Missing windows')
    for p,h in old.H.items():require(sha(p)==h,'Input changed '+str(p))
    OUT.mkdir(parents=True);(OUT/'examples').mkdir();q.to_csv(OUT/'all_window_signal_metrics.csv',index=False)
    cols=[c for c in q.columns if c not in e.columns];s=selected.merge(q[['domain','filename']+cols],on=['domain','filename'],validate='one_to_one');s.to_csv(OUT/'selected_examples.csv',index=False)
    summary=q.groupby(['domain','stratum','harmonic']).agg(windows=('filename','size'),groups=('group','nunique'),rms_dbfs=('rms_dbfs','median'),comb_db=('comb_db','median'),outside_fraction=('candidate_outside','mean'),out_minus_in_db=('out_minus_in_db','median'),acf_peak=('acf_peak','median'),candidate_hz=('candidate_hz','median'));summary.to_csv(OUT/'harmonic_condition_summary.csv')
    overview(q,OUT)
    for i,r in s.iterrows():panel(r,arrays[r.domain,r.filename],OUT/'examples'/f'{i+1:02d}_{r.domain}_{r.stratum}_{r.cohort}.png')
    (OUT/'provenance.json').write_text(json.dumps(dict(scope='post-hoc descriptive; no training or inference; candidate spacing is not rotor truth; selection by agreement extremes and missing harmonic outcomes',script_sha256=sha(Path(__file__)),inputs={str(p.relative_to(ROOT)):h for p,h in old.H.items()},outputs={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}),indent=2))
    print('\nHARMONIC CONDITION SUMMARY\n'+summary.round(3).to_string());print('\nSELECTED EXAMPLES\n'+s[['domain','stratum','cohort','policies_wrong','filename','candidate_hz','comb_db','acf_peak']].round(3).to_string(index=False));print(f'\nSaved {2+len(s)} PNG figures to {OUT}; no model changes.',flush=True)

if __name__=='__main__':main()
