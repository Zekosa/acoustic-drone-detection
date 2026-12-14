"""Read-only post-hoc diagnostics of ITU vs Svanstrom frozen benchmarks.
No model training, calibration, threshold export or prediction changes.
Run in project root: python diagnose_external_domain_shift.py
"""
import argparse, hashlib, io, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import welch, spectrogram, butter, sosfiltfilt, correlate, find_peaks
from scipy.stats import rankdata
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
IN=ROOT/'results/all_frozen_test_benchmark'
EX=ROOT/'results/external_svanstrom_zero_shot'
OLD=ROOT/'results/final_test_evaluation'
DATA=ROOT/'data/external/svanstrom/prepared_v1'
OUT=ROOT/'results/external_domain_shift_diagnostics'
PROTOCOLS={IN:'7e219e0b2e74c1709641e50d698472c901c42735ce316f42e38b1e615c5c3ddf',EX:'91c54d8e54ca0cf9e3ebaa9e59dc185bef046f21314e6bbf693778f7c325d941'}
MANIFEST='5c3ae494f7aa8e514cdcf19d18c7a6758d1946ed37c7ab47617dcddff21ad8fc'
POPS=['ITU drone','ITU background','External drone','External background','External helicopter']
MODELS=['V1','Recovery4','Original6','Multiband4','RF_fit_robust','rbf_pool4','GB_final_pool','Depth4_cal2','Hybrid_cal2','ITU_argmax','D2_omit_repeat2_group2']
FS=22050; SOS=butter(4,[80,1500],btype='bandpass',fs=FS,output='sos')
H={}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check(p,expected=None):
    p=Path(p).resolve();z=sha(p);req(expected is None or z==expected,'Hash mismatch: '+str(p));req(p not in H or H[p]==z,'Input changed: '+str(p));H[p]=z;return p

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def archive(folder,files):
    done=read(check(folder/'completed.json'));p=check(folder/('evaluation_protocol.json' if folder==OLD else 'protocol.json'),done['protocol_sha256']);req(folder not in PROTOCOLS or sha(p)==PROTOCOLS[folder],'Unexpected protocol');
    for n in files:check(folder/n,done['outputs_sha256'][n])
    return read(p)

def aligned(d,ids):
    req(d.filename.is_unique and len(ids)==len(set(ids)) and set(d.filename)==set(ids),'Filename mismatch');return d.set_index('filename').loc[ids].reset_index()

def npz(p,ids,additional=False):
    with np.load(p,allow_pickle=False) as z:
        names=z['filename'].tolist();req(len(names)==len(set(names)) and set(names)==set(ids),'Archive row mismatch '+str(p));ix=pd.Index(names).get_indexer(ids)
        if additional:
            keys=['additional::'+a+'::'+b for a,b in zip(z['family'].tolist(),z['feature'].tolist())];A=z['scores'];req(A.shape==(len(ids),len(keys)) and len(keys)==len(set(keys)),'Additional feature schema');d=pd.DataFrame(A[ix],columns=keys)
        else:
            d=pd.DataFrame({k:z[k][ix] for k in z.files if k!='filename'})
    req(np.isfinite(d.to_numpy(float)).all(),'Nonfinite archive '+str(p));return d

def auc(pos,neg):
    pos=np.asarray(pos);neg=np.asarray(neg);req(len(pos)>0 and len(neg)>0,'Empty population');n=len(pos);r=rankdata(np.r_[pos,neg]);return float((r[:n].sum()-n*(n+1)/2)/(n*len(neg)))

def db(p):return 10*np.log10(np.maximum(p,1e-30))

def physical(x):
    req(x.shape==(FS,) and np.isfinite(x).all(),'Invalid waveform');f,p=welch(x,fs=FS,window='hann',nperseg=2048,noverlap=1536,detrend=False,scaling='density');s=p.sum();den=max(s,1e-30)
    q={'rms_dbfs':max(-120,float(db(np.mean(x*x)))),'peak_abs':float(np.max(np.abs(x))), 'centroid_hz':float(np.dot(f,p)/den),'flatness':float(np.exp(np.mean(np.log(np.maximum(p,1e-30))))/max(np.mean(p),1e-30)) if s>0 else 0.}
    for lo,hi in [(0,80),(80,500),(500,1500),(1500,3000),(3000,5500),(5500,6500),(6500,11026)]:
        q[f'fraction_{lo}_{hi}']=float(p[(f>=lo)&(f<hi)].sum()/den)
    _,_,S=spectrogram(x,fs=FS,window='hann',nperseg=1024,noverlap=768,detrend=False,scaling='density');a=db(S.sum(0)*(FS/1024));q['frame_power_p90_p10_db']=float(np.percentile(a,90)-np.percentile(a,10))
    xf=sosfiltfilt(SOS,x);strength=[];freq=[]
    for i in range(0,FS-2048+1,512):
        v=xf[i:i+2048].copy();v-=v.mean();L=len(v);lags=np.arange(276);c=correlate(v,v,method='fft')[L-1:L+275];e=np.r_[0,np.cumsum(v*v)];d=np.sqrt(np.maximum(e[L-lags]*(e[L]-e[lags]),0));r=np.divide(c,d,out=np.zeros_like(c),where=d>1e-20);pk=find_peaks(r)[0];pk=pk[(pk>=63)&(pk<=275)&(r[pk]>0)];k=pk[np.argmax(r[pk])] if len(pk) else 0;strength.append(float(np.clip(r[k],0,1)) if k else 0.);freq.append(FS/k if k and r[k]>=.5 else np.nan)
    q['acf_median']=float(np.median(strength));q['acf_persistence_05']=float(np.mean(np.asarray(strength)>=.5));q['acf_peak_frequency_hz']=float(np.nanmedian(freq)) if np.isfinite(freq).any() else 0.;q['acf_frequency_valid_fraction']=float(np.isfinite(freq).mean());return q

def audio(row):
    p=(ROOT/row.audio_path).resolve();base=(ROOT/'data').resolve();req(p.is_relative_to(base),'Unsafe audio path');b=p.read_bytes();req(hashlib.sha256(b).hexdigest()==row.audio_hash,'Audio hash mismatch '+str(p));fs,x=wavfile.read(io.BytesIO(b));req(fs==FS and x.dtype==np.int16 and x.shape==(FS,),'Unexpected WAV '+str(p));return x.astype(float)/32768

def feature_report(X,pop,groups):
    rows=[];stats=[]
    for k in X:
        a=X[k].to_numpy(float);z={p:a[pop==p] for p in POPS};i=auc(z[POPS[0]],z[POPS[1]]);sign=1 if i>=.5 else -1
        # Direction chosen on ITU only, not optimized on external data.
        e=auc(sign*z[POPS[2]],sign*z[POPS[3]]);h=auc(sign*z[POPS[2]],sign*z[POPS[4]])
        rows.append(dict(feature=k,ITU_direction=sign,ITU_auc=max(i,1-i),external_auc=e,external_vs_helicopter_auc=h,auc_change=e-max(i,1-i),drone_domain_auc=auc(z[POPS[2]],z[POPS[0]]),background_domain_auc=auc(z[POPS[3]],z[POPS[1]])))
        for p in POPS:
            m=pop==p;v=z[p];med=pd.DataFrame({'x':a[m],'g':groups[m]}).groupby('g').x.median().to_numpy();t=np.quantile(v,[.1,.5,.9]);u=np.quantile(med,[.1,.5,.9]);stats.append(dict(feature=k,population=p,n=len(v),groups=len(med),p10=t[0],median=t[1],p90=t[2],group_median_p10=u[0],group_median_median=u[1],group_median_p90=u[2]))
    return pd.DataFrame(rows),pd.DataFrame(stats)

def roc_low(pos,neg,limit=.05):
    # Descriptive attainable envelope at an observed threshold, not a deployment threshold.
    a=np.r_[pos,neg];y=np.r_[np.ones(len(pos),bool),np.zeros(len(neg),bool)];order=np.argsort(-a,kind='stable');a=a[order];y=y[order];ends=np.r_[np.flatnonzero(a[1:]!=a[:-1]),len(a)-1];t=np.r_[0,np.cumsum(y)[ends]/len(pos)];f=np.r_[0,np.cumsum(~y)[ends]/len(neg)];return float(t[f<=limit+1e-12].max())

def dsp_components(F,cfg,S,pop):
    m={}
    for key,c in cfg['base'].items():
        if 'features' in c:
            x=(F[c['features']].to_numpy(float)-np.asarray(c['center']))/np.asarray(c['scale']);w=np.asarray(c['weights_or_offset']);fam=c['family']
            if fam=='AH OR':v=x.max(1)
            elif fam=='AH AND':v=x.min(1)
            elif fam=='AHT hybrid':v=np.maximum(x[:,:2]@w[:2],x[:,2]+w[2])
            else:v=x@w
        else:v=F[key].to_numpy(float)
        m[key]=(v-c['threshold'])/c['margin_scale']
    M=pd.DataFrame(m);gate=np.minimum(M.Temporal,M.mid_relative_above500_all)
    np.testing.assert_allclose(M.Overall,S.V1,rtol=1e-10,atol=1e-8)
    np.testing.assert_allclose(np.maximum(M.Overall,gate),S.Recovery4,rtol=1e-10,atol=1e-8)
    req(np.array_equal(M.Overall>0,S.V1>0) and np.array_equal(np.maximum(M.Overall,gate)>0,S.Recovery4>0),'DSP component decision parity')
    M['Recovery_gate']=gate;rows=[]
    for key in M:
        for p in POPS:
            z=M.loc[pop==p,key].to_numpy();rows.append(dict(component=key,population=p,median=np.median(z),positive_rate=(z>0).mean()))
    return M,pd.DataFrame(rows)

def score_report(S,pop):
    rows=[]
    for k in S:
        a=S[k].to_numpy(float);z=[a[pop==p] for p in POPS];rows.append(dict(model=k,ITU_auc=auc(z[0],z[1]),external_auc=auc(z[2],z[3]),external_vs_helicopter_auc=auc(z[2],z[4]),external_all_negative_auc=auc(z[2],np.r_[z[3],z[4]]),ITU_PD_at_PFA5_descriptive=roc_low(z[0],z[1]),external_PD_at_PFA5_descriptive=roc_low(z[2],z[3]),external_PD_at_helicopter_PFA5_descriptive=roc_low(z[2],z[4]),frozen_external_PD=(z[2]>0).mean(),frozen_external_PFA=(z[3]>0).mean(),frozen_helicopter_PFA=(z[4]>0).mean(),ITU_BG_median=np.median(z[1]),external_BG_median=np.median(z[3]),ITU_drone_median=np.median(z[0]),external_drone_median=np.median(z[2])))
    return pd.DataFrame(rows)

def boxpanels(X,pop,keys,path,title,zero=False):
    keys=list(keys);n=len(keys);fig,ax=plt.subplots((n+2)//3,3,figsize=(15,3.8*((n+2)//3)),squeeze=False,layout='constrained');colors=['#346ca5','#9bb9d8','#c46b24','#e7b580','#8b65a8']
    for a,k in zip(ax.ravel(),keys):
        b=a.boxplot([X.loc[pop==p,k] for p in POPS],showfliers=False,patch_artist=True);[p.set_facecolor(c) for p,c in zip(b['boxes'],colors)];a.set_xticks(range(1,6),['ITU D','ITU BG','Ext D','Ext BG','Ext H'],rotation=20);a.set_title(k if len(k)<55 else k[:52]+'...',fontsize=9);a.grid(axis='y',alpha=.2)
        if zero:a.axhline(0,color='k',ls='--',lw=1)
    for a in ax.ravel()[n:]:a.axis('off')
    fig.suptitle(title);fig.savefig(path,dpi=140);plt.close(fig)

def gallery(meta,S,D,out):
    e=meta.domain.eq('External').to_numpy();l=meta.label.to_numpy();r=D.Recovery4.to_numpy(bool);rf=D.RF_fit_robust.to_numpy(bool);c=D.Depth4_cal2.to_numpy(bool);items=[]
    conditions=[('BG: DSP FP, RF correct',e&(l=='background')&r&~rf),('Helicopter: DSP FP, RF correct',e&(l=='helicopter')&r&~rf),('Drone: DSP hit, RF miss',e&(l=='drone')&r&~rf),('Drone: DSP and CNN miss',e&(l=='drone')&~r&~c),('Drone: DSP and RF hit',e&(l=='drone')&r&rf),('BG: DSP correct',e&(l=='background')&~r)]
    for name,m in conditions:
        idx=np.flatnonzero(m)
        if not len(idx):continue
        med=np.median(S.Recovery4.iloc[idx]);idx=sorted(idx,key=lambda j:(abs(S.Recovery4.iloc[j]-med),meta.filename.iloc[j]));used=set()
        for j in idx:
            g=meta.group.iloc[j]
            if g in used:continue
            used.add(g);items.append((name,j))
            if len(used)==2:break
    rows=[];fig,ax=plt.subplots((len(items)+1)//2,2,figsize=(13,2.9*((len(items)+1)//2)),squeeze=False,layout='constrained')
    for a,(name,j) in zip(ax.ravel(),items):
        row=meta.iloc[j];x=audio(row);f,t,P=spectrogram(x,fs=FS,window='hann',nperseg=2048,noverlap=1792,detrend=False,scaling='density');im=a.pcolormesh(t,f,db(P),vmin=-120,vmax=-35,shading='auto');a.set(ylim=(0,8000),xlabel='Time [s]',ylabel='Hz',title=name+' | '+Path(row.filename).name);fig.colorbar(im,ax=a,label='dBFS/Hz');rows.append(dict(category=name,filename=row.filename,group=row.group,audio_path=row.audio_path,Recovery4_margin=S.Recovery4.iloc[j],RF_fit_robust_margin=S.RF_fit_robust.iloc[j],Depth4_margin=S.Depth4_cal2.iloc[j]))
    for a in ax.ravel()[len(items):]:a.axis('off')
    fig.suptitle('Illustrative error cases — fixed PSD scale; not random or representative estimates');fig.savefig(out/'05_error_spectrograms.png',dpi=140);plt.close(fig);pd.DataFrame(rows).to_csv(out/'listening_cases.csv',index=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    req(not OUT.exists(),'Output already exists; preserve diagnostic archive');check(Path(__file__));ip=archive(IN,['test_decisions.csv','test_scores.npz','additional_features.npz','audio_sha256.json']);ep=archive(EX,['external_decisions.csv','external_scores.npz','handcrafted_features.npz','additional_features.npz']);op=archive(OLD,['test_features.csv']);
    req(ip['families']==ep['families'] and len(ip['families'])==35,'Model inventory mismatch');names=list(ip['families']);i=pd.read_csv(IN/'test_decisions.csv');e=pd.read_csv(EX/'external_decisions.csv');manifest=pd.read_csv(check(DATA/'manifest.csv',MANIFEST));m=aligned(manifest,e.filename.tolist());req(m[['filename','label','group','sha256']].equals(e[['filename','label','group','sha256']]),'External manifest mismatch');req(len(i)==824 and len(e)==890 and i.group.nunique()==13 and e.group.nunique()==89,'Inventory mismatch');req(i.label.value_counts().to_dict()=={'drone':674,'background':150} and e.label.value_counts().to_dict()=={'drone':300,'background':290,'helicopter':300},'Class counts');
    old=aligned(pd.read_csv(OLD/'test_features.csv'),i.filename.tolist());req(old[['filename','label','group','partition']].equals(i[['filename','label','group','partition']]),'Internal feature metadata mismatch');fi=npz(IN/'additional_features.npz',i.filename.tolist(),True);fe=npz(EX/'additional_features.npz',e.filename.tolist(),True);he=npz(EX/'handcrafted_features.npz',e.filename.tolist());common=sorted(set(old.columns)&set(he.columns));req(len(common)>0 and set(fi)==set(fe),'Feature inventory mismatch');F=pd.concat([pd.concat([old[common],fi],axis=1),pd.concat([he[common],fe[fi.columns]],axis=1)],ignore_index=True);req(F.columns.is_unique and np.isfinite(F.to_numpy(float)).all(),'Nonfinite features');
    si=npz(IN/'test_scores.npz',i.filename.tolist());se=npz(EX/'external_scores.npz',e.filename.tolist());req(set(si)==set(se) and set(si)<=set(names),'Score inventory mismatch');S=pd.concat([si,se[si.columns]],ignore_index=True);D=pd.concat([i[names],e[names]],ignore_index=True);req(D.isin([True,False,0,1]).all().all(),'Nonbinary decisions');D=D.astype(bool);req(all(np.array_equal(S[k]>0,D[k]) for k in S),'Frozen margin/decision mismatch');
    hashes=read(IN/'audio_sha256.json');req(set(hashes)==set(i.filename),'Internal audio inventory mismatch');meta=pd.concat([i[['filename','label','group']].assign(domain='ITU',audio_path=['data/itu/'+n for n in i.filename],audio_hash=i.filename.map(hashes)),e[['filename','label','group']].assign(domain='External',audio_path=['data/external/svanstrom/prepared_v1/'+n for n in e.filename],audio_hash=e.sha256)],ignore_index=True);pop=(meta.domain+' '+meta.label).to_numpy();groups=(meta.domain+'::'+meta.group).to_numpy();print(f'Archived hashes, metadata, feature/score alignment and frozen decisions: PASS ({len(common)} shared handcrafted features, {len(fi.columns)} additional features)',flush=True)
    P=[]
    for j,row in enumerate(meta.itertuples(index=False),1):
        P.append(physical(audio(row)))
        if j%200==0 or j==len(meta):print(f'Common raw waveform diagnostics {j}/{len(meta)}',flush=True)
    M,components=dsp_components(F,op['dsp_config'],S,pop);print('Frozen DSP component score and decision parity: PASS',flush=True)
    P=pd.DataFrame(P);F=pd.concat([F,P.add_prefix('physical::')],axis=1);R,T=feature_report(F,pop,groups);Q=score_report(S,pop);OUT.mkdir();meta.assign(**P).to_csv(OUT/'physical_features.csv',index=False);R.to_csv(OUT/'feature_transfer.csv',index=False);T.to_csv(OUT/'feature_population_quantiles.csv',index=False);Q.to_csv(OUT/'score_transfer.csv',index=False);components.to_csv(OUT/'dsp_component_rates.csv',index=False);boxpanels(M,pop,['ACF','Harmonic','Temporal','Overall','mid_relative_above500_all','Recovery_gate'],OUT/'06_dsp_components.png','Original frozen DSP component margins',True);
    boxpanels(P,pop,['rms_dbfs','centroid_hz','flatness','fraction_80_500','fraction_500_1500','fraction_1500_3000','fraction_5500_6500','frame_power_p90_p10_db','acf_median','acf_persistence_05','acf_peak_frequency_hz','acf_frequency_valid_fraction'],OUT/'01_physical.png','Common waveform diagnostics — ACF frequency 0 means no reliable peak');boxpanels(S,pop,MODELS[:9],OUT/'02_frozen_margins.png','Frozen model score margins — zero is the unchanged decision boundary',True)
    fig,ax=plt.subplots(1,2,figsize=(13,6),layout='constrained');ax[0].scatter(R.ITU_auc,R.external_auc,s=14,alpha=.5);ax[0].plot([.5,1],[.5,1],ls='--',color='gray');ax[0].set(xlabel='ITU AUC (oriented)',ylabel='External drone vs BG AUC',title='Feature transfer');ax[1].scatter(R.external_auc,R.external_vs_helicopter_auc,s=14,alpha=.5);ax[1].axhline(.5,ls='--',color='gray');ax[1].set(xlabel='External drone vs BG AUC',ylabel='External drone vs helicopter AUC',title='Drone specificity');fig.savefig(OUT/'03_feature_transfer.png',dpi=140);plt.close(fig)
    k=Q.set_index('model').loc[MODELS];fig,ax=plt.subplots(1,2,figsize=(15,7),layout='constrained');k[['ITU_auc','external_auc','external_vs_helicopter_auc']].plot.barh(ax=ax[0]);ax[0].set(xlim=(0,1),title='Score ranking',xlabel='AUC');k[['frozen_external_PD','external_PD_at_PFA5_descriptive','external_PD_at_helicopter_PFA5_descriptive']].plot.barh(ax=ax[1]);ax[1].set(xlim=(0,1),title='Descriptive ROC envelope (NOT calibrated thresholds)',xlabel='PD');fig.savefig(OUT/'04_ranking_vs_threshold.png',dpi=140);plt.close(fig)
    gallery(meta,S,D,OUT)
    for p,z in H.items():req(sha(p)==z,'Input changed '+str(p))
    (OUT/'provenance.json').write_text(json.dumps(dict(scope='post-hoc external development diagnostics; no refit or threshold selection',inputs={str(p.relative_to(ROOT)):z for p,z in H.items()},outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}),indent=2));
    print('\nFROZEN DSP COMPONENT POSITIVE RATES\n'+components.pivot(index='component',columns='population',values='positive_rate')[POPS].round(4).to_string());print('\nPHYSICAL FEATURE MEDIANS\n'+T[T.feature.str.startswith('physical::')].pivot(index='feature',columns='population',values='median')[POPS].round(4).to_string());print('\nTOP TRANSFERRED FEATURES (ITU direction; exploratory ranking)\n'+R.sort_values('external_auc',ascending=False).head(20).round(4).to_string(index=False));print('\nTOP DRONE VS HELICOPTER FEATURES (ITU direction; exploratory ranking)\n'+R.sort_values('external_vs_helicopter_auc',ascending=False).head(15).round(4).to_string(index=False));print('\nFROZEN SCORE DIAGNOSTICS (ROC envelope is descriptive only)\n'+Q.round(4).to_string(index=False));print('\nLISTENING CASES\n'+pd.read_csv(OUT/'listening_cases.csv').to_string(index=False));print(f'\nSaved {OUT}; original archives unchanged. No model changes.');
    if not a.no_show:
        for p in sorted(OUT.glob('*.png')):
            f,ax=plt.subplots(figsize=(14,8));ax.imshow(plt.imread(p));ax.axis('off');f.tight_layout()
        plt.show()

def selftest():
    req(auc([2,3],[0,1])==1 and auc([1],[1])==.5 and roc_low([2,3],[0,1])==1 and roc_low([1],[1])==0,'ROC math/ties');x=.2*np.sin(2*np.pi*200*np.arange(FS)/FS);p=physical(x);req(abs(p['rms_dbfs']-20*np.log10(.2/np.sqrt(2)))<1e-8 and p['fraction_80_500']>.99 and p['acf_median']>.95 and abs(p['acf_peak_frequency_hz']-200)<3,'Physical check');req(np.isfinite(list(physical(np.zeros(FS)).values())).all(),'Silence');pop=np.repeat(POPS,4);g=np.arange(20).astype(str);X=pd.DataFrame({'test':np.repeat([1,3,1,3,2],4)});r,t=feature_report(X,pop,g);req(r.ITU_direction.iloc[0]==-1 and r.external_auc.iloc[0]==1 and len(t)==5,'Feature direction');print('Diagnostic checks (RMS, bands, ACF, silence, AUC, ROC ties, ITU orientation): PASS',flush=True)

if __name__=='__main__':main()
