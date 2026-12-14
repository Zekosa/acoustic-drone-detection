"""Frozen receiver gain stress test: ITU test + Svanstrom mono, all 35 policies.
Pure floating-point gain, separate hard-saturation arm; quantify rounding only.
No training, threshold changes, fitted normalization, channel selection or new data.
Run from the existing repository. --resume continues a matching interrupted run.
"""
import argparse
import io
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
import evaluate_receiver_sensitivity as receiver
import evaluate_external_svanstrom as base
from evaluate_all_frozen_test import require, add, verify, sha, read, write, strict_bool, metric

ROOT=receiver.ROOT
OUT=ROOT/'results/receiver_gain_sensitivity'
GAINS=[0,-12,-6,6,12]
DOMAINS=['ITU','Svanstrom']
HIGHLIGHT=['V1','Recovery4','Original6','Multiband4','linear_6','rbf_pool4','RF_fit_robust','GB_final_pool','Depth4_cal2','Hybrid_cal2','ITU_argmax']
SCALE=32768.0


def transform(pcm,gain):
    """Float PCM-count units. Never wrap, normalize, or quantize the pure arm."""
    x=np.asarray(pcm,dtype=np.float64)*10**(gain/20)
    saturated=np.clip(x,-32768.,32767.)
    rounded=np.rint(saturated)
    return x,saturated,rounded


def power_db(p):
    return 10*np.log10(np.maximum(p,1e-30))


def physical(x):
    """Simple common physical diagnostics; exact frozen features recorded separately."""
    f,p=receiver.psd(x,22050)
    total=receiver.band(f,p,0,11026)
    hi=receiver.band(f,p,4500,6500)
    mid=receiver.band(f,p,500,1500)
    acf=receiver.acf_signature(x,22050)
    return {'rms_dbfs':float(power_db(np.mean(x*x))),
            'absolute_4500_6500_db':float(power_db(hi)),
            'relative_500_1500':mid/max(total,1e-30),
            'relative_4500_6500':hi/max(total,1e-30),
            'normalized_acf_peak_170_350':float(acf.max()),
            'spectral_flatness':float(np.exp(np.mean(np.log(np.maximum(p,1e-30))))/max(p.mean(),1e-30))}


class ExtractionRecorder:
    """Transparent, local proxy. The original frozen extraction code is unmodified."""
    def __init__(self,source):
        self.source=source;self.raw=[];self.prep=[]
    def __getattr__(self,key):return getattr(self.source,key)
    def extract(self,x,plan):
        raw,prep=self.source.extract(x,plan)
        self.raw.append(raw.copy());self.prep.append(prep.copy())
        return raw,prep


def infer(ctx,v,pcm):
    require(len(v)==len(pcm)>0 and pcm.shape[1:]==(22050,), 'Bad inference input')
    require(np.isfinite(pcm).all(),'Nonfinite input')
    proxy=ExtractionRecorder(ctx['ex'])
    local=dict(ctx,ex=proxy)
    d,s=receiver.run_channel(local,v,pcm)
    require(len(proxy.raw)==len(v)==len(proxy.prep),'Feature capture length mismatch')
    raw=pd.DataFrame(proxy.raw);prep=pd.DataFrame(proxy.prep)
    require(raw.columns.is_unique and prep.columns.is_unique,'Feature names repeated')
    margins,dd=ctx['ev'].predict_all(ctx['cfg'],{n:raw[n].to_numpy() for n in raw},{n:prep[n].to_numpy() for n in prep})
    for n,p in dd.items():require(np.array_equal(p,d[n]),'DSP reconstruction mismatch '+n)
    margins['Recovery_gate']=np.minimum(margins['Temporal'],margins['mid_relative_above500_all'])
    require(np.array_equal(margins['Overall']>0,d['V1']),'V1 parity')
    require(np.array_equal(np.maximum(margins['Overall'],margins['Recovery_gate'])>0,d['Recovery4']),'Recovery parity')
    phy=pd.DataFrame([physical(x.astype(float)/SCALE) for x in pcm])
    F=pd.concat([raw.add_prefix('raw::'),prep.add_prefix('prep::'),pd.DataFrame(margins).add_prefix('margin::'),phy.add_prefix('physical::')],axis=1)
    require(F.columns.is_unique and np.isfinite(F.to_numpy()).all(),'Invalid captured features')
    return d,s,F


def load_itu(ctx):
    h=ctx['h'];folder=base.INTERNAL;done=read(folder/'completed.json')
    require(done['protocol_sha256']==base.INTERNAL_PROTOCOL and done['clips']==824,'Wrong ITU benchmark')
    for n in ['test_decisions.csv','test_scores.npz','audio_sha256.json']:add(h,folder/n,done['outputs_sha256'][n])
    q=pd.read_csv(folder/'test_decisions.csv');v=ctx['ex'].manifest()
    v=v.loc[v.partition.eq('test'),['filename','label','group','partition']].sort_values('filename').reset_index(drop=True)
    require(len(v)==824 and v.group.nunique()==13 and v.label.value_counts().to_dict()=={'drone':674,'background':150},'ITU inventory')
    require(q.filename.is_unique and set(q.filename)==set(v.filename),'ITU archived IDs')
    q=q.set_index('filename').loc[v.filename].reset_index();require(q[v.columns].equals(v),'ITU archive metadata')
    dec={n:strict_bool(q[n]) for n in ctx['families']}
    with np.load(folder/'test_scores.npz',allow_pickle=False) as z:
        ids=z['filename'];require(len(np.unique(ids))==len(v) and set(ids)==set(v.filename),'ITU score IDs');ix=pd.Index(ids).get_indexer(v.filename);scores={n:z[n][ix] for n in z.files if n!='filename'}
    hashes=read(folder/'audio_sha256.json');proto=read(folder/'protocol.json');checks=ctx['ex'].base.load_checksums()
    require(set(hashes)==set(v.filename) and hashes==proto['test_audio_expected_sha256'],'ITU audio provenance')
    pcms=[]
    for n in v.filename:
        require(hashes[n]==checks[n],'ITU original checksum mismatch');p=(ROOT/'data/itu'/n).resolve();require(p.is_relative_to((ROOT/'data/itu').resolve()),'Unsafe ITU path');add(h,p,hashes[n]);x,ah=ctx['hy'].audio(n,checks);require(ah==hashes[n],'ITU waveform checksum');pcms.append(x)
    require(all(np.array_equal(s>0,dec[n]) for n,s in scores.items()),'ITU archived score parity')
    return v,np.stack(pcms),dec,scores


def load_external(ctx):
    v=base.audit_external(ctx['h']);d,s=receiver.archive(ctx,v)
    return v,np.stack([base.audio(n,z) for n,z in zip(v.filename,v.sha256)]),d,s


def save_arm(path,v,d,s,F):
    require(set(d)>=set(s) and len(F)==len(v),'Invalid result inventory')
    require(all(np.array_equal(s[n]>0,d[n]) for n in s),'Margin/decision parity')
    p=path.with_suffix('.tmp.npz');np.savez_compressed(p,filename=v.filename.to_numpy(str),feature_names=F.columns.to_numpy(str),features=F.to_numpy(float),**{'d::'+n:z for n,z in d.items()},**{'s::'+n:z for n,z in s.items()});p.replace(path)
    write(path.with_suffix('.json'),{'sha256':sha(path),'clips':len(v)})


def load_arm(path,v):
    require(path.with_suffix('.json').is_file(),'Missing completed arm marker '+str(path));m=read(path.with_suffix('.json'));require(sha(path)==m['sha256'] and m['clips']==len(v),'Arm hash mismatch')
    with np.load(path,allow_pickle=False) as z:
        require(np.array_equal(z['filename'],v.filename.to_numpy(str)),'Arm ID mismatch')
        d={n[3:]:z[n] for n in z.files if n.startswith('d::')};s={n[3:]:z[n] for n in z.files if n.startswith('s::')};F=pd.DataFrame(z['features'],columns=z['feature_names'])
    require(all(np.array_equal(s[n]>0,d[n]) for n in s),'Stored margin mismatch')
    return d,s,F


def arm(ctx,v,x,path,resume):
    if resume and path.with_suffix('.json').exists():
        print('Reusing verified arm:',path.name,flush=True);return load_arm(path,v)
    d,s,F=infer(ctx,v,x);save_arm(path,v,d,s,F);return d,s,F


def saturation_arm(ctx,v,pure,sat,result,path,resume):
    if resume and path.with_suffix('.json').exists():return load_arm(path,v)
    d,s,F=result;mask=np.any(pure!=sat,axis=1);idx=np.flatnonzero(mask)
    d={n:z.copy() for n,z in d.items()};s={n:z.copy() for n,z in s.items()};F=F.copy()
    if len(idx):
        print(f'Saturation-only inference: {len(idx)}/{len(v)} clips affected',flush=True)
        a,b,C=infer(ctx,v.iloc[idx].reset_index(drop=True),sat[idx]);require(set(a)==set(d) and set(b)==set(s) and set(C)==set(F),'Saturation inventory mismatch')
        for n in d:d[n][idx]=a[n]
        for n in s:s[n][idx]=b[n]
        F.iloc[idx]=C[F.columns].to_numpy()
    save_arm(path,v,d,s,F);return d,s,F


def paired(v,p,q,cl,draws=2000):
    lab=v.label.to_numpy();g=v.group.to_numpy();ix=lab==cl;ids=np.unique(g[ix]);rows=[np.flatnonzero(ix&(g==k)) for k in ids];size=np.array([len(r) for r in rows]);diff=np.array([q[r].sum()-p[r].sum() for r in rows]);rng=np.random.default_rng(42);draw=rng.integers(len(rows),size=(draws,len(rows)));z=diff[draw].sum(1)/size[draw].sum(1)
    return dict(label=cl,clips=int(ix.sum()),groups=len(rows),baseline_rate=float(p[ix].mean()),rate=float(q[ix].mean()),delta_rate=float(q[ix].mean()-p[ix].mean()),changed_to_positive=int((ix&~p&q).sum()),changed_to_negative=int((ix&p&~q).sum()),flip_rate=float((p[ix]!=q[ix]).mean()),delta_lower=float(np.quantile(z,.025)),delta_upper=float(np.quantile(z,.975)))


def summarize(domain,v,gain,mode,result,ref,reference_name,ctx):
    d,s,F=result;d0,s0,F0=ref;lab=v.label.to_numpy();groups=v.group.to_numpy();y=lab=='drone';bg=lab=='background';he=lab=='helicopter';ab=~he
    rows=[];changes=[];fs=[];ss=[];gr=[]
    common=dict(domain=domain,gain_db=gain,mode=mode,reference=reference_name)
    for n,p in d.items():
        m=metric(y[ab],p[ab],groups[ab]);allm=metric(y,p,groups);r=dict(**common,model=n,family=ctx['families'][n],**m,BA_all_negative=allm['BA'],PFA_all_negative=allm['PFA'],PFA_helicopter=float(p[he].mean()) if he.any() else np.nan,AUC=ctx['ev'].auc(y[ab],s[n][ab]) if n in s else np.nan,AUC_all_negative=ctx['ev'].auc(y,s[n]) if n in s else np.nan,decision_flip_rate=float((p!=d0[n]).mean()))
        rows.append(r)
        for cl in np.unique(lab):
            changes.append(dict(**common,model=n,**paired(v,d0[n],p,cl)))
            if n in s:
                z=s[n][lab==cl]-s0[n][lab==cl];ss.append(dict(**common,model=n,label=cl,median_delta=float(np.median(z)),median_abs_delta=float(np.median(abs(z))),p90_abs_delta=float(np.quantile(abs(z),.9))))
        for k in np.unique(groups):
            ix=groups==k;gr.append(dict(**common,model=n,group=k,label=lab[ix][0],clips=int(ix.sum()),positive=int(p[ix].sum()),rate=float(p[ix].mean())))
    for n in F:
        for cl in np.unique(lab):
            ix=lab==cl;z=F[n].to_numpy()[ix]-F0[n].to_numpy()[ix];fs.append(dict(**common,feature=n,label=cl,median=float(np.median(F[n].to_numpy()[ix])),median_delta=float(np.median(z)),median_abs_delta=float(np.median(abs(z))),p90_abs_delta=float(np.quantile(abs(z),.9))))
    return rows,changes,fs,ss,gr


def signal_rows(domain,v,gain,pure,sat,rounded):
    # Saturation and rounding are measured separately in original full-scale units.
    mask=pure!=sat;rows=[]
    for i,r in enumerate(v.itertuples(index=False)):
        a=pure[i]/SCALE;b=sat[i]/SCALE;c=rounded[i]/SCALE
        rows.append(dict(domain=domain,filename=r.filename,label=r.label,group=r.group,gain_db=gain,overrange_samples=int(mask[i].sum()),overrange_fraction=float(mask[i].mean()),pure_rms_dbfs=float(power_db(np.mean(a*a))),saturated_rms_dbfs=float(power_db(np.mean(b*b))),saturation_error_relative_db=float(power_db(np.mean((a-b)**2))-power_db(np.mean(a*a))),rounding_error_relative_db=float(power_db(np.mean((b-c)**2))-power_db(np.mean(b*b))),rounding_rms_dbfs=float(power_db(np.mean((b-c)**2)))))
    return rows


def plots(m,ch,f,sg,out):
    pure=m[m['mode']=='pure'];fig,ax=plt.subplots(2,3,figsize=(17,9),layout='constrained')
    for i,domain in enumerate(DOMAINS):
        for j,(col,title) in enumerate([('PD','Detection'),('PFA','Ordinary BG false alarms'),('PFA_helicopter' if i else 'BA','Helicopter false alarms' if i else 'Balanced accuracy')]):
            a=ax[i,j];q=pure[pure.domain==domain]
            for n in HIGHLIGHT:
                z=q[q.model==n].sort_values('gain_db');a.plot(z.gain_db,100*z[col],marker='o',label=n)
            a.set(title=domain+' — '+title,xlabel='Digital gain [dB]',ylabel='%',ylim=(-2,102),xticks=sorted(GAINS));a.axvline(0,color='k',ls=':',alpha=.5);a.grid(alpha=.2)
    ax[0,2].legend(fontsize=7,loc='best');fig.savefig(out/'01_gain_operating_points.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for i,domain in enumerate(DOMAINS):
        q=pure[pure.domain==domain]
        for n in HIGHLIGHT:
            z=q[q.model==n].sort_values('gain_db');ax[i,0].plot(z.gain_db,100*z.decision_flip_rate,marker='o',label=n);ax[i,1].plot(z.gain_db,z.AUC,marker='o',label=n)
        ax[i,0].set(title=domain+' — decision changes vs 0 dB',ylabel='Flips [%]');ax[i,1].set(title=domain+' — drone vs BG ranking',ylabel='AUC',ylim=(0,1.02))
        for a in ax[i]:a.set(xlabel='Digital gain [dB]',xticks=sorted(GAINS));a.grid(alpha=.2)
    ax[0,1].legend(fontsize=7);fig.savefig(out/'02_gain_decision_stability.png',dpi=150);plt.close(fig)
    keys=['physical::rms_dbfs','physical::absolute_4500_6500_db','physical::relative_500_1500','physical::normalized_acf_peak_170_350','margin::Harmonic','margin::Temporal','margin::ACF','margin::Overall','margin::Recovery_gate']
    fig,ax=plt.subplots(3,3,figsize=(15,11),layout='constrained');q=f[f['mode']=='pure']
    for a,key in zip(ax.flat,keys):
        for (domain,label),z in q[q.feature==key].groupby(['domain','label']):
            z=z.sort_values('gain_db');a.plot(z.gain_db,z.median_delta,marker='o',label=domain+' '+label)
        a.set(title=key,xlabel='Gain [dB]',ylabel='Median change vs 0 dB (feature units)',xticks=sorted(GAINS));a.grid(alpha=.2);a.axhline(0,color='k',lw=.5)
    ax[0,0].legend(fontsize=7);fig.savefig(out/'03_feature_gain_response.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(15,6),layout='constrained')
    for (domain,label),z in sg.groupby(['domain','label']):
        q=z.groupby('gain_db').overrange_samples.apply(lambda x:100*(x>0).mean());ax[0].plot(q.index,q,marker='o',label=domain+' '+label)
    ax[0].set(title='Clips exceeding PCM16 range in pure arm',xlabel='Gain [dB]',ylabel='Affected clips [%]');ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
    z=m[m['mode']=='saturated'];
    for (domain,n),q in z[z.model.isin(['V1','Recovery4','RF_fit_robust','Depth4_cal2','Hybrid_cal2'])].groupby(['domain','model']):
        ax[1].plot(q.gain_db,100*q.decision_flip_rate,marker='o',label=domain+' '+n)
    ax[1].set(title='Additional decision flips from saturation only',xlabel='Gain [dB]',ylabel='Flips vs pure gain [%]');ax[1].legend(fontsize=7);ax[1].grid(alpha=.2);fig.savefig(out/'04_saturation_effect.png',dpi=150);plt.close(fig)


def selftest():
    t=np.arange(22050)/22050;x=np.rint(2000*np.sin(2*np.pi*250*t)).astype(np.int16)[None,:];a,b,c=transform(x,12);require(np.array_equal(a,b) and np.max(np.abs(b-c))<=.5,'Pure gain/rounding check');p=physical(x[0]/SCALE);q=physical(a[0]/SCALE);require(abs(q['rms_dbfs']-p['rms_dbfs']-12)<1e-9 and abs(q['absolute_4500_6500_db']-p['absolute_4500_6500_db']-12)<1e-6,'Absolute gain scaling');require(abs(q['relative_500_1500']-p['relative_500_1500'])<1e-10 and abs(q['normalized_acf_peak_170_350']-p['normalized_acf_peak_170_350'])<1e-10,'Gain invariant features')
    a,b,c=transform(np.array([[-32768,32767,0]],np.int16),6);require(a[0,0]<-32768 and a[0,1]>32767 and np.array_equal(b,[[-32768,32767,0]]) and np.array_equal(b,c),'Saturation without wrap');require(np.array_equal(transform(x,0)[0],x),'Zero gain')
    v=pd.DataFrame(dict(label=['drone']*3+['background']*3,group=['a']*3+['b']*3));p=np.array([1,0,0,0,0,1],bool);q=np.array([1,1,0,0,1,0],bool);r=paired(v,p,q,'background');require(r['changed_to_positive']==1 and r['changed_to_negative']==1 and r['delta_rate']==0 and abs(r['flip_rate']-2/3)<1e-12,'Paired rates');print('Gain checks (dB scaling, relative power, normalized ACF, clipping, rounding, 0 dB parity, paired changes): PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();selftest()
    if a.self_test:return
    require(a.threads>0,'Invalid threads');require(not OUT.exists() or a.resume,'Output exists; use --resume to preserve completed arms')
    t=time.perf_counter();ctx=receiver.load_context(a);h=ctx['h'];add(h,Path(__file__));add(h,Path(receiver.__file__));add(h,Path(base.__file__));data={'ITU':load_itu(ctx),'Svanstrom':load_external(ctx)};verify(h)
    proto=dict(scope='Exploratory receiver gain sensitivity; no fitting or calibration',gains_db=GAINS,domains={n:len(v) for n,(v,*_) in data.items()},families=ctx['families'],pure='floating-point PCM-count units, no clipping or requantization, original frontend scales unchanged',saturated='positive gains only; hard PCM16 range clamp without rounding; re-infer affected clips only',rounding='measured numerically, not separately inferred',baseline='fresh 0 dB inference must reproduce all archived decisions; no selection',threads=a.threads,bootstrap='paired recording groups within class; 2000 draws, descriptive',inputs_sha256={str(p.relative_to(ROOT)):z for p,z in h.items()})
    OUT.mkdir(parents=True,exist_ok=True);lock=OUT/'protocol.json'
    if lock.exists():require(a.resume and read(lock)==proto,'Resume protocol mismatch; preserve old output')
    else:write(lock,proto)
    lh=sha(lock);print('GAIN PROTOCOL SHA256:',lh,flush=True);print('Frozen models, archived baselines and all waveform hashes: PASS',flush=True)
    results=[[] for _ in range(5)];sig=[];parity=[]
    for domain,(v,pcm,ad,asc) in data.items():
        for g in GAINS:
            print(f'\n{domain} | pure gain {g:+d} dB | all 35 policies',flush=True);pure,sat,round_=transform(pcm,g);stem=f'{domain.lower()}_{g:+d}dB';cur=arm(ctx,v,pure,OUT/(stem+'_pure.npz'),a.resume)
            if g==0:
                require(set(cur[0])==set(ad) and set(cur[1])==set(asc),'Baseline inventory mismatch')
                for n,p in ad.items():require(np.array_equal(p,cur[0][n]),'0 dB archived decision mismatch: '+domain+' '+n)
                for n,z in asc.items():parity.append(dict(domain=domain,model=n,max_abs_score_delta=float(np.max(abs(z-cur[1][n])))))
                zero=cur;print(domain+' all 0 dB decisions reproduced exactly: PASS',flush=True)
            for dst,src in zip(results,summarize(domain,v,g,'pure',cur,zero,'0 dB',ctx)):dst.extend(src)
            sig.extend(signal_rows(domain,v,g,pure,sat,round_))
            if g>0:
                clipped=saturation_arm(ctx,v,pure,sat,cur,OUT/(stem+'_saturated.npz'),a.resume)
                for dst,src in zip(results,summarize(domain,v,g,'saturated',clipped,cur,'same gain pure',ctx)):dst.extend(src)
            verify(h);require(sha(lock)==lh,'Protocol changed')
    m,ch,f,s,gr=map(pd.DataFrame,results);sg=pd.DataFrame(sig);pd.DataFrame(parity).to_csv(OUT/'zero_db_score_parity.csv',index=False)
    for name,q in [('metrics',m),('paired_changes',ch),('feature_changes',f),('score_changes',s),('recording_rates',gr),('signal_distortion',sg)]:q.to_csv(OUT/(name+'.csv'),index=False)
    plots(m,ch,f,sg,OUT);verify(h);require(sha(lock)==lh,'Protocol changed');write(OUT/'completed.json',dict(protocol_sha256=lh,no_adaptation=True,outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='completed.json'}))
    cols=['domain','gain_db','model','PD','PFA','PFA_helicopter','BA','AUC','decision_flip_rate'];print('\nPURE GAIN (selected policies; all 35 in CSV)\n'+m[(m['mode']=='pure')&m.model.isin(HIGHLIGHT)][cols].round(4).to_string(index=False));print('\nSATURATION-ONLY (flips relative to pure gain)\n'+m[(m['mode']=='saturated')&m.model.isin(HIGHLIGHT)][cols].round(4).to_string(index=False));print('\nSIGNAL DISTORTION\n'+sg.groupby(['domain','gain_db','label']).agg(clips=('filename','size'),affected_clips=('overrange_samples',lambda z:int((z>0).sum())),median_rounding_rms_dbfs=('rounding_rms_dbfs','median'),max_overrange_fraction=('overrange_fraction','max')).round(6).to_string());print('\nFROZEN DSP COMPONENT AND PHYSICAL GAIN RESPONSES\n'+f[(f['mode']=='pure')&f.feature.isin(['margin::Harmonic','margin::ACF','margin::Temporal','margin::Overall','margin::Recovery_gate','physical::rms_dbfs','physical::relative_500_1500','physical::normalized_acf_peak_170_350'])].pivot_table(index=['domain','gain_db','label'],columns='feature',values='median_delta').round(5).to_string());print(f'\nSaved {OUT}; elapsed {time.perf_counter()-t:.1f}s. Frozen inputs unchanged.',flush=True)
    if not a.no_show:
        for p in sorted(OUT.glob('*.png')):
            fig,ax=plt.subplots(figsize=(15,8));ax.imshow(plt.imread(p));ax.axis('off');fig.tight_layout()
        plt.show()

if __name__=='__main__':main()
