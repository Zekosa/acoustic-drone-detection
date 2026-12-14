"""Frozen frequency-response sensitivity: ITU test and Svanstrom mono.
Four deterministic linear-phase FIR responses, per-clip RMS matched, float PCM.
No training, adaptation, threshold changes or physical microphone calibration.
Requires completed evaluate_gain_sensitivity.py results. --resume is supported.
"""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import evaluate_gain_sensitivity as gain
from evaluate_all_frozen_test import require, add, verify, sha, read, write

ROOT = gain.ROOT
OUT = ROOT / 'results/receiver_frequency_response_sensitivity'
FS = 22050
TAPS = 1025
# Piecewise-linear amplitude targets, not a measured microphone response.
PROFILES = {
    'low_cut': ([0,80,250,FS/2],[-12,-12,0,0]),
    'low_boost': ([0,80,250,FS/2],[12,12,0,0]),
    'high_cut': ([0,1500,3500,FS/2],[0,0,-12,-12]),
    'rising_tilt': ([0,80,250,500,1000,2000,4000,6500,FS/2],[-6,-6,-4,-2,0,2,4,6,6]),
}
ORDER = ['original', *PROFILES]
BANDS = gain.receiver.BANDS
MODELS = ['V1','Recovery4','Original6','Multiband4','linear_6','rbf_pool4','RF_fit_robust','GB_final_pool','Depth4_cal2','Hybrid_cal2','ITU_argmax']
COMPONENTS = ['margin::ACF','margin::Harmonic','margin::Temporal','margin::Overall','margin::Recovery_gate']


def kernel(name):
    f,db=PROFILES[name]
    return signal.firwin2(TAPS,f,10**(np.array(db)/20),fs=FS,window='hann')


def filter_batch(pcm,h):
    """One-second independent windows, reflect extension, compensated FIR delay."""
    x=np.asarray(pcm,dtype=np.float64)
    require(x.ndim==2 and x.shape[1]==FS and np.isfinite(x).all(),'Invalid float PCM input')
    require(len(h)%2==1 and len(h)<FS,'Invalid FIR length')
    out=np.empty_like(x); raw_power=np.empty(len(x)); factors=np.ones(len(x))
    k=len(h)//2
    for a in range(0,len(x),32):
        z=x[a:a+32]; padded=np.pad(z,((0,0),(k,k)),mode='reflect')
        raw=signal.fftconvolve(padded,h[None,:],mode='valid',axes=-1)
        require(raw.shape==z.shape,'FIR alignment')
        p=np.mean(z*z,axis=1); q=np.mean(raw*raw,axis=1)
        require(np.all((p==0)|(q>0)),'Nonzero signal suppressed completely')
        scale=np.sqrt(np.divide(p,q,out=np.ones_like(p),where=q>0))
        out[a:a+len(z)]=raw*scale[:,None];raw_power[a:a+len(z)]=q;factors[a:a+len(z)]=scale
    require(np.isfinite(out).all() and np.allclose(np.mean(out*out,axis=1),np.mean(x*x,axis=1),rtol=1e-10,atol=1e-12),'RMS match failed')
    return out,raw_power,factors


def baseline(ctx,domain,v,ad,asc):
    """Require the verified, freshly inferred 0 dB arm from prior gain run."""
    h=ctx['h']; folder=gain.OUT; done=read(folder/'completed.json')
    require(done['no_adaptation'] is True,'Gain run provenance')
    add(h,folder/'completed.json');add(h,folder/'protocol.json',done['protocol_sha256'])
    p=read(folder/'protocol.json')
    require(p['families']==ctx['families'] and p['domains']=={'ITU':824,'Svanstrom':890},'Gain protocol mismatch')
    for key,value in p['inputs_sha256'].items():add(h,ROOT/key,value)
    stem=domain.lower()+'_+0dB_pure';path=folder/(stem+'.npz')
    for ext in ['.npz','.json']:add(h,folder/(stem+ext),done['outputs_sha256'][stem+ext])
    result=gain.load_arm(path,v);d,s,F=result
    require(set(d)==set(ad) and set(s)==set(asc),'Baseline inventory')
    for n,z in ad.items():require(np.array_equal(z,d[n]),'Archived decision mismatch '+domain+' '+n)
    require(np.isfinite(F.to_numpy()).all(),'Baseline features nonfinite')
    print(domain+' verified original arm: PASS',flush=True)
    return result


def db(x):return gain.power_db(x)


def diagnostics(domain,profile,v,x,z,praw,factor):
    rows=[]
    for i,r in enumerate(v.itertuples(index=False)):
        a=x[i].astype(float)/gain.SCALE;b=z[i]/gain.SCALE
        pa=np.mean(a*a);pb=np.mean(b*b)
        f,p=gain.receiver.psd(a,FS);g,q=gain.receiver.psd(b,FS)
        require(np.array_equal(f,g),'PSD grid mismatch')
        row=dict(domain=domain,profile=profile,filename=r.filename,label=r.label,group=r.group,
                 original_rms_dbfs=float(db(pa)),matched_rms_delta_db=float(db(pb)-db(pa)),
                 unmatched_rms_delta_db=float(db(praw[i]/gain.SCALE**2)-db(pa)),
                 rms_compensation_db=float(20*np.log10(factor[i])),
                 overrange_fraction=float(np.mean((z[i]<-32768)|(z[i]>32767))))
        for lo,hi in BANDS:
            row[f'band_{lo}_{hi}_delta_db']=float(db(gain.receiver.band(g,q,lo,hi))-db(gain.receiver.band(f,p,lo,hi)))
        rows.append(row)
    return rows


def summarize(domain,profile,v,result,ref,ctx):
    groups=gain.summarize(domain,v,profile,'rms_matched',result,ref,'original',ctx)
    for rows in groups:
        for r in rows:r['profile']=r.pop('gain_db')
    return groups


def component_rows(domain,profile,v,result):
    d,s,F=result; y=v.label.to_numpy()=='drone'; bg=v.label.to_numpy()=='background'; he=v.label.to_numpy()=='helicopter'; out=[]
    for n in COMPONENTS:
        a=F[n].to_numpy();b=a>0
        out.append(dict(domain=domain,profile=profile,component=n.removeprefix('margin::'),PD=float(b[y].mean()),PFA=float(b[bg].mean()),PFA_helicopter=float(b[he].mean()) if he.any() else np.nan))
    return out


def plots(m,f,sg,c,out):
    fig,ax=plt.subplots(1,2,figsize=(15,5),layout='constrained')
    for n in PROFILES:
        w,h=signal.freqz(kernel(n),worN=8192,fs=FS);ax[0].plot(w,20*np.log10(np.maximum(abs(h),1e-12)),label=n)
    ax[0].set(xlabel='Frequency [Hz]',ylabel='Unmatched FIR gain [dB]',title='Synthetic frequency responses',xscale='symlog',xlim=(0,FS/2));ax[0].legend();ax[0].grid(alpha=.25)
    keys=[f'band_{lo}_{hi}_delta_db' for lo,hi in BANDS]; labels=[f'{lo}–{hi}' for lo,hi in BANDS]
    for n in PROFILES:
        z=sg[(sg.domain=='Svanstrom')&(sg.label=='drone')&(sg.profile==n)];ax[1].plot(labels,z[keys].median(),marker='o',label=n)
    ax[1].set(title='Measured RMS-matched band power changes — external drones',ylabel='Median band power change [dB]');ax[1].tick_params(axis='x',rotation=35);ax[1].axhline(0,color='k',lw=.8);ax[1].legend();ax[1].grid(alpha=.25)
    fig.savefig(out/'01_filter_responses.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(17,9),layout='constrained')
    for i,domain in enumerate(gain.DOMAINS):
        for j,(key,title) in enumerate([('PD','Detection'),('PFA','BG false alarms'),('BA','Balanced accuracy')] if i==0 else [('PD','Detection'),('PFA','BG false alarms'),('PFA_helicopter','Helicopter false alarms')]):
            a=ax[i,j]
            for n in MODELS:
                z=m[(m.domain==domain)&(m.model==n)].set_index('profile').loc[ORDER];a.plot(range(len(ORDER)),100*z[key],marker='o',label=n)
            a.set(title=domain+' — '+title,ylabel='%',xticks=range(len(ORDER)),xticklabels=ORDER,ylim=(-2,102));a.tick_params(axis='x',rotation=25);a.grid(alpha=.2)
    ax[0,2].legend(fontsize=7);fig.savefig(out/'02_frozen_operating_points.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for i,domain in enumerate(gain.DOMAINS):
        for j,(key,title,scale) in enumerate([('decision_flip_rate','Decision flips',100),('AUC','Drone vs BG AUC',1)]):
            for n in MODELS:
                z=m[(m.domain==domain)&(m.model==n)].set_index('profile').loc[ORDER];ax[i,j].plot(range(len(ORDER)),scale*z[key],marker='o',label=n)
            ax[i,j].set(title=domain+' — '+title,ylabel='%' if scale==100 else 'AUC',xticks=range(len(ORDER)),xticklabels=ORDER);ax[i,j].tick_params(axis='x',rotation=25);ax[i,j].grid(alpha=.2)
    ax[0,1].legend(fontsize=7);fig.savefig(out/'03_decision_stability.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    for i,domain in enumerate(gain.DOMAINS):
        for j,(key,title) in enumerate([('PD','Detection'),('PFA','BG false alarms'),('PFA_helicopter' if i else 'BA','Helicopter false alarms' if i else 'Balanced accuracy')]):
            a=ax[i,j];q=c[c.domain==domain].copy()
            if key=='BA':q['BA']=(q.PD+1-q.PFA)/2
            for n in q.component.unique():
                z=q[q.component==n].set_index('profile').loc[ORDER];a.plot(range(len(ORDER)),100*z[key],marker='o',label=n)
            a.set(title=domain+' — '+title,ylabel='%',xticks=range(len(ORDER)),xticklabels=ORDER,ylim=(-2,102));a.tick_params(axis='x',rotation=25);a.grid(alpha=.2)
    ax[0,2].legend(fontsize=8);fig.savefig(out/'04_dsp_component_rates.png',dpi=150);plt.close(fig)


def selftest():
    t=np.arange(FS)/FS;x=np.stack([1000*np.sin(2*np.pi*40*t)+1000*np.sin(2*np.pi*1000*t)+1000*np.sin(2*np.pi*5000*t),np.zeros(FS)])
    for name in PROFILES:
        h=kernel(name);require(np.allclose(h,h[::-1],atol=1e-14),'Linear phase symmetry');z,p,k=filter_batch(x,h);require(np.array_equal(z[1],x[1]),'Silence');require(np.allclose(np.mean(z*z,1),np.mean(x*x,1),rtol=1e-10),'Matched energy')
        w,a=signal.freqz(h,worN=np.array([40,1000,5000]),fs=FS);a=20*np.log10(abs(a))
        if name=='low_cut':require(a[0]<-10 and abs(a[1])<.1,'Low attenuation')
        if name=='low_boost':require(a[0]>10 and abs(a[1])<.1,'Low enhancement')
        if name=='high_cut':require(a[2]<-11 and abs(a[1])<.1,'High attenuation')
        if name=='rising_tilt':require(a[0]<-5 and a[2]>4,'Rising tilt')
        # Verify realized relative response in central interval, away from edges.
        sl=slice(TAPS,-TAPS);freqs=[40,1000,5000];t2=t[sl]
        # Joint LS avoids non-orthogonality of truncated sinusoids.
        A=np.column_stack([fn(2*np.pi*f*t2) for f in freqs for fn in (np.sin,np.cos)])
        b=np.linalg.lstsq(A,z[0,sl],rcond=None)[0];amp=np.hypot(b[::2],b[1::2]);require(np.allclose(20*np.log10(amp/1000)-20*np.log10(k[0]),a,atol=.02),'Measured tone response')
    z,_,_=filter_batch(x,np.array([1.]));require(np.allclose(z,x,atol=1e-10),'Identity filter')
    print('Frequency response checks (FIR symmetry, tone response, alignment, RMS matching, silence, identity): PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();selftest()
    if a.self_test:return
    require(a.threads>0,'Invalid threads');require(not OUT.exists() or a.resume,'Output exists; use --resume')
    t=time.perf_counter();ctx=gain.receiver.load_context(a);h=ctx['h'];add(h,Path(__file__));add(h,Path(gain.__file__));data={'ITU':gain.load_itu(ctx),'Svanstrom':gain.load_external(ctx)}
    refs={domain:baseline(ctx,domain,v,d,s) for domain,(v,x,d,s) in data.items()};verify(h)
    proto=dict(scope='Exploratory synthetic receiver frequency response stress test',fs=FS,taps=TAPS,profiles={n:{'frequency_hz':f,'target_db':dbs,'coefficients':kernel(n).tolist()} for n,(f,dbs) in PROFILES.items()},filter='Hann-window firwin2, symmetric FIR, reflection at individual window edges, delay compensated',amplitude='RMS matched per clip, float PCM counts, no clipping or requantization',baseline='verified prior zero-gain arm; no refit',families=ctx['families'],domains={n:len(v) for n,(v,*_) in data.items()},threads=a.threads,bootstrap='paired recording groups within class; descriptive',inputs_sha256={str(p.relative_to(ROOT)):z for p,z in h.items()})
    OUT.mkdir(parents=True,exist_ok=True);lock=OUT/'protocol.json'
    if lock.exists():require(a.resume and read(lock)==proto,'Resume protocol mismatch')
    else:write(lock,proto)
    lh=sha(lock);print('FREQUENCY RESPONSE PROTOCOL SHA256:',lh,flush=True)
    results=[[] for _ in range(5)];sig=[];components=[]
    for domain,(v,x,ad,asc) in data.items():
        ref=refs[domain]
        for dst,src in zip(results,summarize(domain,'original',v,ref,ref,ctx)):dst.extend(src)
        components.extend(component_rows(domain,'original',v,ref))
        for profile in PROFILES:
            print(f'\n{domain} | {profile} | RMS matched | all 35 policies',flush=True)
            z,praw,factor=filter_batch(x,kernel(profile));sig.extend(diagnostics(domain,profile,v,x,z,praw,factor));r=gain.arm(ctx,v,z,OUT/(domain.lower()+'_'+profile+'.npz'),a.resume)
            require(set(r[0])==set(ref[0]) and set(r[1])==set(ref[1]) and r[2].columns.equals(ref[2].columns),'Arm inventory mismatch')
            for dst,src in zip(results,summarize(domain,profile,v,r,ref,ctx)):dst.extend(src)
            components.extend(component_rows(domain,profile,v,r));verify(h);require(sha(lock)==lh,'Protocol changed');del z,r
    m,ch,f,s,gr=map(pd.DataFrame,results);sg=pd.DataFrame(sig);c=pd.DataFrame(components)
    for name,q in [('metrics',m),('paired_changes',ch),('feature_changes',f),('score_changes',s),('recording_rates',gr),('signal_diagnostics',sg),('dsp_component_rates',c)]:q.to_csv(OUT/(name+'.csv'),index=False)
    plots(m,f,sg,c,OUT);verify(h);require(sha(lock)==lh,'Protocol changed');write(OUT/'completed.json',dict(protocol_sha256=lh,no_adaptation=True,outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='completed.json'}))
    cols=['domain','profile','model','PD','PFA','PFA_helicopter','BA','BA_all_negative','AUC','AUC_all_negative','decision_flip_rate'];print('\nFREQUENCY RESPONSE (selected policies; all 35 in CSV)\n'+m[m.model.isin(MODELS)][cols].round(4).to_string(index=False));print('\nDSP COMPONENT RATES\n'+c.round(4).to_string(index=False));print('\nSIGNAL MEDIANS BY CLASS\n'+sg.groupby(['domain','profile','label'])[['matched_rms_delta_db','unmatched_rms_delta_db','rms_compensation_db','overrange_fraction']+[f'band_{lo}_{hi}_delta_db' for lo,hi in BANDS]].median().round(4).to_string());print(f'\nSaved {OUT}; elapsed {time.perf_counter()-t:.1f}s. Frozen inputs unchanged.',flush=True)
    if not a.no_show:
        for p in sorted(OUT.glob('*.png')):
            fig,ax=plt.subplots(figsize=(15,8));ax.imshow(plt.imread(p));ax.axis('off');fig.tight_layout()
        plt.show()

if __name__=='__main__':main()
