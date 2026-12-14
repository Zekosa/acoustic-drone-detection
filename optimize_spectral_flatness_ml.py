"""Phase 6.1l: training-only spectral flatness optimization inside logistic fusion.
Requires investigate_sixth_feature.py and its previous scripts, archives and local training WAVs.
Run: python optimize_spectral_flatness_ml.py [--no-show] [--recompute]
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, itertools, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import spectrogram
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
import optimize_expanded_feature_bank as p
import refine_expanded_feature_bank as r
import compare_dsp_ml_residuals as a
import investigate_sixth_feature as prev
ROOT=Path(__file__).resolve().parent
FS=22050
BANDS=list(itertools.product((80,100,150,200,300),(500,750,1000,1500,2000)))
FRAMES=(512,1024,2048,4096); OVERLAPS=(50,75)
MODES=('raw','local_whiten','temporal_floor'); STATS=('mean','median','p25','p75')
SPEC=[(n,o,m,lo,hi,s) for n,o,m,(lo,hi),s in itertools.product(FRAMES,OVERLAPS,MODES,BANDS,STATS)]
ORIG=(1024,75,'raw',80,1000,'median'); ORIG_IDX=SPEC.index(ORIG)
LIMITS=(.02,.03,.04,.05); LAMS=(.001,.01,.1); ALPHAS=(0.,.5,1.)
RULES=[('base5','raw',0),('original6','raw',0)]
RULES += [(act,mode,k) for act,mode,k in itertools.product(('replace','append'),MODES+('any',),(0,2,4))]
RULES += [('pair',m,0) for m in MODES+('any',)]
POLICIES={'Base5':('base5','any',.04,'pooled'),'Original6':('original6','any',.04,'pooled'),
          'Raw_replace4':('replace','raw',.04,'pooled'),'Whiten_replace4':('replace','local_whiten',.04,'pooled'),
          'Floor_replace4':('replace','temporal_floor',.04,'pooled'),'Replace_any4':('replace','any',.04,'pooled'),
          'Append_any4':('append','any',.04,'pooled'),'Multiband4':('pair','any',.04,'pooled'),
          'Any4':('new','any',.04,'pooled'),'Any5':('new','any',.05,'pooled'),
          'Robust4':('new','any',.04,'robust')}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def name(s):
    n,o,m,lo,hi,stat=s;return f'flatness {lo}-{hi} N{n} O{o} {m} {stat}'

def psd(x,n,o):
    return spectrogram(x,fs=FS,window='hann',nperseg=n,noverlap=n*o//100,nfft=n,detrend=False,scaling='density',mode='psd')

def versions(P,n):
    # Within-clip operations only. Floors scale with input power. No population noise model.
    eps=np.maximum(P.mean(axis=0,keepdims=True)*1e-12,np.finfo(float).tiny)
    width=max(3,2*int(round(150/(FS/n)))+1)
    local=uniform_filter1d(P,size=width,axis=0,mode='nearest')
    whiten=np.divide(P,np.maximum(local,eps))
    floor=np.quantile(P,.2,axis=1,keepdims=True)
    global_eps=max(float(P.mean())*1e-12,np.finfo(float).tiny)
    normalized=P/np.maximum(floor,global_eps)
    return (P,whiten,normalized)

def flat_trace(Q):
    sums=Q.sum(axis=0,keepdims=True); q=np.divide(Q,sums,out=np.full_like(Q,1/Q.shape[0]),where=sums>0)
    return 10/np.log(10)*np.log(np.maximum(q*len(q),1e-12)).mean(axis=0)

def extract(x):
    req(x.shape==(FS,) and np.isfinite(x).all(),'Invalid waveform')
    vals=[]
    for n,o in itertools.product(FRAMES,OVERLAPS):
        f,t,P=psd(x,n,o)
        for Q in versions(P,n):
            for lo,hi in BANDS:
                band=Q[(f>=lo)&(f<hi)];req(len(band)>=4,'Too few bins')
                v=flat_trace(band);q25,med,q75=np.quantile(v,[.25,.5,.75]);vals.extend((v.mean(),med,q25,q75))
    z=np.asarray(vals);req(z.shape==(len(SPEC),) and np.isfinite(z).all() and (z<=1e-8).all(),'Invalid flatness')
    return z

def audio_paths(d,root):
    mpath=root/'data/manifest.csv';m=pd.read_csv(mpath);tr=m[m.partition.eq('train')]
    req(len(tr)==len(d) and tr.filename.is_unique,'Training manifest mismatch')
    a.aligned(d,tr,a.KEYS[:3]);req(set(d.filename)==set(tr.filename),'Nontrain filename')
    base=(root/'data/itu').resolve();paths=[]
    for n in d.filename:
        q=(base/n).resolve();req(q.is_relative_to(base) and q.is_file(),f'Missing/invalid training WAV: {q}');paths.append(q)
    return mpath,paths

def read(q):
    info=sf.info(q);req(info.format=='WAV' and info.subtype=='PCM_16' and info.channels==1 and info.frames==FS and info.samplerate==FS,f'Invalid WAV {q}')
    x,fs=sf.read(q,dtype='float64');return x

def bank(d,root,out,expected,recompute):
    manifest,paths=audio_paths(d,root);audio_hashes=[a.digest(q) for q in paths]
    signature=dict(script=a.digest(Path(__file__)),manifest=a.digest(manifest),filename=d.filename.tolist(),wav_sha256=audio_hashes,features=[name(s) for s in SPEC])
    sig=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    target=out/'flatness_scores.npz'
    if target.exists() and not recompute:
        with np.load(target,allow_pickle=False) as z:
            req(str(z['signature'].item())==sig,'Cache input changed; use --recompute');F=z['scores'];req(list(z['filename'])==d.filename.tolist() and list(z['feature'])==signature['features'],'Cache alignment error')
        print('Reused hash-matched training flatness archive',flush=True)
    else:
        F=np.empty((len(d),len(SPEC)))
        for i,q in enumerate(paths):
            F[i]=extract(read(q))
            if (i+1)%100==0 or i+1==len(d):print(f'Flatness extracted {i+1}/{len(d)} training clips',flush=True)
        req(all(a.digest(q)==h for q,h in zip(paths,audio_hashes)),'Audio changed during extraction')
        np.testing.assert_allclose(F[:,ORIG_IDX],expected,atol=1e-8,rtol=0)
        np.savez_compressed(target,filename=np.array(d.filename,dtype=str),feature=np.array(signature['features']),scores=F,signature=sig)
    req(F.shape==(len(d),len(SPEC)) and np.isfinite(F).all(),'Bad archive shape or values')
    np.testing.assert_allclose(F[:,ORIG_IDX],expected,atol=1e-8,rtol=0)
    (out/'audio_provenance.json').write_text(json.dumps(signature,indent=2),encoding='utf-8')
    print(f'Original flatness WAV-to-archive regression: PASS; max error {np.max(np.abs(F[:,ORIG_IDX]-expected)):.3g}',flush=True)
    return F,paths

class Engine:
    def __init__(self,A,F,y,g,f):
        self.X=np.column_stack([A,F]);self.y=y;self.g=g;self.f=f;self.anchors=list(range(A.shape[1]));self.offset=A.shape[1];self.orig=self.offset+ORIG_IDX
        self.cache={};self.fitcache={};self.ranks={};self.specs=list(itertools.product(range(len(RULES)),LAMS,ALPHAS))
    def cols(self,allowed):
        allowed=tuple(allowed)
        if allowed in self.ranks:return self.ranks[allowed]
        tr=np.isin(self.f,allowed);X=self.X[tr];y=self.y[tr];g=self.g[tr];Z,w,valid=r.normalized(X,y,g)
        def relevance(cols):
            m=p.fit(X,y,g,cols,.01,'group_balanced','standard');res=y-expit(p.score(X,m));res=(res-np.average(res,weights=w))*np.sqrt(w);res/=max(np.linalg.norm(res),1e-12)
            q=np.abs(Z.T@res);q[~valid]=-np.inf;q[:self.offset]=-np.inf
            return q
        rel5=relevance(self.anchors);rel6=relevance(self.anchors+[self.orig]);rel6[self.orig]=-np.inf
        modes=np.array([s[2] for s in SPEC]);bands=[(s[3],s[4]) for s in SPEC]
        def rank(rel,mode):
            q=rel.copy()
            if mode!='any':q[self.offset:][modes!=mode]=-np.inf
            return [int(i) for i in np.argsort(-q,kind='stable') if np.isfinite(q[i])]
        ans=[]
        for act,mode,k in RULES:
            if act=='base5':cols=self.anchors.copy()
            elif act=='original6':cols=self.anchors+[self.orig]
            elif act in ('replace','append'):
                ids=rank(rel5 if act=='replace' else rel6,mode);req(len(ids)>k,'Not enough valid features');cols=self.anchors+([self.orig] if act=='append' else [])+[ids[k]]
            else:
                ids=rank(rel5,mode);j=ids[0];red=np.abs(Z.T@Z[:,j]);q=rel5.copy();q[~np.isfinite(q)]=-np.inf
                # Distinct bands, correlation penalty; no evaluation labels involved.
                candidates=[i for i in ids[1:] if bands[i-self.offset]!=bands[j-self.offset] and red[i]<.98]
                req(len(candidates)>0,'No distinct multiband partner');h=max(candidates,key=lambda i:(q[i]*(1-.5*red[i]),-i));cols=self.anchors+[j,h]
            ans.append(cols)
        self.ranks[allowed]=ans;return ans
    def get(self,allowed,k):
        allowed=tuple(allowed);rule,lam,alpha=self.specs[k];cols=self.cols(allowed)[rule];key=(allowed,tuple(cols),lam,alpha)
        if key not in self.fitcache:
            tr=np.isin(self.f,allowed);m=r.fit(self.X[tr],self.y[tr],self.g[tr],cols,lam,alpha);s=p.score(self.X[tr],m);bg=s[~self.y[tr]];iqr=float(np.quantile(bg,.75)-np.quantile(bg,.25));m['bg_scale']=iqr if iqr>1e-12 else max(float(bg.std()),1e-12);m['thresholds']=[p.threshold(s,self.y[tr],l) for l in LIMITS];self.fitcache[key]=m
        return self.fitcache[key]
    def search(self,allowed):
        ix=np.flatnonzero(np.isin(self.f,allowed));Y=self.y[ix];G=self.g[ix];P=np.empty((len(self.specs),len(LIMITS),len(ix)),bool)
        for held in allowed:
            sub=tuple(v for v in allowed if v!=held);te=self.f==held;loc=self.f[ix]==held
            req(not set(self.g[te])&set(self.g[np.isin(self.f,sub)]),'Group leakage')
            for k in range(len(self.specs)):
                m=self.get(sub,k);P[k][:,loc]=p.score(self.X[te],m)[None,:]>np.array(m['thresholds'])[:,None]
        rows=[]
        for k,(rule,lam,alpha) in enumerate(self.specs):
            for j,limit in enumerate(LIMITS):rows.append(dict(k=k,j=j,rule=rule,action=RULES[rule][0],mode=RULES[rule][1],rank=RULES[rule][2]+1,lambda_=lam,alpha=alpha,limit=limit,**a.metrics(Y,P[k,j],G)))
        return rows

def choose(rows,policy):
    act,mode,budget,obj=POLICIES[policy]
    def eligible(q):return (q['action'] in ('replace','append','pair') if act=='new' else q['action']==act) and (mode=='any' or q['mode']==mode)
    def rank(q):
        ok=q['PFA']<=budget+1e-12;lead=(ok,0 if ok else -q['PFA'])
        if obj=='robust':lead+=(q['worst_PFA']<=.10+1e-12,-max(0,q['worst_PFA']-.10),min(q['PD'],q['macro_PD']),q['worst_PD'])
        return lead+(q['PD'],q['macro_PD'],q['worst_PD'],-q['PFA'],-q['k'],-q['j'])
    return max((q for q in rows if eligible(q)),key=rank)

def matched_points(y,s):
    # Pooled normalized margins are comparable only descriptively, not deployable thresholds.
    bg=np.sort(s[~y])[::-1];rows=[]
    for rate in (.0,.01,.02,.03,.04,.05,.06,.10):
        cap=int(np.floor(rate*len(bg)+1e-10));threshold=float(bg[cap]);pred=s>threshold;rows.append(dict(budget=rate,PD=pred[y].mean(),PFA=pred[~y].mean(),TP=int((pred&y).sum()),FP=int((pred&~y).sum())))
    return rows

def roc(y,s):
    ix=np.argsort(-s,kind='stable');v=s[ix];z=y[ix];end=np.r_[np.flatnonzero(v[1:]!=v[:-1]),len(v)-1];return np.r_[0,np.cumsum(~z)[end]/(~y).sum()],np.r_[0,np.cumsum(z)[end]/y.sum()]

def run(d,A,F,y,g,f,prior,prior_models,prior_sels,allkeys,anchors,out,show,full=True):
    e=Engine(A,F,y,g,f);folds=tuple(sorted(set(f)));out.mkdir(parents=True,exist_ok=True)
    pred={n:np.zeros(len(y),bool) for n in POLICIES};margin={n:np.zeros(len(y)) for n in POLICIES};selections=[];models={};raw_features=[]
    ref=np.zeros(len(y),bool);refmargin=np.zeros(len(y));drop=np.zeros(len(y),bool);dropmargin=np.zeros(len(y))
    for held in folds:
        allowed=tuple(v for v in folds if v!=held);tr=f!=held;te=~tr;rows=e.search(allowed)
        old=prior_models['new/Size6_4',held];sel=prior_sels['new/Size6_4',held];oldcols=[allkeys[j] for j in old['cols']];req(set(oldcols)==set([allkeys[j] for j in anchors]+[('shape','flatness 80-1000')]),'Sixth identity mismatch')
        ix=[anchors.index(j) if j in anchors else e.orig for j in old['cols']];m=dict(old,cols=ix);s=p.score(e.X[te],m);bg=p.score(e.X[tr],m)[~y[tr]];scale=max(float(np.quantile(bg,.75)-np.quantile(bg,.25)),1e-12);ref[te]=s>m['threshold'];refmargin[te]=(s-m['threshold'])/scale
        if len(y)==3844:req(np.array_equal(ref[te],prior[te]),'Saved Compact6 decision mismatch')
        dm=r.fit(e.X[tr],y[tr],g[tr],e.anchors,float(sel['lambda_']),float(sel['alpha']));s=p.score(e.X[tr],dm);t=p.threshold(s,y[tr],float(sel['limit']));bg=s[~y[tr]];scale=max(float(np.quantile(bg,.75)-np.quantile(bg,.25)),1e-12);s=p.score(e.X[te],dm);drop[te]=s>t;dropmargin[te]=(s-t)/scale
        for n in POLICIES:
            q=choose(rows,n);m=e.get(allowed,q['k']);t=m['thresholds'][q['j']];s=p.score(e.X[te],m);pred[n][te]=s>t;margin[n][te]=(s-t)/m['bg_scale'];features=[allkeys[anchors[j]][1] if j<e.offset else name(SPEC[j-e.offset]) for j in m['cols']];models[f'{n}/{held}']=dict(**m,threshold=t,features=features)
            selections.append(dict(model=n,outer_fold=held,**q,held_PD=pred[n][te&y].mean(),held_PFA=pred[n][te&~y].mean(),features=' | '.join(features[e.offset:])))
            for j,w in zip(m['cols'],m['weights']):
                if j>=e.offset:
                    spec=SPEC[j-e.offset];raw_features.append(dict(model=n,fold=held,feature=name(spec),frame=spec[0],overlap=spec[1],mode=spec[2],lo=spec[3],hi=spec[4],stat=spec[5],weight=w))
        print(f'Nested outer fold {held} complete',flush=True)
    if len(y)==3844:req((int((drop&y).sum()),int((drop&~y).sum()))==(2925,20),'Matched ablation counts mismatch')
    pred={'Saved Compact6':ref,'Matched5 drop flatness':drop,**pred};margin={'Saved Compact6':refmargin,'Matched5 drop flatness':dropmargin,**margin}
    for n in pred:req(np.array_equal(pred[n],margin[n]>0),'Margin parity')
    met=pd.DataFrame([dict(model=n,**a.metrics(y,v,g),**prev.paired(y,ref,v)) for n,v in pred.items()]);met.to_csv(out/'metrics.csv',index=False)
    sel=pd.DataFrame(selections);sel.to_csv(out/'outer_selections.csv',index=False);features=pd.DataFrame(raw_features);features.to_csv(out/'selected_flatness.csv',index=False)
    (out/'outer_models.json').write_text(json.dumps(models,indent=2,default=lambda v:v.item()),encoding='utf-8')
    for n,vals in [('outer_decisions',pred),('outer_normalized_margins',margin)]:pd.concat([d[a.KEYS].reset_index(drop=True),pd.DataFrame(vals)],axis=1).to_csv(out/(n+'.csv'),index=False)
    matched=pd.DataFrame([dict(model=n,**q) for n,s in margin.items() for q in matched_points(y,s)]);matched.to_csv(out/'descriptive_matched_pfa.csv',index=False)
    gr=pd.DataFrame([dict(model=n,group=k,label='drone' if y[g==k][0] else 'background',rate=v[g==k].mean(),clips=int((g==k).sum())) for n,v in pred.items() for k in sorted(set(g))]);gr.to_csv(out/'group_rates.csv',index=False)
    # Full-training candidate refits are saved, not frozen or evaluated on holdouts.
    if full:
        rows=e.search(folds);fullmodels={}
        for n in POLICIES:
            q=choose(rows,n);m=e.get(folds,q['k']);t=m['thresholds'][q['j']];fullmodels[n]=dict(**m,threshold=t,features=[allkeys[anchors[j]][1] if j<e.offset else name(SPEC[j-e.offset]) for j in m['cols']],selection=q)
        (out/'provisional_full_models.json').write_text(json.dumps(fullmodels,indent=2,default=lambda v:v.item()),encoding='utf-8')
    print('\nNESTED TRAINING DEVELOPMENT\n'+met.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nSELECTED FLATNESS SETTINGS\n'+features.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    print('\nMATCHED PFA (descriptive; not fitted thresholds)\n'+matched[matched.budget.isin([.03,.04,.05])].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    plot(met,margin,y,gr,features,out,show)
    return pred

def plot(met,margin,y,gr,features,out,show):
    figs=[];fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
    for q in met.itertuples():ax.scatter(100*q.PFA,100*q.PD);ax.annotate(q.model,(100*q.PFA,100*q.PD),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.axvline(5,ls='--',c='k');ax.set(xlabel='Pooled PFA [%]',ylabel='PD [%]',title='Flatness nested development — actual operating points');figs.append(fig)
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
    for n in ('Saved Compact6','Matched5 drop flatness','Original6','Replace_any4','Append_any4','Multiband4','Any4','Any5'):
        xx,yy=roc(y,margin[n]);ax.step(100*xx,100*yy,where='post',label=n)
    ax.set(xlim=(0,10),ylim=(75,100.2),xlabel='Pooled PFA [%]',ylabel='PD [%]',title='Descriptive ROC — fold-normalized score margins');ax.axvline(5,c='k',ls='--');ax.legend(fontsize=8);figs.append(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained');focus=features[features.model.isin(['Replace_any4','Append_any4','Multiband4','Any4','Any5'])]
    for ax,col in zip(axs.ravel(),('frame','overlap','mode','stat')):
        z=focus.groupby(['model',col]).size().unstack(fill_value=0);z.plot.bar(stacked=True,ax=ax);ax.set(title=col,ylabel='Selections across folds');ax.tick_params(axis='x',rotation=20)
    figs.append(fig)
    fig,axs=plt.subplots(2,1,figsize=(14,8),layout='constrained');focus=['Saved Compact6','Original6','Replace_any4','Append_any4','Multiband4','Any4','Any5','Robust4']
    for ax,label in zip(axs,('drone','background')):
        z=gr[gr.label.eq(label)&gr.model.isin(focus)].pivot(index='group',columns='model',values='rate').reindex(columns=focus)*100;z.index=[v.replace('drone_interval_','D').replace('background_block_','B') for v in z.index];z.plot.bar(ax=ax);ax.set(title=label,ylabel='Rate [%]');ax.legend(fontsize=7,ncol=4)
        if label=='background':ax.axhline(5,c='k',ls='--');ax.axhline(10,c='k',ls=':')
    figs.append(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,7),layout='constrained');z=met.set_index('model');z[['recovered_FN','lost_TP']].plot.barh(ax=axs[0]);z[['removed_FP','new_FP']].plot.barh(ax=axs[1]);fig.suptitle('Paired changes relative to saved Compact6');figs.append(fig)
    for i,fig in enumerate(figs,1):fig.savefig(out/f'{i:02d}_figure.png',dpi=150)
    if not show:plt.close('all')

def cases(d,y,g,pred,paths,A,oldX,keys,out):
    ids=['drone_0763.wav','drone_2800.wav','drone_3270.wav'];base=pred['Saved Compact6'];rms=oldX[:,keys.index(('original','rms_dbfs'))];rows=[];fig,axs=plt.subplots(3,2,figsize=(12,9),layout='constrained')
    for ax,n in zip(axs,ids):
        i=np.flatnonzero(d.filename.map(a.base).eq(n));req(len(i)==1,'Residual ID missing');i=int(i[0]);choices=np.flatnonzero((g==g[i])&y&base);req(len(choices)>0,'No matching TP');j=int(choices[np.argmin(np.abs(rms[choices]-rms[i]))]);panels=[]
        for k in (i,j):
            x=read(paths[k]);f,t,P=psd(x,2048,75);q=f<2000;D=10*np.log10(np.maximum(P[q],1e-30));panels.append((f[q],t,D));rows.append(dict(filename=d.filename.iloc[k],group=g[k],role='prior universal miss' if k==i else 'same-group RMS-nearest Compact6 TP',rms_dbfs=rms[k],**{z:bool(v[k]) for z,v in pred.items()}))
        vmax=max(np.max(v[2]) for v in panels);vmin=vmax-65
        for q,(k,(fq,t,D)) in enumerate(zip((i,j),panels)):
            im=ax[q].pcolormesh(t,fq,D,shading='auto',vmin=vmin,vmax=vmax);ax[q].set(title=f'{a.base(d.filename.iloc[k])} | '+('prior miss' if q==0 else 'matched TP'),xlabel='Time [s]',ylabel='Hz');fig.colorbar(im,ax=ax[q],label='PSD [dB re 1/Hz]')
    fig.savefig(out/'06_residual_spectrograms.png',dpi=150);pd.DataFrame(rows).to_csv(out/'residual_cases.csv',index=False);print('\nRESIDUAL CASES\n'+pd.DataFrame(rows).to_string(index=False));return fig

def selftest():
    rng=np.random.default_rng(42);t=np.arange(FS)/FS;noise=rng.normal(size=FS)*.03;tone=.1*np.sin(2*np.pi*431*t);x=tone+noise*.1
    z=extract(x);np.testing.assert_allclose(z,extract(x*.03),atol=1e-7,rtol=0);req(np.max(np.abs(extract(np.zeros(FS))))<1e-10,'Silence');req(extract(tone)[ORIG_IDX]<extract(noise)[ORIG_IDX],'Tone/noise order')
    f,_,P=psd(x,1024,75);Q=P[(f>=80)&(f<1000)];q=Q/Q.sum(axis=0);original=np.median(10/np.log(10)*np.log(np.maximum(q*len(q),1e-12)).mean(axis=0));np.testing.assert_allclose(z[ORIG_IDX],original,atol=1e-12)
    # Check leakage and run a small nested grid with all policy families.
    import tempfile
    g=np.repeat([f'g{i}' for i in range(20)],10);f=np.repeat(np.tile(np.arange(1,6),4),10);y=np.repeat(np.arange(20)<10,10);A=rng.normal(size=(len(y),5));F=rng.normal(size=(len(y),len(SPEC)));A[:,0]+=2*y;F[:,ORIG_IDX]-=2*y
    e=Engine(A,F,y,g,f);F2=F.copy();F2[f==1]+=100;e2=Engine(A,F2,y,g,f);allowed=(2,3,4,5);req(e.cols(allowed)==e2.cols(allowed),'Held-out ranking leakage');req(e.get(allowed,0)==e2.get(allowed,0),'Held-out fitting leakage')
    m=r.fit(e.X[f!=1],y[f!=1],g[f!=1],e.anchors+[e.orig],.01,.5);s=p.score(e.X[f!=1],m);th=p.threshold(s,y[f!=1],.04);req((s[~y[f!=1]]>th).sum()<=np.floor(.04*(~y[f!=1]).sum()),'Calibration cap')
    d=pd.DataFrame(dict(filename=[str(i) for i in range(len(y))],label=np.where(y,'drone','background'),group=g,outer_fold=f));keys=[('anchor',str(i)) for i in range(5)]+[('shape','flatness 80-1000')];old={};sel={};prior=np.zeros(len(y),bool)
    for h in range(1,6):
        tr=f!=h;mm=r.fit(e.X[tr],y[tr],g[tr],e.anchors+[e.orig],.01,.5);tt=p.threshold(p.score(e.X[tr],mm),y[tr],.04);old['new/Size6_4',h]=dict(mm,cols=list(range(6)),threshold=tt);sel['new/Size6_4',h]=dict(lambda_=.01,alpha=.5,limit=.04);prior[~tr]=p.score(e.X[~tr],mm)>tt
    global LAMS,ALPHAS
    saved=LAMS,ALPHAS;LAMS=(.01,);ALPHAS=(.5,)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);v=run(d,A,F,y,g,f,prior,old,sel,keys,list(range(5)),out,False,full=True);req(np.array_equal(v['Saved Compact6'],prior),'Synthetic refit parity');req(len(list(out.glob('*_figure.png')))==5,'Plot count');req((out/'provisional_full_models.json').exists(),'No full models')
    finally:LAMS,ALPHAS=saved
    for q in matched_points(y,np.zeros(len(y))):req(q['FP']==0,'ROC tie handling')
    print('Synthetic gain invariance, silence, baseline formula, nested search, isolation, calibration, serialization and plots: PASS')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--no-show',action='store_true');parser.add_argument('--recompute',action='store_true');parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:selftest();return
    start=time.perf_counter();out=ROOT/'results/ml_flatness_optimization';out.mkdir(parents=True,exist_ok=True)
    d,X,keys,anchors,y,g,f,refs,paths,hashes=p.load(ROOT);bankold,models,sels,_=prev.load_saved(ROOT,d,X,keys,y,g,f,paths,hashes);F,audio=bank(d,ROOT,out,X[:,keys.index(('shape','flatness 80-1000'))],args.recompute)
    print(f'{len(SPEC)} raw flatness features; {len(RULES)*len(LAMS)*len(ALPHAS)} fit slots x {len(LIMITS)} thresholds = {len(RULES)*len(LAMS)*len(ALPHAS)*len(LIMITS)} candidate slots per search',flush=True)
    pred=run(d,X[:,anchors],F,y,g,f,bankold['new/Size6_4'],models,sels,keys,anchors,out,not args.no_show)
    cases(d,y,g,pred,audio,X[:,anchors],X,keys,out)
    req(all(a.digest(paths[k])==v for k,v in hashes.items()),'Input archives changed');(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2));print(f'Saved {out}; elapsed {time.perf_counter()-start:.1f} s. No validation/test audio or features read. No frozen models changed.')
    if not args.no_show:plt.show()
    else:plt.close('all')
if __name__=='__main__':main()
