"""CNN-guided acoustic feature discovery, exploratory, one run.
Run in acoustic-drone-dsp root. Uses verified existing 1-second archive windows.
No external downloads, no frozen model edits. All domains previously examined.
Dependencies: numpy scipy pandas matplotlib scikit-learn torch (CPU works).
"""
from pathlib import Path
import argparse, hashlib, json, time, zipfile, platform, sys
import numpy as np
import pandas as pd
from scipy.signal import stft
from scipy.ndimage import median_filter
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import torch
    from torch import nn
    from torch.nn import functional as TF
except ImportError as e:
    raise SystemExit('PyTorch required in this Python environment. Install with python -m pip install torch; if no compatible wheel, use a supported Python environment.') from e
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/cnn_feature_discovery'
FS=22050; NFFT=1024; HOP=256; SEED=20261214; ALPHA=.05
DOMAINS=['ITU','Svanstrom','DDL','SEU','UaVirBASE']
BINARY=[d for d in DOMAINS if d!='DDL']
BANDS=[(0,80),(80,300),(300,500),(500,1500),(1500,3000),(3000,4500),(4500,6500),(6500,9000),(9000,11026)]
BN=[f'{a}-{b}Hz' for a,b in BANDS]
KINDS=['absolute','relative','contrast','variation']
CAND=[f'{b}:{k}' for b in BN for k in KINDS]
BASE=['V1','Harmonic','high_original']
EXPECTED={'ITU':824,'Svanstrom':890,'DDL':200,'SEU':224,'UaVirBASE':716}
EPS=1e-20

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def check(p,h,expected=None):
    p=Path(p).resolve();s=sha(p);require(expected is None or s==expected,'Hash mismatch '+str(p));require(p not in h or h[p]==s,'Changed input '+str(p));h[p]=s;return p

def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def hz2mel(f):return 2595*np.log10(1+np.asarray(f)/700)
def mel2hz(m):return 700*(10**(np.asarray(m)/2595)-1)
F=np.fft.rfftfreq(NFFT,1/FS)
ME=mel2hz(np.linspace(0,hz2mel(F[-1]),98)); MF=ME[1:-1]
MEL=np.maximum(0,np.minimum((F[None,:]-ME[:-2,None])/(MF-ME[:-2])[:,None],(ME[2:,None]-F[None,:])/(ME[2:]-MF)[:,None]))
# Area-normalized triangles, so white spectral power has similar scale.
MEL=(MEL/np.maximum(MEL.sum(1,keepdims=True),EPS)).astype(np.float32)
LF=F[:512].reshape(256,2).mean(1)
FREQ={'linear':LF,'mel':MF}

def maps_and_concepts(x):
    x=np.asarray(x,float);require(x.shape==(FS,) and np.isfinite(x).all(),'Invalid PCM')
    _,_,z=stft(x,FS,window='hann',nperseg=NFFT,noverlap=NFFT-HOP,boundary=None,padded=False)
    p=np.asarray(np.abs(z)**2,np.float32);require(np.isfinite(p).all(),'Bad STFT')
    # Adjacent frame averaging reduces compute without interpolation artifacts.
    t=p.shape[1]//2*2;v=p[:,:t].reshape(len(F),-1,2).mean(2)
    lin=v[:512].reshape(256,2,-1).mean(1);mel=MEL@v
    def db(q):return np.clip((10*np.log10(np.maximum(q,1e-12))+60)/60,-1,1).astype(np.float32)
    m={'linear':db(lin),'mel':db(mel)}
    floor=median_filter(p,size=(9,1),mode='nearest');contrast=10*np.log10((p+EPS)/(floor+EPS));total=p.sum(0);c={}
    for (lo,hi),b in zip(BANDS,BN):
        mask=(F>=lo)&(F<hi);e=p[mask].sum(0);log=10*np.log10(e+EPS)
        c[b+':absolute']=float(np.median(log));c[b+':relative']=float(np.median(e/(total+EPS)))
        c[b+':contrast']=float(np.median(np.mean(np.maximum(contrast[mask],0),axis=0)))
        c[b+':variation']=float(np.std(log))
    c['rms_dbfs']=float(20*np.log10(max(np.sqrt(np.mean(x*x)),1e-15)))
    c['spectral_flatness']=float(np.exp(np.mean(np.log(p.mean(1)+EPS)))/max(p.mean(),EPS))
    require(np.isfinite(list(c.values())).all(),'Bad concepts');return m,c

def load_real():
    import evaluate_autonomous_acoustic_receiver as a
    import analyze_cross_dataset_failures as old
    import analyze_signal_root_causes as prior
    h={};check(__file__,h)
    for mod in (a,old,prior):check(mod.__file__,h)
    prov=read(check(a.PREV/'provenance.json',h));q=pd.read_csv(check(a.PREV/'features.csv',h,prov['outputs']['features.csv']))
    require(q.groupby('domain').size().to_dict()==EXPECTED,'Archived inventory mismatch')
    require(not q.duplicated(['domain','filename']).any(),'Duplicate archive identity');q=q[['domain','filename','group','label','stratum','fold']+BASE].copy();require(np.isfinite(q[BASE].to_numpy(float)).all(),'Invalid baseline scores')
    done=read(check(a.FIFTH/'completed.json',h));fp=read(check(a.FIFTH/'protocol.json',h,done['protocol_sha256']));require(fp['no_target_fit'] is True,'Unexpected fifth protocol')
    m=pd.read_csv(check(a.FIFTH/'manifest.csv',h,done['outputs_sha256']['manifest.csv']))
    pcm=np.load(check(a.FIFTH/'pcm_counts.npy',h,done['outputs_sha256']['pcm_counts.npy']),mmap_mode='r',allow_pickle=False)
    require(pcm.shape==(716,FS),'UaVirBASE PCM shape')
    def get_fifth(i):
        x=pcm[i];require(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==m.waveform_sha256.iloc[i],'Fifth waveform hash');return x
    olddata=old.load_all();maps={k:[] for k in FREQ};concepts=[];rows=[]
    for dom,z in q.groupby('domain',sort=False):
        if dom=='UaVirBASE':manifest=m;get=get_fifth
        else:manifest=olddata[dom][0];get=prior.audio_loader(dom,manifest,old)
        require(manifest.filename.is_unique and set(manifest.filename)==set(z.filename),'Waveform identity '+dom)
        ix=pd.Index(manifest.filename).get_indexer(z.filename)
        for col in ['label','stratum','group']:
            require(np.array_equal(manifest.iloc[ix][col].astype(str).to_numpy(),z[col].astype(str).to_numpy()),'Metadata mismatch '+dom+'/'+col)
        for i,(_,r) in enumerate(z.iterrows()):
            v,c=maps_and_concepts(get(int(ix[i])).astype(float)/32768.)
            for k in maps:maps[k].append(v[k])
            concepts.append(c);rows.append(r.to_dict())
            if (i+1)%200==0 or i+1==len(z):print(f'{dom}: {i+1}/{len(z)} spectrograms',flush=True)
    for p,s in old.H.items():check(p,h,s)
    q=pd.DataFrame(rows).reset_index(drop=True);c=pd.DataFrame(concepts);q=pd.concat([q,c],axis=1);require(q.columns.is_unique,'Concept column collision')
    # Existing binary group folds unchanged. DDL positive-only: split whole groups deterministically.
    ix=q.domain.eq('DDL');g=sorted(q.loc[ix,'group'].astype(str).unique());rng=np.random.default_rng(SEED);rng.shuffle(g);q.loc[ix,'fold']=q.loc[ix,'group'].astype(str).map({s:i%3 for i,s in enumerate(g)})
    q['fold']=q.fold.astype(int);q['group_key']=q.domain+'|'+q.group.astype(str)
    require(q.groupby('group_key').fold.nunique().max()==1 and set(q.fold)=={0,1,2},'Group fold integrity')
    return q,{k:np.stack(v)[:,None] for k,v in maps.items()},h

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.c1=nn.Conv2d(1,12,(5,3),stride=(2,1),padding=(2,1));self.c2=nn.Conv2d(12,24,3,stride=2,padding=1);self.c3=nn.Conv2d(24,32,3,stride=2,padding=1);self.fc=nn.Linear(64,1)
    def forward(self,x,details=False):
        h=TF.relu(self.c1(x));h=TF.relu(self.c2(h));h=TF.relu(self.c3(h));e=torch.cat((h.mean((2,3)),h.amax((2,3))),1);s=self.fc(e).flatten();return (s,e,h) if details else s

def partitions(q):
    for f in range(3):
        yield f'pooled_fold{f}','pooled',np.flatnonzero(q.fold==(f+2)%3),np.flatnonzero(q.fold==(f+1)%3),np.flatnonzero(q.fold==f)
    for dom in DOMAINS:
        src=q.domain.ne(dom);yield 'held_'+dom,'leave_domain_out',np.flatnonzero(src&q.fold.ne(0)),np.flatnonzero(src&q.fold.eq(0)),np.flatnonzero(~src)

def validate_split(q,tr,ca,ev):
    ids=[set(q.iloc[i].group_key) for i in [tr,ca,ev]];require(not(ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2]),'Recording leakage')
    for i in (tr,ca):require(q.iloc[i].label.eq('drone').nunique()==2,'Train/cal missing class')

def weights(q):
    # Each binary class gets equal mass, each represented domain within class equal mass,
    # each recording group within domain/class equal mass. DDL contributes positives only.
    y=q.label.eq('drone');w=np.zeros(len(q));tmp=q.assign(y=y.to_numpy()).reset_index(drop=True)
    for cl,z in tmp.groupby('y'):
        nd=z.domain.nunique()
        for _,d in z.groupby('domain'):
            ng=d.group_key.nunique()
            for _,g in d.groupby('group_key'):w[g.index]=1/(2*nd*ng*len(g))
    require(abs(w.sum()-1)<1e-9,'Weight mass');return w

def train(x,q,tr,epochs,device,seed):
    torch.manual_seed(seed);net=Net().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001);rng=np.random.default_rng(seed);w=weights(q.iloc[tr]);lab=q.label.eq('drone').to_numpy(np.float32);hist=[]
    # Weighted sampling with replacement, fixed epochs, no validation/test model selection.
    for e in range(epochs):
        net.train();ls=[];sample=rng.choice(tr,size=len(tr),replace=True,p=w)
        for ix in np.array_split(sample,max(1,int(np.ceil(len(sample)/32)))):
            xx=torch.from_numpy(x[ix]).to(device);yy=torch.from_numpy(lab[ix]).to(device);opt.zero_grad(set_to_none=True);loss=TF.binary_cross_entropy_with_logits(net(xx),yy);loss.backward();opt.step();ls.append(loss.item())
        hist.append(float(np.mean(ls)))
    return net.eval(),hist

def infer(net,x,device):
    ss=[];ee=[]
    with torch.inference_mode():
        for a in range(0,len(x),64):
            s,e,_=net(torch.from_numpy(np.ascontiguousarray(x[a:a+64])).to(device),True);ss.append(s.cpu().numpy());ee.append(e.cpu().numpy())
    return np.concatenate(ss),np.concatenate(ee)

def auc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float);n=y.sum();m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan

def macro_auc(q,s):
    s=np.asarray(s);vals=[auc(z.label.eq('drone'),s[ix]) for d in q.domain.unique() for ix in [np.flatnonzero(q.domain.eq(d))] for z in [q.iloc[ix]]];v=[x for x in vals if np.isfinite(x)];return float(np.mean(v)) if v else np.nan

def threshold(q,s):
    # Worst empirical 95% threshold across calibration negative strata, strict >.
    s=np.asarray(s);cuts=[]
    for (d,st),z in q[q.label.ne('drone')].groupby(['domain','stratum']):
        a=np.sort(s[q.index.get_indexer(z.index)]);cuts.append(float(a[len(a)-int(np.floor(ALPHA*len(a)))-1]))
    require(len(cuts)>0,'No negatives');return max(cuts)

def metrics(q,s,th):
    y=q.label.eq('drone').to_numpy();s=np.asarray(s);pred=s>th;n=y.sum();m=(~y).sum();pd_=float(pred[y].mean()) if n else np.nan;pf=float(pred[~y].mean()) if m else np.nan
    return dict(windows=len(q),groups=q.group_key.nunique(),PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,AUC=auc(y,s),threshold=th,TP=int(pred[y].sum()),FP=int(pred[~y].sum()))

def occlude(net,x,device,freq,ref):
    s,_=infer(net,x,device);out={}
    for (lo,hi),b in zip(BANDS,BN):
        mask=(freq>=lo)&(freq<hi)
        if not mask.any():continue
        a=x.copy();a[:,:,mask,:]=ref[:,:,mask,:];out[b]=infer(net,a,device)[0]
    for j in range(4):
        a=x.copy();t=np.array_split(np.arange(x.shape[-1]),4)[j];a[:,:,:,t]=ref;out[f'time_quarter_{j+1}']=infer(net,a,device)[0]
    # Permute temporal frames identically for each sample; fixed deterministic control.
    rng=np.random.default_rng(SEED);out['time_shuffle']=infer(net,x[:,:,:,rng.permutation(x.shape[-1])],device)[0]
    # Approximate ideal gain in log-power domain, subject to input floor/ceiling; not microphone model.
    for gain in (-12,12):out[f'gain_{gain:+d}dB']=infer(net,np.clip(x+gain/60,-1,1),device)[0]
    return s,out

def attribution(q,s,alts):
    rows=[]
    for d,z in q.groupby('domain'):
        ix=q.index.get_indexer(z.index);y=z.label.eq('drone').to_numpy();a=auc(y,s[ix])
        for name,v in alts.items():
            delta=s[ix]-v[ix];rows.append(dict(domain=d,intervention=name,AUC_original=a,AUC_intervened=auc(y,v[ix]),AUC_drop=a-auc(y,v[ix]),drone_logit_drop=float(delta[y].mean()) if y.any() else np.nan,negative_logit_drop=float(delta[~y].mean()) if (~y).any() else np.nan))
    return rows

def select_dsp(q,allowed):
    best=None
    for col in allowed:
        for sign in (1,-1):
            val=macro_auc(q,sign*q[col].to_numpy());key=(val,col,sign)
            if best is None or key>best:best=key
    require(best is not None and np.isfinite(best[0]),'No valid DSP selection');return best

def fuse_harmonic(cq,eq,col,sign):
    # Equal weight; reference scaling uses only calibration negatives.
    a=[];b=[];pars={};neg=cq.label.ne('drone').to_numpy()
    for name,direction in [(col,sign),('Harmonic',1)]:
        c=direction*cq[name].to_numpy(float);e=direction*eq[name].to_numpy(float);v=c[neg];q1,med,q3=np.quantile(v,[.25,.5,.75]);scale=max(float((q3-q1)/1.349),float(np.std(v))*.1,1e-9);pars[name]=[int(direction),float(med),scale];a.append(np.clip((c-med)/scale,-20,20));b.append(np.clip((e-med)/scale,-20,20))
    return np.mean(a,axis=0),np.mean(b,axis=0),pars

def cams(net,x,q,device):
    # Fixed first up to 12 windows from distinct groups per domain/label; no confidence selection.
    out=[]
    for (d,label),z in q.groupby(['domain','label']):
        ix=q.index.get_indexer(z.sort_values('filename').drop_duplicates('group_key').head(12).index)
        xx=torch.from_numpy(x[ix]).to(device).requires_grad_(True);s,e,h=net(xx,True);target=s if label=='drone' else -s
        g=torch.autograd.grad(target.sum(),h)[0];cam=(g.mean((2,3),keepdim=True)*h).sum(1,keepdim=True).relu();cam=TF.interpolate(cam,size=xx.shape[-2:],mode='bilinear',align_corners=False)[:,0];cam=cam/(cam.amax((1,2),keepdim=True)+1e-12)
        out.append((d,label,cam.detach().cpu().numpy().mean(0),x[ix,0].mean(0)))
    return out

def ranks_corr(x,y):
    a=rankdata(x,axis=0);b=rankdata(y,axis=0);a=a-a.mean(0);b=b-b.mean(0);return (a.T@b)/np.maximum(np.sqrt((a*a).sum(0)[:,None]*(b*b).sum(0)[None,:]),1e-12)

def correlations(q,emb,s):
    cols=CAND+['rms_dbfs','spectral_flatness']+BASE;rows=[]
    for (d,label),z in q.groupby(['domain','label']):
        if len(z)<3:continue
        ix=q.index.get_indexer(z.index);v=ranks_corr(z[cols].to_numpy(),np.column_stack([s[ix],emb[ix]]))
        for j,c in enumerate(cols):
            k=int(np.argmax(np.abs(v[j,1:])));rows.append(dict(domain=d,label=label,concept=c,logit_spearman=float(v[j,0]),max_abs_embedding_spearman=float(abs(v[j,k+1])),embedding_unit=k,windows=len(z)))
    return rows

def domain_probe(ca,ev,ec,ee):
    rows=[]
    for label in sorted(ca.label.unique()):
        # Within binary label, not a class-composition proxy; recording-group-disjoint.
        a=ca.label.eq(label).to_numpy(dtype=bool)
        b=ev.label.eq(label).to_numpy(dtype=bool)
        classes=sorted(set(ca.loc[a,'domain']) & set(ev.loc[b,'domain']))
        # Pandas Copy-on-Write may expose read-only NumPy views.
        a=a & ca.domain.isin(classes).to_numpy(dtype=bool)
        b=b & ev.domain.isin(classes).to_numpy(dtype=bool)
        if len(classes)<2:continue
        model=LogisticRegression(max_iter=500,class_weight='balanced').fit(ec[a],ca.loc[a,'domain']);p=model.predict(ee[b]);rows.append(dict(label=label,domains=len(classes),balanced_accuracy=float(balanced_accuracy_score(ev.loc[b,'domain'],p)),chance=1/len(classes),windows=int(b.sum())))
    return rows

def run(q,maps,out,epochs,device,only=None):
    allm=[];allp=[];allattr=[];allcorr=[];allprobe=[];allselect=[];allhist=[];splits=[];t0=time.perf_counter();camsets={};filters={};embplot={}
    for rep,x in maps.items():
        for si,(name,protocol,tr,ca,ev) in enumerate(partitions(q)):
            if only is not None and name not in only:continue
            validate_split(q,tr,ca,ev);tag=rep+'__'+name;print(f'{tag}: train {len(tr)}, calibration {len(ca)}, evaluation {len(ev)}',flush=True)
            trainq=q.iloc[tr];cq=q.iloc[ca];eq=q.iloc[ev];net,hist=train(x,q,tr,epochs,device,SEED+si);allhist.extend(dict(model=tag,epoch=i+1,loss=v) for i,v in enumerate(hist))
            torch.save(net.state_dict(),out/(tag+'.pt'))
            sc,ec=infer(net,x[ca],device);se,ee=infer(net,x[ev],device);ref=np.median(x[tr],axis=(0,3),keepdims=True).astype(np.float32)
            _,ac=occlude(net,x[ca],device,FREQ[rep],ref);_,ae=occlude(net,x[ev],device,FREQ[rep],ref)
            for role,z,s,alt in [('calibration',cq,sc,ac),('evaluation',eq,se,ae)]:allattr.extend(dict(model=tag,representation=rep,protocol=protocol,role=role,**r) for r in attribution(z,s,alt))
            # Rank bands by mean source-calibration discrimination loss under occlusion.
            ranks=sorted([(macro_auc(cq,sc)-macro_auc(cq,ac[b]),b) for b in BN if b in ac],reverse=True);chosen=[b for _,b in ranks[:2]]
            guided=select_dsp(cq,[c for c in CAND if c.split(':')[0] in chosen]);control=select_dsp(cq,CAND)
            for arm,(val,col,sign) in [('CNN_guided_DSP',guided),('DSP_only_selection',control)]:allselect.append(dict(model=tag,arm=arm,concept=col,sign=sign,calibration_macro_AUC=val,guided_bands=';'.join(chosen),band_rank=json.dumps(ranks)))
            scores={'CNN':(sc,se),**{k:(cq[k].to_numpy(),eq[k].to_numpy()) for k in BASE},**{k+'_frozen':(cq[k].to_numpy(),eq[k].to_numpy()) for k in BASE}}
            for arm,(_,col,sign) in [('CNN_guided_DSP',guided),('DSP_only_selection',control)]:
                scores[arm]=(sign*cq[col].to_numpy(),sign*eq[col].to_numpy())
                cs,es,pars=fuse_harmonic(cq,eq,col,sign);scores[arm+'_plus_harmonic']=(cs,es);allselect.append(dict(model=tag,arm=arm+'_plus_harmonic',concept=col,sign=sign,calibration_macro_AUC=macro_auc(cq,cs),guided_bands=';'.join(chosen),band_rank=json.dumps(ranks),normalization=json.dumps(pars)))
            for arm,(cs,es) in scores.items():
                th=0.0 if arm.endswith('_frozen') else threshold(cq,cs)
                for dom,z in eq.groupby('domain'):
                    ii=eq.index.get_indexer(z.index);allm.append(dict(model=tag,representation=rep,protocol=protocol,domain=dom,arm=arm,**metrics(z,es[ii],th)))
                d=eq[['domain','filename','group','label','stratum','fold']].copy();d['model']=tag;d['representation']=rep;d['protocol']=protocol;d['arm']=arm;d['score']=es;d['threshold']=th;d['decision']=es>th;allp.append(d)
            # Within-label correlations on held evaluation data, exploratory only.
            allcorr.extend(dict(model=tag,**r) for r in correlations(eq,ee,se))
            if protocol=='pooled':allprobe.extend(dict(model=tag,**r) for r in domain_probe(cq,eq,ec,ee))
            if name=='pooled_fold0':
                camsets[rep]=cams(net,x[ev],eq,device);filters[rep]=net.c1.weight.detach().cpu().numpy()[:,0];pca=PCA(n_components=2).fit(ec);embplot[rep]=(pca.transform(ee),eq.copy())
            splits.append(dict(model=tag,train_groups=sorted(set(trainq.group_key)),calibration_groups=sorted(set(cq.group_key)),evaluation_groups=sorted(set(eq.group_key)),train_windows=len(tr),calibration_windows=len(ca),evaluation_windows=len(ev)))
            print(f'  loss {hist[-1]:.4f}; CNN cal macro AUC {macro_auc(cq,sc):.3f}; guided {guided[1]} ({guided[2]:+d}); elapsed {time.perf_counter()-t0:.1f}s',flush=True)
    tabs={k:pd.DataFrame(v) for k,v in [('metrics_by_model',allm),('occlusion',allattr),('concept_associations',allcorr),('domain_probe',allprobe),('feature_selection',allselect),('training_loss',allhist)]};tabs['predictions']=pd.concat(allp,ignore_index=True);write(out/'splits.json',splits)
    # Fold-wise AUC weighted by positive-negative pairs, PD/PFA pooled across held folds.
    agg=[]
    for (rep,protocol,dom,arm),z in tabs['metrics_by_model'].groupby(['representation','protocol','domain','arm']):
        p=tabs['predictions'];p=p[(p.representation==rep)&(p.protocol==protocol)&(p.domain==dom)&(p.arm==arm)];require(not p.filename.duplicated().any(),'Duplicate evaluation prediction')
        y=p.label.eq('drone').to_numpy();dec=p.decision.to_numpy(bool);pd_=float(dec[y].mean()) if y.any() else np.nan;pf=float(dec[~y].mean()) if (~y).any() else np.nan
        aa=[];ww=[]
        for _,v in p.groupby('model'):
            yy=v.label.eq('drone').to_numpy();w=int(yy.sum()*(~yy).sum())
            if w:aa.append(auc(yy,v.score));ww.append(w)
        agg.append(dict(representation=rep,protocol=protocol,domain=dom,arm=arm,windows=len(p),groups=p.group.nunique(),PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,AUC_fold_weighted=float(np.average(aa,weights=ww)) if ww else np.nan))
    tabs['summary_metrics']=pd.DataFrame(agg)
    p=tabs['predictions'];conditions=[];boot=[];rng=np.random.default_rng(SEED)
    for (rep,protocol,dom,arm,st),z in p.groupby(['representation','protocol','domain','arm','stratum']):
        conditions.append(dict(representation=rep,protocol=protocol,domain=dom,arm=arm,stratum=st,windows=len(z),groups=z.group.nunique(),positive_rate=float(z.decision.mean())))
    tabs['condition_rates']=pd.DataFrame(conditions)
    # Paired cluster bootstrap of the held prediction set; within-fold AUC only,
    # avoids mixing differently calibrated or oriented scores across CNN fits.
    for (rep,protocol,dom),z in p.groupby(['representation','protocol','domain']):
        wide=z.pivot(index=['model','filename','group','label'],columns='arm',values='score').reset_index()
        if wide.label.eq('drone').nunique()<2:continue
        y=wide.label.eq('drone').to_numpy();groups=[v.index.to_numpy() for _,v in wide.groupby('group')];fold=wide.model.to_numpy()
        def delta(ix,a,b):
            yy=y[ix];aa=[];ww=[]
            for k in np.unique(fold[ix]):
                j=ix[fold[ix]==k];v=y[j];w=int(v.sum()*(~v).sum())
                if w:aa.append(auc(v,a[j])-auc(v,b[j]));ww.append(w)
            return float(np.average(aa,weights=ww)) if ww else np.nan
        draws=[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]) for _ in range(250)]
        for aa,bb in [('CNN_guided_DSP','DSP_only_selection'),('CNN_guided_DSP','Harmonic'),('CNN_guided_DSP_plus_harmonic','DSP_only_selection_plus_harmonic'),('CNN_guided_DSP_plus_harmonic','Harmonic'),('CNN','Harmonic')]:
            a=wide[aa].to_numpy();b=wide[bb].to_numpy();v=np.array([delta(ix,a,b) for ix in draws]);v=v[np.isfinite(v)];lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan);boot.append(dict(representation=rep,protocol=protocol,domain=dom,arm=aa,reference=bb,delta=delta(np.arange(len(wide)),a,b),lo=lo,hi=hi,valid_replicates=len(v),groups=len(groups)))
    tabs['paired_group_bootstrap']=pd.DataFrame(boot)
    for k,v in tabs.items():v.to_csv(out/(k+'.csv'),index=False)
    figures(tabs,camsets,filters,embplot,out);return tabs

def save(fig,out,name):fig.savefig(out/name,dpi=130,bbox_inches='tight');plt.close(fig)

def figures(t,camsets,filters,embplot,out):
    a=t['summary_metrics'];arms=['CNN','CNN_guided_DSP','DSP_only_selection','CNN_guided_DSP_plus_harmonic','DSP_only_selection_plus_harmonic']+BASE
    fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained',squeeze=False)
    for col,rep in enumerate(FREQ):
        for row,protocol in enumerate(['pooled','leave_domain_out']):
            p=a[(a.representation==rep)&(a.protocol==protocol)].pivot(index='arm',columns='domain',values='AUC_fold_weighted').reindex(index=arms,columns=DOMAINS);im=ax[row,col].imshow(p,vmin=0,vmax=1,aspect='auto');ax[row,col].set(xticks=range(5),xticklabels=DOMAINS,yticks=range(len(arms)),yticklabels=arms,title=f'{rep} | {protocol} | AUC');
            for i,j in np.ndindex(p.shape):ax[row,col].text(j,i,'N/A' if pd.isna(p.iloc[i,j]) else f'{p.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax);save(fig,out,'01_auc.png')
    fig,ax=plt.subplots(2,2,figsize=(16,9),layout='constrained',squeeze=False)
    for i,rep in enumerate(FREQ):
        for j,metric in enumerate(['PD','PFA']):
            z=a[(a.representation==rep)&(a.protocol=='leave_domain_out')];p=z.pivot(index='domain',columns='arm',values=metric).reindex(index=DOMAINS,columns=arms);p.plot.bar(ax=ax[i,j],ylim=(0,1),title=f'{rep} | held-domain {metric}',rot=15);ax[i,j].legend(fontsize=7)
            if metric=='PFA':ax[i,j].axhline(.05,ls=':',color='gray')
    save(fig,out,'02_operating_points.png')
    fig,ax=plt.subplots(2,2,figsize=(16,9),layout='constrained',squeeze=False)
    for i,rep in enumerate(FREQ):
        for j,protocol in enumerate(['pooled','leave_domain_out']):
            z=t['occlusion'];z=z[(z.representation==rep)&(z.protocol==protocol)&(z.role=='evaluation')];p=z.pivot_table(index='intervention',columns='domain',values='AUC_drop',aggfunc='mean').reindex(columns=BINARY);im=ax[i,j].imshow(p,vmin=-.4,vmax=.4,cmap='coolwarm',aspect='auto');ax[i,j].set(xticks=range(4),xticklabels=BINARY,yticks=range(len(p)),yticklabels=p.index,title=f'{rep} | {protocol} | AUC drop')
    fig.colorbar(im,ax=ax);save(fig,out,'03_interventions.png')
    fig,ax=plt.subplots(2,12,figsize=(16,4),layout='constrained',squeeze=False)
    for i,rep in enumerate(FREQ):
        for j in range(12):
            if rep in filters:ax[i,j].imshow(filters[rep][j],cmap='coolwarm',aspect='auto');ax[i,j].set_title(f'{rep} {j}',fontsize=8)
            ax[i,j].axis('off')
    save(fig,out,'04_first_layer_filters.png')
    for rep,cs in camsets.items():
        fig,ax=plt.subplots(len(cs),2,figsize=(9,2*len(cs)),layout='constrained',squeeze=False)
        for i,(d,l,cam,inp) in enumerate(cs):
            for j,(im,title) in enumerate([(inp,'mean input'),(cam,'mean class CAM')]):ax[i,j].imshow(im,origin='lower',aspect='auto',cmap='magma');ax[i,j].set_title(f'{d} {l} | {title}');ax[i,j].set_ylabel('frequency bin');ax[i,j].set_xlabel('frame')
        save(fig,out,'05_cam_'+rep+'.png')
    fig,ax=plt.subplots(2,2,figsize=(12,9),layout='constrained',squeeze=False)
    for i,rep in enumerate(FREQ):
        if rep not in embplot:continue
        e,q=embplot[rep]
        for j,col in enumerate(['domain','label']):
            for k,z in q.groupby(col):ii=q.index.get_indexer(z.index);ax[i,j].scatter(e[ii,0],e[ii,1],s=7,alpha=.5,label=k)
            ax[i,j].set_title(rep+' | held embedding by '+col);ax[i,j].legend(fontsize=8);ax[i,j].set(xlabel='PC1',ylabel='PC2')
    save(fig,out,'06_embeddings.png')
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained',squeeze=False)
    p=t['domain_probe']
    if len(p):
        p=p.assign(rep=p.model.str.split('__').str[0]);p.groupby(['rep','label']).balanced_accuracy.mean().unstack().plot.bar(ax=ax[0,0],ylim=(0,1),title='Within-label held-group domain probe',rot=0);p.groupby(['rep','label']).chance.mean().unstack().plot.bar(ax=ax[0,1],ylim=(0,1),title='Probe chance reference',rot=0)
    save(fig,out,'07_domain_probe.png')
    fig,ax=plt.subplots(1,2,figsize=(14,7),layout='constrained',squeeze=False)
    r=t['concept_associations'];r=r.assign(rep=r.model.str.split('__').str[0]);
    for i,rep in enumerate(FREQ):
        z=r[r.rep==rep];p=z.pivot_table(index='concept',columns='domain',values='logit_spearman',aggfunc='mean').reindex(columns=DOMAINS);im=ax[0,i].imshow(p,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto');ax[0,i].set(xticks=range(5),xticklabels=DOMAINS,yticks=range(len(p)),yticklabels=p.index,title=f'{rep} | within-label logit correlation');ax[0,i].tick_params(labelsize=7)
    fig.colorbar(im,ax=ax);save(fig,out,'08_concepts.png')

def selftest():
    import tempfile
    rng=np.random.default_rng(SEED);rows=[];maps={k:[] for k in FREQ};t=np.arange(FS)/FS
    for d in DOMAINS:
        for f in range(3):
            for label in (['drone'] if d=='DDL' else ['drone','background']):
                for n in range(2):
                    x=rng.normal(0,.01,FS)+(0.02*np.sin(2*np.pi*190*t) if label=='drone' else 0);m,c=maps_and_concepts(x);row=dict(domain=d,filename=f'{d}_{f}_{label}_{n}',group=f'{f}_{label}',group_key=f'{d}|{f}_{label}',fold=f,label=label,stratum=label,V1=float(label=='drone'),Harmonic=float(label=='drone'),high_original=float(label=='drone'),**c);rows.append(row)
                    for k in maps:maps[k].append(m[k])
    q=pd.DataFrame(rows);maps={k:np.stack(v)[:,None] for k,v in maps.items()};require(auc([0,1],[1,1])==.5,'Tied AUC');require(np.isnan(auc([1,1],[1,2])),'Positive only AUC')
    require(np.isfinite(list(maps_and_concepts(np.zeros(FS))[1].values())).all(),'Silence')
    for _,_,tr,ca,ev in partitions(q):validate_split(q,tr,ca,ev)
    with tempfile.TemporaryDirectory() as td:
        a=run(q,maps,Path(td),1,'cpu',only={'pooled_fold0','held_SEU','held_DDL'});require(len(a['predictions'])>0 and len(list(Path(td).glob('*.png')))==9,'Outputs missing');require(a['summary_metrics'].query("domain=='DDL'").AUC_fold_weighted.isna().all(),'DDL AUC not N/A')
    print('Synthetic end-to-end: STFT, Mel, group splits, class/domain weights, training, calibration, occlusion, CAM, embeddings, feature selection, DDL and all figures: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--device',choices=['cpu','cuda','auto'],default='auto');ap.add_argument('--selftest',action='store_true');ap.add_argument('--out',type=Path,default=OUT);args=ap.parse_args();require(args.epochs>0 and args.threads>0,'Invalid epochs/threads');torch.set_num_threads(args.threads)
    if args.selftest:selftest();return
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device;require(device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');start=time.perf_counter();out=args.out.resolve();require(not out.exists() or not any(out.iterdir()),'Output folder not empty: use --out results/cnn_feature_discovery_retry to preserve prior results');out.mkdir(parents=True,exist_ok=True)
    q,maps,h=load_real();q.to_csv(out/'feature_inventory.csv',index=False);tabs=run(q,maps,out,args.epochs,device)
    for p,s in h.items():require(sha(p)==s,'Original input changed '+str(p))
    proto=dict(scope='Exploratory; all five archives previously examined; not a new independent test',seed=SEED,epochs=args.epochs,device=device,torch=torch.__version__,python=sys.version,platform=platform.platform(),fs=FS,nfft=NFFT,hop=HOP,frequency_bands=BANDS,training='fixed epochs; class, domain within class and group within domain/class balanced weighted sampling; DDL positive-only auxiliary; no model selection by evaluation',splits='pooled three held-group rotations, one source fold train and one calibrate; LODO source folds 1/2 train, fold 0 calibrate, entire target held; DDL positive-only metrics',calibration='worst negative domain/stratum empirical 95% cutoff, strict >; no guarantee held PFA; *_frozen arms use original zero margin threshold',interpretation='CAM and occlusion associations, not causal physical attribution; time shuffle and approximate digital gain stress; DSP candidates selected only on calibration data; no target calibration in held-domain arm; fixed equal-weight candidate plus harmonic fusion uses calibration-negative robust scaling only',inputs={str(p):s for p,s in h.items()},elapsed_seconds=time.perf_counter()-start)
    (out/'summary.txt').write_text(tabs['summary_metrics'].round(4).to_string(index=False)+'\n\nFEATURE SELECTION\n'+tabs['feature_selection'].drop(columns='band_rank').to_string(index=False),encoding='utf-8');proto['outputs']={p.name:sha(p) for p in out.iterdir() if p.is_file()};write(out/'protocol.json',proto)
    with zipfile.ZipFile(out/'review_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ('.png','.csv','.json','.txt') and p.name not in ('predictions.csv','feature_inventory.csv'):z.write(p,p.name)
    print('\n'+(out/'summary.txt').read_text(encoding='utf-8'));print(f'\nSaved {out}; elapsed {time.perf_counter()-start:.1f}s. Original inputs unchanged.',flush=True)

if __name__=='__main__':main()
