"""Matched spectral/periodicity CNNs. ITU training-only post-test extension.
Requires unchanged train_cnn_baseline, optimize_cnn_training, compare_cnn_representations,
optimize_cnn_architecture and the completed architecture results. Run in project root.
"""
import argparse, hashlib, io, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import train_cnn_baseline as b
import optimize_cnn_training as o
import optimize_cnn_architecture as a

ROOT=b.ROOT; SRC=a.OUT; OUT=ROOT/'results/ml_cnn_dual_representations'
SETTINGS={'FilteredACF':('filtered',), 'MelMel':('mel','mel'),
          'MelRawACF':('mel','raw'), 'MelFilteredACF':('mel','filtered')}
REFERENCES=('K7x3','Depth4','K3x3_seed2')
POLICIES={'cal4':(.04,None),'cal2':(.02,None),'group4':(.04,.04)}
LAGS=np.arange(3,131); SOS=butter(4,[80,1500],btype='bandpass',fs=b.FS,output='sos')
req=b.require

def acf(x,filtered=False):
    req(x.shape==(b.FS,) and np.isfinite(x).all(),'Invalid waveform')
    if filtered:x=sosfiltfilt(SOS,x)
    frames=np.lib.stride_tricks.sliding_window_view(x,b.N)[::b.H]
    z=frames-frames.mean(1,keepdims=True)
    q=np.fft.irfft(abs(np.fft.rfft(z,n=2*b.N,axis=1))**2,n=2*b.N,axis=1)
    v=np.divide(q[:,LAGS],q[:,0,None],out=np.zeros((len(z),len(LAGS))),where=q[:,0,None]>1e-12).T
    req(v.shape==(b.M,b.FRAMES) and np.isfinite(v).all() and np.max(abs(v))<=1+1e-8,'Invalid ACF')
    return v.astype(np.float32)

def network(reps):
    if len(reps)==1:return a.network(a.SETTINGS['K7x3'])
    return Dual()

class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders=nn.ModuleList([a.network(a.SETTINGS['K7x3']).features for _ in range(2)])
        self.pool=nn.AdaptiveAvgPool2d((4,2))
        self.head=nn.Sequential(nn.Linear(512,32),nn.ReLU(),nn.Dropout(.4),nn.Linear(32,1))
    def forward(self,x):
        z=[self.pool(m(x[:,i:i+1])).flatten(1) for i,m in enumerate(self.encoders)]
        return self.head(torch.cat(z,dim=1)).squeeze(1)

def tensor(X,reps,mask,stats):
    return torch.from_numpy(np.stack([(X[r][mask]-stats[r][0])/stats[r][1] for r in reps],axis=1).astype(np.float32,copy=False))

def fit(X,y,g,fi,ca,he,reps,device,seed,epochs=b.EPOCHS,verbose=True):
    req(np.all(fi.astype(int)+ca.astype(int)+he.astype(int)==1),'Mask leakage')
    sets=[set(g[m]) for m in (fi,ca,he)];req(not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]),'Group leakage')
    torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    stats={}
    for r in dict.fromkeys(reps):
        z=X[r][fi];stats[r]=[float(z.mean(dtype=np.float64)),max(float(z.std(dtype=np.float64)),1e-6)]
    xf,xc,xh=[tensor(X,reps,m,stats) for m in (fi,ca,he)]
    yf=torch.from_numpy(y[fi].astype(np.float32));wf=torch.from_numpy(o.weights(y[fi],g[fi],False));yc=torch.from_numpy(y[ca].astype(np.float32))
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((~y[fi]).sum()/y[fi].sum())))
    model=network(reps).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loader=DataLoader(TensorDataset(xf,yf,wf),batch_size=b.BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    hist=[]
    for e in range(1,epochs+1):
        model.train();total=0.
        for x,t,w in loader:
            x,t,w=x.to(device),t.to(device),w.to(device);opt.zero_grad();v=(nn.functional.binary_cross_entropy_with_logits(model(x),t,reduction='none')*w).mean();v.backward();opt.step();total+=float(v.detach())*len(t)
        cs=b.score(model,xc,device);hist.append(dict(epoch=e,fit_loss=total/len(yf),cal_loss=float(loss(torch.from_numpy(cs),yc)),cal_auc=float(roc_auc_score(y[ca],cs))))
        if verbose and e in (1,4,8,epochs):print(f'  epoch {e}/{epochs}: fit={hist[-1]["fit_loss"]:.4f} cal AUC={hist[-1]["cal_auc"]:.4f}',flush=True)
    hs=b.score(model,xh,device);req(np.isfinite(cs).all() and np.isfinite(hs).all(),'Nonfinite logits')
    return model.cpu(),stats,cs,hs,hist

def self_test():
    t=np.arange(b.FS)/b.FS;x=.2*np.sin(2*np.pi*220*t)
    for filtered in (False,True):
        z=acf(x,filtered);req(np.all(acf(np.zeros(b.FS),filtered)==0),'Silence');req(abs(np.argmax(z[50:].mean(1))+LAGS[50]-100)<=2,'Tone lag');req(np.allclose(z,acf(x*.5,filtered),atol=1e-5),'Gain invariance')
    import compare_cnn_representations as r
    req(np.array_equal(acf(x),r.representations(x)['acf']),'Raw ACF parity')
    mixed=x+.5*np.sin(2*np.pi*40*t);raw=acf(mixed);filt=acf(mixed,True);req(np.mean(abs(filt-acf(x,True)))<np.mean(abs(raw-acf(x))), 'Bandpass control')
    y=np.tile([False,True],12);f=np.repeat([1,2,3],8);g=np.array([f'{k}_{int(v)}' for k,v in zip(f,y)]);rng=np.random.default_rng(42);X={k:rng.normal(size=(24,b.M,b.FRAMES)).astype(np.float32) for k in ('mel','raw','filtered')};dev=torch.device('cpu')
    for reps in SETTINGS.values():req(network(reps)(torch.zeros(2,len(reps),b.M,b.FRAMES)).shape==(2,),'Output shape')
    reps=SETTINGS['MelFilteredACF'];m,s,cs,hs,h=fit(X,y,g,f==1,f==2,f==3,reps,dev,42,1,False)
    req(np.array_equal(hs,b.score(m,tensor(X,reps,f==3,s),dev)),'Inference parity')
    X2={k:v.copy() for k,v in X.items()};[v.__setitem__(f==3,v[f==3]+100) for v in X2.values()];y2=y.copy();y2[f==3]=~y2[f==3]
    m2,s2,cs2,_,_=fit(X2,y2,g,f==1,f==2,f==3,reps,dev,42,1,False)
    req(s==s2 and np.array_equal(cs,cs2) and all(torch.equal(v,m2.state_dict()[k]) for k,v in m.state_dict().items()),'Held leakage')
    y3=y.copy();y3[f==1]=~y3[f==1];m3,*_=fit(X,y3,g,f==1,f==2,f==3,reps,dev,42,1,False)
    req(any(not torch.equal(v,m3.state_dict()[k]) for k,v in m.state_dict().items()),'Fit labels do not affect weights')
    req(o.cut(np.array([2.,2.,1.]),.2)==2.,'Strict ties')
    print('Dual CNN checks (raw ACF parity, filtering, lag, gain, shapes, GT/held isolation, inference): PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args();torch.set_num_threads(4);self_test()
    if args.self_test:return
    req(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');device=torch.device(args.device);start=time.perf_counter();cpu=time.process_time()
    prior=json.loads((SRC/'protocol.json').read_text());req(all(b.sha(ROOT/p)==v for p,v in prior['hashes'].items()),'Prior source hashes changed')
    paths=[Path(__file__).resolve(),SRC/'protocol.json',SRC/'outer_decisions.csv',SRC/'logits.csv',SRC/'metrics.csv',SRC/'learning_curves.csv',*(ROOT/p for p in prior['hashes']),*(SRC/f'{n}_fold_{k}.pt' for n in REFERENCES for k in range(1,6))]
    hashes={str(p.relative_to(ROOT)):b.sha(p) for p in paths}
    proto=json.loads(json.dumps(dict(hashes=hashes,settings=SETTINGS,policies=POLICIES,refs=REFERENCES,epochs=b.EPOCHS,seed=b.SEED,device=str(device),torch=str(torch.__version__),scope='post-test extension; training only; fixed controls; no final fit')))
    if OUT.exists():req(args.resume and json.loads((OUT/'protocol.json').read_text())==proto,'Use --resume with identical protocol')
    else:OUT.mkdir(parents=True);(OUT/'protocol.json').write_text(json.dumps(proto,indent=2))
    d,mel=b.load();saved=pd.read_csv(SRC/'outer_decisions.csv').sort_values('filename').reset_index(drop=True);req(d.equals(saved[d.columns]),'Prior audio/fold parity')
    X={'mel':mel,'raw':np.empty_like(mel),'filtered':np.empty_like(mel)}
    for i,row in enumerate(d.itertuples()):
        raw=(b.AUDIO/row.filename).read_bytes();req(hashlib.sha256(raw).hexdigest()==row.audio_sha256,'Audio changed');fs,x=wavfile.read(io.BytesIO(raw));req(fs==b.FS and x.dtype==np.int16 and x.shape==(b.FS,),'Bad WAV');x=x.astype(np.float64)/32768
        X['raw'][i]=acf(x);X['filtered'][i]=acf(x,True)
        if (i+1)%400==0 or i+1==len(d):print(f'ACF maps {i+1}/{len(d)}',flush=True)
    y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);old=pd.read_csv(SRC/'logits.csv');hist0=pd.read_csv(SRC/'learning_curves.csv');oldmet=pd.read_csv(SRC/'metrics.csv')
    decisions={};folds=[];hist=[];scores=[];rocs=[];params={};times=[]
    for name in (*REFERENCES,*SETTINGS):
        reps=SETTINGS.get(name,('mel',));params[name]=int(oldmet.loc[oldmet.model==name,'parameters'].iloc[0]) if name in REFERENCES else sum(p.numel() for p in network(reps).parameters());print(f'\n{name}: {reps}, {params[name]} parameters',flush=True)
        for policy in POLICIES:decisions[name,policy]=np.zeros(len(d),bool)
        for k in range(1,6):
            he=f==k;cid=k%5+1;ca=f==cid;fi=~(he|ca);path=OUT/f'{name}_fold_{k}.pt';t0=time.perf_counter();c0=time.process_time();print(f' held {k}/5, calibration {cid}',flush=True)
            if name in REFERENCES:
                ck=torch.load(SRC/f'{name}_fold_{k}.pt',map_location='cpu',weights_only=True);req(ck['name']==name and ck['held_fold']==k and ck['cal_fold']==cid,'Prior checkpoint identity');m=a.network(a.SETTINGS[name]);m.load_state_dict(ck['state_dict']);stats={'mel':[ck['center'],ck['scale']]};cs,hs=[b.score(m.to(device),tensor(X,reps,mask,stats),device) for mask in (ca,he)];m.cpu()
                for role,mask,z in [('calibration',ca,cs),('held',he,hs)]:
                    q=old[(old.model==name)&(old.outer_fold==k)&(old.role==role)].set_index('filename');req(q.index.is_unique and set(q.index)==set(d.filename[mask]),'Prior logit IDs');req(np.allclose(z,q.loc[d.filename[mask],'logit'].to_numpy(),atol=.002,rtol=.0001),'Prior logit parity')
                cs,hs=ck['cal_logits'].numpy(),ck['held_logits'].numpy();h=hist0[(hist0.model==name)&(hist0.outer_fold==k)][['epoch','fit_loss','cal_loss','cal_auc']].to_dict('records')
            elif path.exists():
                ck=torch.load(path,map_location='cpu',weights_only=True);req(ck['name']==name and ck['held_fold']==k and ck['cal_fold']==cid and ck['reps']==list(reps),'Resume identity');m=network(reps);m.load_state_dict(ck['state_dict']);stats=ck['stats'];h=ck['history'];cs,hs=[b.score(m.to(device),tensor(X,reps,mask,stats),device) for mask in (ca,he)];m.cpu();req(np.allclose(cs,ck['cal_logits'].numpy(),atol=.002,rtol=.0001) and np.allclose(hs,ck['held_logits'].numpy(),atol=.002,rtol=.0001),'Resume inference parity');cs,hs=ck['cal_logits'].numpy(),ck['held_logits'].numpy();print('  resumed completed fold',flush=True)
            else:m,stats,cs,hs,h=fit(X,y,g,fi,ca,he,reps,device,b.SEED+k)
            for r,(c,sd) in stats.items():req(np.isclose(c,X[r][fi].mean(dtype=np.float64),atol=1e-5) and np.isclose(sd,max(float(X[r][fi].std(dtype=np.float64)),1e-6),atol=1e-5),'Fit normalization mismatch')
            auc=roc_auc_score(y[he],hs);pauc=roc_auc_score(y[he],hs,max_fpr=.05);fa,pd_,_=roc_curve(y[he],hs);rocs.append((name,fa,pd_));thresholds={}
            for policy,(limit,cap) in POLICIES.items():
                t=o.calibrate(cs,y[ca],g[ca],limit,cap);p=hs>t;thresholds[policy]=t;decisions[name,policy][he]=p
                if name in REFERENCES:req(np.array_equal(p,saved[f'{name}:{policy}'].to_numpy()[he]),'Prior decision mismatch')
                folds.append(dict(model=name,policy=policy,outer_fold=k,cal_fold=cid,threshold=t,cal_PFA=float(np.mean(cs[~y[ca]]>t)),AUC=auc,pAUC=pauc,**b.metrics(y[he],p,g[he])))
            hist.extend(dict(model=name,outer_fold=k,**v) for v in h)
            for role,mask,z in [('calibration',ca,cs),('held',he,hs)]:scores.extend(dict(model=name,outer_fold=k,role=role,filename=d.filename.iloc[i],label=d.label.iloc[i],group=g[i],logit=float(v)) for i,v in zip(np.flatnonzero(mask),z))
            if name in SETTINGS and not path.exists():
                tmp=path.with_suffix('.tmp');torch.save(dict(state_dict=m.state_dict(),name=name,reps=list(reps),stats=stats,held_fold=k,cal_fold=cid,thresholds=thresholds,history=h,cal_logits=torch.from_numpy(cs.copy()),held_logits=torch.from_numpy(hs.copy())),tmp);tmp.replace(path)
            times.append(dict(model=name,outer_fold=k,wall_seconds=time.perf_counter()-t0,process_CPU_seconds=time.process_time()-c0))
    ff=pd.DataFrame(folds);metrics=[];groups=[];pairs=[]
    for (name,policy),p in decisions.items():
        q=b.metrics(y,p,g);metrics.append(dict(model=name,policy=policy,parameters=params[name],**q,mean_pAUC=ff[(ff.model==name)&(ff.policy==policy)].pAUC.mean(),pooled_ok=q['PFA']<=.05,worst_ok=q['worst_PFA']<=.10))
        for refname in ('K7x3','MelMel','Depth4'):
            ref=decisions[refname,policy];pairs.append(dict(model=name,reference=refname,policy=policy,recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum()),removed_FP=int((~y&ref&~p).sum())))
        for k in np.unique(g):
            mask=g==k;groups.append(dict(model=name,policy=policy,group=k,label=d.label[mask].iloc[0],clips=int(mask.sum()),rate=float(p[mask].mean())))
    req(all(b.sha(ROOT/p)==v for p,v in hashes.items()),'Source changed');mm=pd.DataFrame(metrics);gg=pd.DataFrame(groups);hh=pd.DataFrame(hist);pp=pd.DataFrame(pairs)
    for name,tab in [('metrics',mm),('group_rates',gg),('fold_metrics',ff),('learning_curves',hh),('logits',pd.DataFrame(scores)),('timing',pd.DataFrame(times)),('paired_changes',pp)]:tab.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d,pd.DataFrame({f'{n}:{p}':v for (n,p),v in decisions.items()})],axis=1).to_csv(OUT/'outer_decisions.csv',index=False)
    cols=['model','policy','parameters','PD','PFA','FN','FP','worst_PD','worst_PFA','mean_pAUC','pooled_ok','worst_ok'];print('\nMATCHED CAL2\n'+mm[mm.policy=='cal2'][cols].round(4).to_string(index=False));print('\nALL FIXED CONTROLS\n'+mm[cols].round(4).to_string(index=False));print('\nPAIRED VS MATCHED DUAL MEL CONTROL (CAL2)\n'+pp[(pp.reference=='MelMel')&(pp.policy=='cal2')&pp.model.isin(SETTINGS)].drop(columns=['reference','policy']).to_string(index=False));print('\nB01 / B02 / D14 (CAL2)\n'+gg[(gg.policy=='cal2')&gg.group.isin(['background_block_01','background_block_02','drone_interval_14'])].pivot(index='model',columns='group',values='rate').round(4).to_string());print(f'\nSaved {OUT}; invocation wall {time.perf_counter()-start:.1f}s; process CPU {time.process_time()-cpu:.1f}s. No validation/test audio or final fit.')
    plots(X,y,mm,gg,hh,rocs,not args.no_show)

def plots(X,y,mm,gg,hh,rocs,show):
    names=[*REFERENCES,*SETTINGS];fig,ax=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,i in zip(ax,[np.flatnonzero(y)[0],np.flatnonzero(~y)[0]]):
        for z,r in zip(row,('mel','raw','filtered')):
            im=z.imshow(X[r][i],origin='lower',aspect='auto',vmin=-120 if r=='mel' else -1,vmax=-40 if r=='mel' else 1);z.set(title=f'{r}: {"drone" if y[i] else "background"}',xlabel='Frame',ylabel='Mel band' if r=='mel' else 'Lag index (3–130 samples)');fig.colorbar(im,ax=z)
    fig.savefig(OUT/'01_representations.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained');markers={'cal4':'o','cal2':'s','group4':'v'}
    for j,name in enumerate(names,1):
        for row in mm[mm.model==name].itertuples():
            for z,x in zip(ax,[row.PFA,row.worst_PFA]):z.scatter(x*100,row.PD*100,c=f'C{j-1}',marker=markers[row.policy]);z.annotate(str(j),(x*100,row.PD*100),xytext=(4,3),textcoords='offset points',fontsize=8)
        ax[0].scatter([],[],c=f'C{j-1}',label=f'{j}: {name}')
    for p,m in markers.items():ax[1].scatter([],[],c='gray',marker=m,label=p)
    for z,l,lab in zip(ax,[5,10],['Pooled PFA [%]','Worst group PFA [%]']):z.axvline(l,c='k',ls='--');z.set(xlabel=lab,ylabel='PD [%]');z.grid(alpha=.2);z.legend(fontsize=8)
    fig.savefig(OUT/'02_operating_points.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained');grid=np.linspace(0,.1,201)
    for name in names:
        rr=[p[np.searchsorted(fa,grid,side='right')-1] for n,fa,p in rocs if n==name];ax[0].plot(grid*100,np.mean(rr,axis=0)*100,label=name);h=hh[hh.model==name].groupby('epoch').cal_loss.mean();ax[1].plot(h.index,h,label=name)
    ax[0].axvline(5,c='k',ls='--');ax[0].set(xlabel='PFA [%]',ylabel='Mean fold PD [%]',title='Held ROC: descriptive only');ax[1].set(xlabel='Epoch',ylabel='Calibration BCE');[z.legend(fontsize=8) for z in ax];fig.savefig(OUT/'03_roc_learning.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(15,7),layout='constrained')
    for z,label in zip(ax,['drone','background']):
        q=gg[(gg.policy=='cal2')&(gg.label==label)].pivot(index='group',columns='model',values='rate').reindex(columns=names);q.index=[i.split('_')[-1] for i in q.index];q.mul(100).plot.bar(ax=z);z.set(title=label,xlabel='Group',ylabel='Rate [%]');z.tick_params(axis='x',rotation=0);z.legend(ncol=3,fontsize=8)
        if label=='background':z.axhline(5,c='k',ls='--');z.axhline(10,c='k',ls=':')
    fig.savefig(OUT/'04_groups.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
