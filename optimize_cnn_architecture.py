"""Matched CNN architecture/FFT controls, ITU training only, post-test extension.
Requires unchanged train_cnn_baseline, optimize_cnn_training, compare_cnn_representations.
Run from project root. Completed folds are checkpointed and resumable.
"""
import argparse, hashlib, io, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import train_cnn_baseline as b
import optimize_cnn_training as o
import compare_cnn_representations as r

ROOT=b.ROOT; SRC=r.OUT; OUT=ROOT/'results/ml_cnn_architecture'
# (frequency kernel, time kernel, blocks, FFT, seed offset, reuse)
SETTINGS={
 'K3x3':(3,3,3,1024,0,'Mel3'), 'K5x3':(5,3,3,1024,0,None),
 'K7x3':(7,3,3,1024,0,'MelWide3'), 'K3x7':(3,7,3,1024,0,None),
 'K7x7':(7,7,3,1024,0,None), 'Depth4':(7,3,4,1024,0,None),
 'FFT2048':(7,3,3,2048,0,None), 'K3x3_seed2':(3,3,3,1024,1000,None),
 'K7x3_seed2':(7,3,3,1024,1000,None)}
POLICIES={'cal4':(.04,None),'cal2':(.02,None),'group4':(.04,.04)}

def req(ok,msg): b.require(ok,msg)

def frontend(n):
    # Same HTK bank edges, periodic Hann and physical power normalization as original.
    mel=lambda hz:2595*np.log10(1+hz/700)
    hz=lambda m:700*(10**(m/2595)-1)
    edges=hz(np.linspace(mel(0),mel(b.FS/2),b.M+2)); f=np.fft.rfftfreq(n,1/b.FS)
    w=np.maximum(0,np.minimum((f[None,:]-edges[:-2,None])/(edges[1:-1,None]-edges[:-2,None]),(edges[2:,None]-f[None,:])/(edges[2:,None]-edges[1:-1,None])))
    req(np.all(w.sum(1)>0),'Empty Mel filter')
    return w,np.hanning(n+1)[:-1]

def logmel(x,n,bank,win):
    req(x.shape==(b.FS,) and np.isfinite(x).all(),'Invalid waveform')
    fr=np.lib.stride_tricks.sliding_window_view(x,n)[::b.H]
    p=abs(np.fft.rfft(fr*win,axis=1))**2/(b.FS*np.sum(win**2));p[:,1:-1]*=2
    z=10*np.log10(np.maximum(bank@p.T*(b.FS/n),1e-12))
    req(z.shape==(b.M,(b.FS-n)//b.H+1) and np.isfinite(z).all(),'Bad spectrogram')
    return z.astype(np.float32)

def network(setting):
    kf,kt,depth,n,offset,reuse=setting
    m=b.CNN();m.head[4].p=.4
    # Preserve the original initialization path for 3x3 and 7x3 parity.
    if (kf,kt)!=(3,3):m.features[0]=nn.Conv2d(1,8,(kf,kt),padding=(kf//2,kt//2))
    if depth==4:
        m.features=nn.Sequential(*list(m.features.children()),nn.Conv2d(32,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2))
    return m

def fit(X,y,g,fi,ca,he,setting,device,seed,epochs=b.EPOCHS,verbose=True):
    req(np.all(fi.astype(int)+ca.astype(int)+he.astype(int)==1),'Mask leakage')
    gs=[set(g[m]) for m in (fi,ca,he)];req(not(gs[0]&gs[1] or gs[0]&gs[2] or gs[1]&gs[2]),'Group leakage')
    torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    c=float(X[fi].mean(dtype=np.float64));sd=max(float(X[fi].std(dtype=np.float64)),1e-6)
    xf,xc,xh=[r.tensor(X,m,c,sd) for m in (fi,ca,he)]
    yf=torch.from_numpy(y[fi].astype(np.float32));wf=torch.from_numpy(o.weights(y[fi],g[fi],False));yc=torch.from_numpy(y[ca].astype(np.float32))
    pos=float((~y[fi]).sum()/y[fi].sum());eval_loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos))
    model=network(setting).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loader=DataLoader(TensorDataset(xf,yf,wf),batch_size=b.BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    hist=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.
        for a,z,w in loader:
            a,z,w=a.to(device),z.to(device),w.to(device);opt.zero_grad();v=(nn.functional.binary_cross_entropy_with_logits(model(a),z,reduction='none')*w).mean();v.backward();opt.step();total+=float(v.detach())*len(z)
        cs=b.score(model,xc,device)
        hist.append(dict(epoch=epoch,fit_loss=total/len(yf),cal_loss=float(eval_loss(torch.from_numpy(cs),yc)),cal_auc=float(roc_auc_score(y[ca],cs))))
        if verbose and epoch in (1,4,8,epochs):print(f'  epoch {epoch}/{epochs}: fit={hist[-1]["fit_loss"]:.4f}, cal AUC={hist[-1]["cal_auc"]:.4f}',flush=True)
    hs=b.score(model,xh,device);req(np.isfinite(cs).all() and np.isfinite(hs).all(),'Nonfinite logits')
    return model.cpu(),c,sd,cs,hs,hist

def self_test():
    x=.2*np.sin(2*np.pi*220*np.arange(b.FS)/b.FS)
    for n in (1024,2048):
        bank,win=frontend(n);z=logmel(x,n,bank,win);req(np.all(logmel(np.zeros(b.FS),n,bank,win)==-120),'Silence')
        req(abs(b.CENTERS[np.argmax(z.mean(1))]-220)<40,'Tone mapping')
        mask=z>-95;req(np.allclose(z[mask]-logmel(x*.5,n,bank,win)[mask],6.0206,atol=.002),'Power scaling')
        if n==1024:req(np.array_equal(z,b.logmel(x)),'Baseline frontend parity')
    dev=torch.device('cpu');torch.manual_seed(42)
    for name,s in SETTINGS.items():
        m=network(s);n=s[3];T=(b.FS-n)//b.H+1;req(m(torch.zeros(2,1,b.M,T)).shape==(2,),'Architecture shape')
    for name,old in [('K3x3','three'),('K7x3','wide')]:
        torch.manual_seed(42);m=network(SETTINGS[name]);torch.manual_seed(42);z=r.network(old)
        req(all(torch.equal(v,z.state_dict()[k]) for k,v in m.state_dict().items()),'Network initialization parity')
    y=np.tile([False,True],12);f=np.repeat([1,2,3],8);g=np.array([f'{k}_{int(v)}' for k,v in zip(f,y)]);X=np.random.default_rng(42).normal(size=(24,b.M,79)).astype(np.float32)
    a=fit(X,y,g,f==1,f==2,f==3,SETTINGS['Depth4'],dev,42,1,False);X2=X.copy();X2[f==3]+=100;y2=y.copy();y2[f==3]=~y2[f==3]
    z=fit(X2,y2,g,f==1,f==2,f==3,SETTINGS['Depth4'],dev,42,1,False)
    req(a[1]==z[1] and a[2]==z[2] and np.array_equal(a[3],z[3]) and all(torch.equal(v,z[0].state_dict()[k]) for k,v in a[0].state_dict().items()),'Held leakage')
    req(np.allclose(a[4],b.score(a[0],r.tensor(X,f==3,a[1],a[2]),dev)),'Inference parity')
    req(o.cut(np.array([2.,2.,1.]),.2)==2.,'Strict ties')
    print('CNN architecture checks (FFT parity, tone, scale, shapes, seed parity, GT/held isolation): PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args();torch.set_num_threads(4);self_test()
    if args.self_test:return
    req(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');device=torch.device(args.device)
    start=time.perf_counter();cpu=time.process_time()
    prev=json.loads((SRC/'protocol.json').read_text());req(all(b.sha(ROOT/p)==v for p,v in prev['hashes'].items()),'Previous source hashes changed')
    paths=[Path(__file__).resolve(),SRC/'protocol.json',SRC/'outer_decisions.csv',SRC/'logits.csv',SRC/'learning_curves.csv',SRC/'metrics.csv',*(SRC/f'{name}_fold_{k}.pt' for name in ('Mel3','MelWide3') for k in range(1,6)),*(ROOT/p for p in prev['hashes'])]
    hashes={str(p.relative_to(ROOT)):b.sha(p) for p in paths}
    proto=dict(hashes=hashes,settings=SETTINGS,policies=POLICIES,epochs=b.EPOCHS,seed=b.SEED,device=str(device),torch=str(torch.__version__),scope='post-test extension; training only; fixed controls, no final fit')
    proto=json.loads(json.dumps(proto))
    if OUT.exists():
        req(args.resume,'Output exists. Use --resume to preserve completed folds.')
        req(json.loads((OUT/'protocol.json').read_text())==proto,'Resume protocol mismatch')
    else:
        OUT.mkdir(parents=True);(OUT/'protocol.json').write_text(json.dumps(proto,indent=2))
    d,mel=b.load();saved=pd.read_csv(SRC/'outer_decisions.csv').sort_values('filename').reset_index(drop=True);req(d.equals(saved[d.columns]),'Prior audio/fold parity')
    bank,win=frontend(2048);long=np.empty((len(d),b.M,(b.FS-2048)//b.H+1),np.float32)
    for i,row in enumerate(d.itertuples()):
        raw=(b.AUDIO/row.filename).read_bytes();req(hashlib.sha256(raw).hexdigest()==row.audio_sha256,'Audio changed');fs,x=wavfile.read(io.BytesIO(raw));req(fs==b.FS and x.dtype==np.int16 and x.shape==(b.FS,),'Bad WAV')
        long[i]=logmel(x.astype(np.float64)/32768,2048,bank,win)
        if (i+1)%400==0 or i+1==len(d):print(f'FFT2048 Log-Mel {i+1}/{len(d)}',flush=True)
    y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);old=pd.read_csv(SRC/'logits.csv');hist0=pd.read_csv(SRC/'learning_curves.csv')
    decisions={};folds=[];hist=[];scores=[];rocs=[];params={};times=[]
    for name,s in SETTINGS.items():
        kf,kt,depth,n,offset,reuse=s;X=mel if n==1024 else long;params[name]=sum(p.numel() for p in network(s).parameters());print(f'\n{name}: {kf}x{kt}, blocks={depth}, FFT={n}, params={params[name]}',flush=True)
        for policy in POLICIES:decisions[name,policy]=np.zeros(len(d),bool)
        for k in range(1,6):
            he=f==k;cid=k%5+1;ca=f==cid;fi=~(he|ca);path=OUT/f'{name}_fold_{k}.pt';t0=time.perf_counter();c0=time.process_time();print(f' held {k}/5, calibration {cid}',flush=True)
            if path.exists():
                ck=torch.load(path,map_location='cpu',weights_only=True);req(ck['held_fold']==k and ck['cal_fold']==cid and ck['name']==name,'Resume checkpoint mismatch');m=network(s);m.load_state_dict(ck['state_dict']);c,sd=ck['center'],ck['scale'];h=ck['history'];cs,hs=[b.score(m.to(device),r.tensor(X,mask,c,sd),device) for mask in (ca,he)];m.cpu();req(np.allclose(cs,ck['cal_logits'].numpy(),atol=.002,rtol=.0001) and np.allclose(hs,ck['held_logits'].numpy(),atol=.002,rtol=.0001),'Resume inference mismatch');cs=ck['cal_logits'].numpy();hs=ck['held_logits'].numpy();print('  resumed completed fold',flush=True)
            elif reuse:
                ck=torch.load(SRC/f'{reuse}_fold_{k}.pt',map_location='cpu',weights_only=True);req(ck['held_fold']==k and ck['cal_fold']==cid,'Prior fold mismatch');c,sd=ck['center'],ck['scale'];m=network(s);m.load_state_dict(ck['state_dict']);cs,hs=[b.score(m.to(device),r.tensor(X,mask,c,sd),device) for mask in (ca,he)];m.cpu()
                for role,mask,z in [('calibration',ca,cs),('held',he,hs)]:
                    q=old[(old.model==reuse)&(old.outer_fold==k)&(old.role==role)].set_index('filename');req(q.index.is_unique and set(q.index)==set(d.filename[mask]),'Prior logit IDs');req(np.allclose(z,q.loc[d.filename[mask],'logit'].to_numpy(),atol=.002,rtol=.0001),'Prior logit parity')
                h=hist0[(hist0.model==reuse)&(hist0.outer_fold==k)][['epoch','fit_loss','cal_loss','cal_auc']].to_dict('records');print('  reused verified checkpoint',flush=True)
            else:m,c,sd,cs,hs,h=fit(X,y,g,fi,ca,he,s,device,b.SEED+k+offset)
            req(np.isclose(c,X[fi].mean(dtype=np.float64),atol=1e-5) and np.isclose(sd,X[fi].std(dtype=np.float64),atol=1e-5),'Fit normalization mismatch')
            auc=roc_auc_score(y[he],hs);pauc=roc_auc_score(y[he],hs,max_fpr=.05);fa,pd_,_=roc_curve(y[he],hs);rocs.append((name,fa,pd_));thresholds={}
            for policy,(limit,cap) in POLICIES.items():
                t=o.calibrate(cs,y[ca],g[ca],limit,cap);p=hs>t;thresholds[policy]=t;decisions[name,policy][he]=p
                if reuse:req(np.array_equal(p,saved[f'{reuse}:{policy}'].to_numpy()[he]),'Prior decision mismatch')
                folds.append(dict(model=name,policy=policy,outer_fold=k,cal_fold=cid,threshold=t,cal_PFA=float(np.mean(cs[~y[ca]]>t)),AUC=auc,pAUC=pauc,**b.metrics(y[he],p,g[he])))
            hist.extend(dict(model=name,outer_fold=k,**v) for v in h)
            for role,mask,z in [('calibration',ca,cs),('held',he,hs)]:scores.extend(dict(model=name,outer_fold=k,role=role,filename=d.filename.iloc[i],label=d.label.iloc[i],group=g[i],logit=float(v)) for i,v in zip(np.flatnonzero(mask),z))
            if not path.exists():
                tmp=path.with_suffix('.tmp');torch.save(dict(state_dict=m.state_dict(),name=name,architecture=list(s[:4]),center=float(c),scale=float(sd),held_fold=k,cal_fold=cid,thresholds=thresholds,history=h,cal_logits=torch.from_numpy(cs.copy()),held_logits=torch.from_numpy(hs.copy())),tmp);tmp.replace(path)
            times.append(dict(model=name,outer_fold=k,wall_seconds=time.perf_counter()-t0,process_CPU_seconds=time.process_time()-c0))
    ff=pd.DataFrame(folds);metrics=[];groups=[]
    for (name,policy),p in decisions.items():
        q=b.metrics(y,p,g);ref=decisions['K7x3',policy];metrics.append(dict(model=name,policy=policy,parameters=params[name],**q,mean_pAUC=ff[(ff.model==name)&(ff.policy==policy)].pAUC.mean(),pooled_ok=q['PFA']<=.05,worst_ok=q['worst_PFA']<=.10,recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum()),removed_FP=int((~y&ref&~p).sum())))
        for k in np.unique(g):
            mask=g==k;groups.append(dict(model=name,policy=policy,group=k,label=d.label[mask].iloc[0],clips=int(mask.sum()),rate=float(p[mask].mean())))
    req(all(b.sha(ROOT/p)==v for p,v in hashes.items()),'Source changed');mm=pd.DataFrame(metrics);gg=pd.DataFrame(groups);hh=pd.DataFrame(hist)
    for name,tab in [('metrics',mm),('group_rates',gg),('fold_metrics',ff),('learning_curves',hh),('logits',pd.DataFrame(scores)),('timing',pd.DataFrame(times))]:tab.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d,pd.DataFrame({f'{n}:{p}':v for (n,p),v in decisions.items()})],axis=1).to_csv(OUT/'outer_decisions.csv',index=False)
    cols=['model','policy','parameters','PD','PFA','FN','FP','worst_PD','worst_PFA','mean_pAUC','pooled_ok','worst_ok'];print('\nMATCHED CAL2\n'+mm[mm.policy=='cal2'][cols].round(4).to_string(index=False));print('\nALL FIXED CONTROLS\n'+mm[cols].round(4).to_string(index=False));print('\nB01 / B02 / D14 (cal2)\n'+gg[(gg.policy=='cal2')&gg.group.isin(['background_block_01','background_block_02','drone_interval_14'])].pivot(index='model',columns='group',values='rate').round(4).to_string());print('\nPAIRED VS K7x3 CAL2\n'+mm[mm.policy=='cal2'][['model','recovered_FN','lost_TP','new_FP','removed_FP']].to_string(index=False));print(f'\nSaved {OUT}; this invocation wall {time.perf_counter()-start:.1f}s; process CPU {time.process_time()-cpu:.1f}s. No validation/test audio or final fit.')
    plots(mm,gg,hh,rocs,not args.no_show)

def plots(mm,gg,hh,rocs,show):
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained');markers={'cal4':'o','cal2':'s','group4':'v'}
    for j,name in enumerate(SETTINGS,1):
        color=f'C{j-1}';q=mm[mm.model==name]
        for row in q.itertuples():
            for a,x in zip(ax,[row.PFA,row.worst_PFA]):a.scatter(x*100,row.PD*100,c=color,marker=markers[row.policy]);a.annotate(str(j),(x*100,row.PD*100),xytext=(4,3),textcoords='offset points',fontsize=8)
        ax[0].scatter([],[],c=color,label=f'{j}: {name}')
    for p,m in markers.items():ax[1].scatter([],[],c='gray',marker=m,label=p)
    for a,l,lab in zip(ax,[5,10],['Pooled PFA [%]','Worst group PFA [%]']):a.axvline(l,c='k',ls='--');a.set(xlabel=lab,ylabel='PD [%]');a.grid(alpha=.2);a.legend(fontsize=8)
    fig.savefig(OUT/'01_operating_points.png',dpi=150)
    q=mm[mm.policy=='cal2'].set_index('model').reindex(list(SETTINGS));fig,ax=plt.subplots(2,2,figsize=(13,7),layout='constrained')
    for a,key in zip(ax.ravel(),['PD','PFA','worst_PD','worst_PFA']):
        a.bar(q.index,q[key]*100);a.set(ylabel='Rate [%]',title=key);a.tick_params(axis='x',rotation=35)
        if key in ('PFA','worst_PFA'):a.axhline(5 if key=='PFA' else 10,c='k',ls='--')
    fig.savefig(OUT/'02_matched_cal2.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained');grid=np.linspace(0,.1,201)
    for name in SETTINGS:
        rr=[pd_[np.searchsorted(fa,grid,side='right')-1] for n,fa,pd_ in rocs if n==name];ax[0].plot(grid*100,np.mean(rr,axis=0)*100,label=name);h=hh[hh.model==name].groupby('epoch').cal_loss.mean();ax[1].plot(h.index,h,label=name)
    ax[0].axvline(5,c='k',ls='--');ax[0].set(xlabel='PFA [%]',ylabel='Mean fold PD [%]',title='Held ROC: descriptive only');ax[1].set(xlabel='Epoch',ylabel='Calibration BCE');[a.legend(fontsize=8) for a in ax];fig.savefig(OUT/'03_roc_learning.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(15,7),layout='constrained')
    for a,label in zip(ax,['drone','background']):
        z=gg[(gg.policy=='cal2')&(gg.label==label)].pivot(index='group',columns='model',values='rate').reindex(columns=list(SETTINGS));z.index=[i.split('_')[-1] for i in z.index];z.mul(100).plot.bar(ax=a);a.set(title=label,xlabel='Group',ylabel='Rate [%]');a.tick_params(axis='x',rotation=0);a.legend(ncol=3,fontsize=8)
        if label=='background':a.axhline(5,c='k',ls='--');a.axhline(10,c='k',ls=':')
    fig.savefig(OUT/'04_groups.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
