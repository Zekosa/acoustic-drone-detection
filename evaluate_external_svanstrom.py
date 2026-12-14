"""Zero-shot Svanstrom evaluation of all 35 previously frozen ITU policies.
Run from the existing repository root. No fitting, threshold changes or model selection.
"""
import argparse
import io
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
import evaluate_all_frozen_test as ref
from evaluate_all_frozen_test import require, sha, read, write, add, verify, vote_margin, metric, strict_bool, HASHES

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/external_svanstrom_zero_shot'
DATA=ROOT/'data/external/svanstrom/prepared_v1'
OLD=ROOT/'results/final_test_evaluation'
INTERNAL=ROOT/'results/all_frozen_test_benchmark'
MANIFEST_HASH='5c3ae494f7aa8e514cdcf19d18c7a6758d1946ed37c7ab47617dcddff21ad8fc'
INTERNAL_PROTOCOL='7e219e0b2e74c1709641e50d698472c901c42735ce316f42e38b1e615c5c3ddf'
PRIMARY=['V1','Recovery4','Original6','Multiband4','linear_6','rbf_5','rbf_pool4','RF_oob_pool','GB_final_pool','GB_final_robust','Depth4_cal2','Hybrid_cal2','ITU_argmax']
CLASSES=('drone','background','helicopter')


def audit_external(h):
    p=DATA/'provenance.json';add(h,p);b=read(p)
    require(b['source']['commit']=='e7a6eaf9760fa3f9ecc37d09cd11a8cd20be90dd' and b['source']['revision_verified'] is True,'Unexpected external source')
    require(b['manifest_sha256']==MANIFEST_HASH,'Unexpected prepared dataset')
    for n,k in [('manifest.csv','manifest_sha256'),('recordings.csv','recordings_sha256'),('duplicates.csv','duplicates_sha256'),('duplicate_windows.csv','duplicate_windows_sha256')]:add(h,DATA/n,b[k])
    v=pd.read_csv(DATA/'manifest.csv').sort_values('filename').reset_index(drop=True)
    require(len(v)==890 and v.filename.is_unique and v.sha256.is_unique and v.group.nunique()==89,'External inventory mismatch')
    require(v.label.value_counts().to_dict()=={'drone':300,'background':290,'helicopter':300},'External class counts')
    require(v.partition.eq('external_test').all() and (v.binary_label==v.label.eq('drone').astype(int)).all(),'External label mismatch')
    r=pd.read_csv(DATA/'recordings.csv');kept=r[r.included.eq(1)]
    require(len(r)==90 and len(kept)==89 and kept.group.is_unique and kept.prepared_pcm_sha256.is_unique,'Recording inventory mismatch')
    require(set(kept.group)==set(v.group),'Group mismatch')
    for g,q in v.groupby('group'):
        k=kept.set_index('group').loc[g]
        require(len(q)==10 and q.label.nunique()==1 and q.label.iloc[0]==k.label and q.source_sha256.eq(k.source_sha256).all() and set(q.start_s)==set(range(10)) and (q.end_s==q.start_s+1).all(),'Recording identity '+g)
    for n,z in zip(v.filename,v.sha256):
        p=(DATA/n).resolve();require(p.is_relative_to(DATA.resolve()),'Unsafe path '+n);add(h,p,z)
    return v


def audio(n,expected):
    p=(DATA/n).resolve();require(p.is_relative_to(DATA.resolve()),'Unsafe audio path')
    payload=p.read_bytes();import hashlib
    require(hashlib.sha256(payload).hexdigest()==expected,'WAV hash mismatch '+n)
    fs,x=wavfile.read(io.BytesIO(payload));require(fs==22050 and x.dtype==np.int16 and x.shape==(22050,),'Bad WAV '+n)
    return x


def report(v,dec,scores,internal,families,auc):
    lab=v.label.to_numpy();g=v.group.to_numpy();y=lab=='drone';bg=lab=='background';he=lab=='helicopter';ab=~he
    rows=[];groups=[]
    for n,p in dec.items():
        a=metric(y[ab],p[ab],g[ab]);b=metric(y,p,g);q=internal.loc[n];hel=int(p[he].sum());rec=[]
        for k in sorted(set(g)):
            ix=g==k;cl=lab[ix][0];pos=int(p[ix].sum());rec.append(dict(model=n,group=k,label=cl,clips=int(ix.sum()),positive=pos,rate=float(p[ix].mean()),recording_positive=bool(pos>ix.sum()/2)))
        gr=pd.DataFrame(rec);groups.extend(rec)
        rates={cl:float(gr.loc[gr.label==cl,'recording_positive'].mean()) for cl in CLASSES}
        rows.append(dict(model=n,family=families[n],**a,FP_helicopter=hel,PFA_helicopter=hel/int(he.sum()),worst_PFA_helicopter=float(gr.loc[gr.label=='helicopter','rate'].max()),PFA_all_negative=b['PFA'],BA_all_negative=b['BA'],AUC=auc(y[ab],scores[n][ab]) if n in scores else np.nan,AUC_all_negative=auc(y,scores[n]) if n in scores else np.nan,recording_PD=rates['drone'],recording_PFA_BG=rates['background'],recording_PFA_helicopter=rates['helicopter'],ITU_PD=q.PD,ITU_PFA=q.PFA,delta_PD=a['PD']-q.PD,delta_PFA=a['PFA']-q.PFA,delta_BA=a['BA']-q.BA))
    met=pd.DataFrame(rows);gr=pd.DataFrame(groups)
    # Paired comparisons, separate ordinary BG and helicopter outcomes.
    pairs=[]
    for r in ['V1','Recovery4','Depth4_cal2','Hybrid_cal2','GB_final_pool','ITU_argmax']:
        if r not in dec:continue
        a=dec[r]
        for n,b in dec.items():
            if n==r:continue
            pairs.append(dict(reference=r,model=n,recovered_FN=int((y&~a&b).sum()),lost_TP=int((y&a&~b).sum()),new_FP_BG=int((bg&~a&b).sum()),removed_FP_BG=int((bg&a&~b).sum()),new_FP_helicopter=int((he&~a&b).sum()),removed_FP_helicopter=int((he&a&~b).sum())))
    # Resample whole recordings by class with shared draws across models.
    rng=np.random.default_rng(42);nboot=4000;draws={cl:rng.integers(len(set(g[lab==cl])),size=(nboot,len(set(g[lab==cl])))) for cl in CLASSES};ci=[]
    for n in dec:
        z=gr[gr.model==n];rates={}
        for cl in CLASSES:
            q=z[z.label==cl].sort_values('group');d=draws[cl];rates[cl]=q.positive.to_numpy()[d].sum(1)/q.clips.to_numpy()[d].sum(1)
        for k,a in [('PD',rates['drone']),('PFA_BG',rates['background']),('PFA_helicopter',rates['helicopter']),('BA',(rates['drone']+1-rates['background'])/2)]:
            lo,hi=np.quantile(a,[.025,.975]);ci.append(dict(model=n,metric=k,lower=lo,upper=hi))
    return met,gr,pd.DataFrame(pairs),pd.DataFrame(ci)


def plots(met,gr,v,scores,roc,out):
    names=[n for n in PRIMARY if n in set(met.model)];q=met.set_index('model').loc[names];lab=v.label.to_numpy();y=lab=='drone';keep=lab!='helicopter'
    fig,ax=plt.subplots(1,2,figsize=(15,7),layout='constrained');(100*q[['ITU_PD','PD']]).plot.barh(ax=ax[0]);ax[0].set(xlabel='Detection [%]',xlim=(0,105),title='ITU versus external PD');(100*q[['PFA','PFA_helicopter']]).plot.barh(ax=ax[1]);ax[1].set(xlabel='False alarms [%]',xlim=(0,105),title='External ordinary background versus helicopter');fig.savefig(out/'01_generalization.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(14,7),layout='constrained');(100*q[['ITU_PFA','PFA']]).plot.barh(ax=ax[0]);ax[0].set(xlabel='False alarms [%]',title='Ordinary background: ITU vs external');(100*q[['delta_PD','delta_BA']]).plot.barh(ax=ax[1]);ax[1].set(xlabel='External minus ITU [percentage points]',title='Performance change');fig.savefig(out/'02_domain_shift.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(3,1,figsize=(16,10),layout='constrained')
    for a,cl in zip(ax,CLASSES):
        z=gr[gr.label==cl].pivot(index='model',columns='group',values='rate').loc[names];im=a.imshow(100*z,aspect='auto',vmin=0,vmax=100,cmap='viridis');a.set_yticks(range(len(names)),names,fontsize=7);a.set_xticks(range(len(z.columns)),[k.rsplit('_',1)[-1] for k in z.columns],fontsize=7);a.set_title(cl+' — percent windows classified drone');fig.colorbar(im,ax=a,pad=.01)
    fig.savefig(out/'03_recording_rates.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for a,m,title in [(ax[0],keep,'Drone vs ordinary background'),(ax[1],np.ones(len(y),bool),'Drone vs background and helicopter')]:
        for n in names:
            if n not in scores:continue
            x,z=roc(y[m],scores[n][m]);a.plot(100*x,100*z,label=n,linewidth=1.1);p=q.loc[n];a.scatter(100*(p.PFA if title.startswith('Drone vs ordinary') else p.PFA_all_negative),100*p.PD,s=14)
        a.set(xlabel='PFA [%]',ylabel='PD [%]',title=title,xlim=(0,100),ylim=(0,101));a.legend(fontsize=7)
    fig.savefig(out/'04_external_roc.png',dpi=150);plt.close(fig)


def selftest():
    ref.selftest()
    from scipy.stats import rankdata
    def auc(y,s):
        n=y.sum();return (rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
    v=pd.DataFrame(dict(label=np.repeat(CLASSES,10),group=np.repeat(['d','b','h'],10)))
    p=np.r_[np.ones(10,bool),np.zeros(10,bool),np.ones(10,bool)];internal=pd.DataFrame(dict(model=['Recovery4','Depth4_cal2'],PD=[.9,1.],PFA=[.01,.02],BA=[.945,.99])).set_index('model')
    dec={'Recovery4':p,'Depth4_cal2':v.label.eq('drone').to_numpy()};scores={n:z.astype(float)-.5 for n,z in dec.items()};m,g,pa,ci=report(v,dec,scores,internal,{'Recovery4':'DSP','Depth4_cal2':'CNN'},auc);r=m.iloc[0];require(r.PD==1 and r.PFA==0 and r.PFA_helicopter==1 and r.PFA_all_negative==.5 and r.BA_all_negative==.75 and r.recording_PFA_helicopter==1,'External metric separation');require(pa.iloc[0].removed_FP_helicopter==10 and pa.iloc[0].removed_FP_BG==0,'Paired helicopter error');require(len(ci)==8 and len(g)==6,'Recording bootstrap');print('External metrics, helicopter isolation, recording voting, paired counts and bootstrap: PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--check-only',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args();selftest()
    if a.self_test:return
    require(a.threads>0,'Invalid thread count');require(not OUT.exists(),'Output already exists; preserve the first evaluation')
    import torch,joblib
    import evaluate_final_test as old
    import finalize_gradient_boosting_validation as gb
    import finalize_cnn_validation as c
    import finalize_itu_cnn_validation as itu
    import finalize_hybrid_cnn_validation as hy
    torch.set_num_threads(a.threads);t0=time.perf_counter();h={};ev=old.ev;ex=old.ex;lv=old.lv;sv=old.sv;rf=old.rf
    def bundle(path,kind=None):
        add(h,path,HASHES.get(kind));b=read(path);require(b['test_access'] is False,'Invalid freeze access flag')
        for k,v in b.get('inputs_sha256',b.get('source_sha256',{})).items():add(h,ROOT/k,v)
        return b
    def selected(folder,key,winner,path):
        p=folder/'selection.json';add(h,p);s=read(p);require(s[key]==winner and s['config_sha256']==sha(path),'Selection mismatch: '+key);return s
    def neural(mod,kind,key,winner):
        b=bundle(mod.CFG,kind);s=selected(mod.OUT,key,winner,mod.CFG);add(h,mod.OUT/'freeze.sha256');require((mod.OUT/'freeze.sha256').read_text().strip()==sha(mod.CFG),'Neural freeze SHA mismatch');require(b['torch']==str(torch.__version__),'Torch mismatch')
        if 'numpy' in b:require(b['numpy']==np.__version__ and b['librosa']==itu.b.librosa.__version__,'Frontend version mismatch')
        require([r['fold'] for r in b['rotations']]==list(range(1,6)),'Rotation identity')
        for p,v in b['checkpoint_sha256'].items():add(h,mod.OUT/p,v)
        return b
    # Original frozen configurations and verified validation parity.
    cfg,lm,sm,fm,plan,h0=old.preflight();
    for p,v in h0.items():add(h,p,v)
    lp=lv.OUT/'frozen_logistic_candidates.json';lb=bundle(lp,'Logistic');logmodels=lb['models']
    sb=bundle(sv.OUT/'frozen_svm_candidates.json','SVM');svmodels={n:sv.canonical(m) for n,m in sb['models'].items()}
    gc=gb.OUT/'frozen_gb_candidates.json';gbcfg=bundle(gc,'GB');gs=selected(gb.OUT,'selected_gb','GB_final_pool',gc);artifact=gb.OUT/'frozen_gb_models.joblib';add(h,artifact,gbcfg['artifact_sha256']);require(gs['artifact_sha256']==sha(artifact) and gbcfg['sklearn_version']==gb.base.sklearn.__version__,'GB artifact/version mismatch');gbmodels=joblib.load(artifact)
    require(set(gbmodels)==set(gbcfg['models']),'GB candidate mismatch')
    for n,cs in gbmodels.items():
        records=gbcfg['models'][n]['components'];require(len(cs)==len(records)==5,'GB component count')
        for (e,cols,th),r in zip(cs,records):require([list(k) for k in cols]==r['features'] and th==r['threshold'] and gb.gb.nodes(e)==r['nodes'],'GB component mismatch')
    cc=neural(c,'CNN','selected_cnn','Depth4_cal2');ic=neural(itu,'ITU','selected_itu','ITU_argmax');hc=neural(hy,'Hybrid','selected_hybrid','Hybrid_cal2')
    rfs={};excluded=[]
    for folder in (rf.OUT,ROOT/'results/ml_random_forest_optimization'):
        p=folder/'provisional_models.json'
        if not p.is_file():excluded.append(str(p.relative_to(ROOT)));continue
        b=bundle(p);require(b['validation_access'] is False,'RF provenance mismatch')
        for n,m in b['models'].items():require(n not in rfs,'Duplicate RF name '+n);rfs[n]=m
    require('RF_pool4' in rfs and rfs['RF_pool4']==fm,'Original RF mismatch')
    # Audit previous test archive, but do not use its outcomes to select candidates.
    complete=OLD/'completed.json';protocol=OLD/'evaluation_protocol.json';require(complete.is_file(),'Run original evaluate_final_test.py first (if not already completed)');add(h,complete);done=read(complete);add(h,protocol,done['protocol_sha256']);op=read(protocol)
    require(done['clips']==824 and done['groups']==13 and op['partition']=='test' and op['revision']==ex.base.REVISION,'Previous test provenance')
    require(op['dsp_config']==cfg and op['logistic']==lm and op['svm']==sm and op['random_forest']==fm,'Original frozen config mismatch')
    for n in ['test_features.csv','test_decisions.csv']:add(h,OLD/n,done['outputs_sha256'][n])
    # Explicit model inventory before scoring.
    cnnnames=list(c.SPECS);itunames=['ITU_'+p for p in itu.POLICIES];hynames=list(hy.NAMES)
    families={**{n:'DSP' for n in ev.NAMES},**{n:'Logistic' for n in logmodels},**{n:'SVM' for n in svmodels},**{n:'RF' for n in rfs},**{n:'GB' for n in gbmodels},**{n:'CNN' for n in cnnnames},**{n:'ITU reference' for n in itunames},**{n:'Hybrid' for n in hynames}}
    require(len(families)==sum(map(len,[ev.NAMES,logmodels,svmodels,rfs,gbmodels,cnnnames,itunames,hynames])),'Duplicate model names')
    require(len(families)==35 and not excluded,'Expected all 35 policies from the previous benchmark')
    # Require the exact prior protocol and its checksummed reference metrics.
    p=INTERNAL/'completed.json';add(h,p);finished=read(p);require(finished['protocol_sha256']==INTERNAL_PROTOCOL and finished['models']==35,'Internal benchmark provenance')
    add(h,INTERNAL/'protocol.json',INTERNAL_PROTOCOL)
    prior=read(INTERNAL/'protocol.json');require(prior['families']==families,'Frozen model inventory changed')
    for k,z in prior['inputs_sha256'].items():add(h,ROOT/k,z)
    p=INTERNAL/'test_metrics.csv';add(h,p,finished['outputs_sha256']['test_metrics.csv']);internal=pd.read_csv(p).set_index('model');require(set(internal.index)==set(families),'Internal metrics mismatch')
    v=audit_external(h);add(h,Path(__file__));verify(h)
    print(f'Frozen bundles, previous benchmark protocol, external audio hashes: PASS. {len(families)} policies; {len(v)} clips.',flush=True)
    if a.check_only:return
    OUT.mkdir(parents=True,exist_ok=False);lock=OUT/'protocol.json';write(lock,dict(scope='zero-shot external Svanstrom; no fit or selection',families=families,highlighted=PRIMARY,targets={'PD_min':.99,'PFA_BG_max':.05,'worst_PFA_BG_max':.10},manifest_sha256=MANIFEST_HASH,internal_protocol_sha256=INTERNAL_PROTOCOL,recording_vote='strict majority >5 of 10; descriptive',bootstrap_reps=4000,bootstrap_seed=42,inputs_sha256={str(p.relative_to(ROOT)):z for p,z in h.items()}));lh=sha(lock);print('EXTERNAL PROTOCOL SHA256:',lh,flush=True)
    raw={n:np.empty(len(v)) for n in plan};prep={n:np.empty(len(v)) for n in ex.audit.CANDIDATES};vals={**raw,**prep};flat_specs=[tuple(s) for s in lb['feature_specs']]
    for s in flat_specs:vals[gb.fl.name(s)]=np.empty(len(v))
    wanted=list(dict.fromkeys([tuple(k) for cs in gbmodels.values() for _,cols,_ in cs for k in cols]+[tuple(k) for m in rfs.values() for k in m['features'] if isinstance(k,list)]))
    cache={k:k[1] for k in gb.SIX if k[1] in vals};missing=[k for k in wanted if k not in cache];Z=np.empty((len(v),len(wanted)));extra_ix=[wanted.index(k) for k in missing]
    X={'mel':np.empty((len(v),128,83),np.float32),'filtered':np.empty((len(v),128,83),np.float32)};I=np.empty((len(v),128,32),np.float32)
    for j,(n,ah) in enumerate(zip(v.filename,v.sha256)):
        pcm=audio(n,ah);x=pcm.astype(np.float64)/32768
        rr,pp=ex.extract(x,plan);ff=lv.extract_selected(x,flat_specs)
        for k,z in {**rr,**pp,**ff}.items():vals[k][j]=z
        if missing:Z[j,extra_ix]=gb.extract(x,missing)
        X['mel'][j]=c.b.logmel(x);X['filtered'][j]=c.dual.acf(x,True);I[j]=hy.frontend(pcm,'ITU')
        if (j+1)%50==0 or j+1==len(v):print(f'External raw features and CNN maps {j+1}/{len(v)}',flush=True)
    for k,n in cache.items():
        if k in wanted:Z[:,wanted.index(k)]=vals[n]
    require(np.isfinite(Z).all() and all(np.isfinite(q).all() for q in vals.values()),'Nonfinite features');print('External feature finiteness: PASS',flush=True)
    margins,dec=ev.predict_all(cfg,raw,prep);scores={'V1':margins['Overall'],'Recovery4':np.maximum(margins['Overall'],np.minimum(margins['Temporal'],margins['mid_relative_above500_all']))};scores['Both4_primary']=scores['Recovery4'].copy()
    for n,m in logmodels.items():scores[n]=lv.score(vals,m)-m['threshold'];dec[n]=scores[n]>0
    for n,m in svmodels.items():scores[n]=sv.score(m,vals)-m['threshold'];dec[n]=scores[n]>0
    for n,m in rfs.items():
        A=np.column_stack([Z[:,wanted.index(tuple(k))] if isinstance(k,list) else vals[k] for k in m['features']]);scores[n]=rf.portable_score(m,A)-m['threshold'];dec[n]=scores[n]>0
    for n,cs in gbmodels.items():scores[n]=gb.ensemble_margin(cs,Z,wanted,gbcfg['models'][n]['settings']['vote']);dec[n]=scores[n]>0
    # All rotations and policies reuse frozen margins; no test label passed to any predictor.
    rotations={n:[] for n in cnnnames+itunames+hynames}
    for r in cc['rotations']:
        z={k:c.infer(X,torch.load(c.OUT/p,map_location='cpu',weights_only=True)) for k,p in r['checkpoints'].items()}
        for n,cf in r['candidates'].items():rotations[n].append(c.margin(z,cf))
        print(f'CNN external rotation {r["fold"]}/5 complete',flush=True)
    for r in ic['rotations']:
        z=itu.infer(I,torch.load(itu.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for p in itu.POLICIES:rotations['ITU_'+p].append(z-r['thresholds'][p])
        print(f'ITU external rotation {r["fold"]}/5 complete',flush=True)
    for r in hc['rotations']:
        z=hy.infer(I,torch.load(hy.OUT/r['checkpoint'],map_location='cpu',weights_only=True))
        for l,n in zip(hy.LIMITS,hy.NAMES):rotations[n].append(z-r['thresholds'][str(int(100*l))])
        print(f'Hybrid external rotation {r["fold"]}/5 complete',flush=True)
    for n,m in rotations.items():scores[n]=vote_margin(m);dec[n]=scores[n]>0
    require(set(dec)==set(families),'Model inventory mismatch');require(all(np.isfinite(z).all() and np.array_equal(z>0,dec[n]) for n,z in scores.items()),'Score/decision mismatch')
    # Predictions are complete; labels now enter reporting only.
    met,gr,pa,ci=report(v,dec,scores,internal,families,ev.auc)
    verify(h);require(sha(lock)==lh,'Protocol changed')
    v.assign(**dec).to_csv(OUT/'external_decisions.csv',index=False);np.savez_compressed(OUT/'external_scores.npz',filename=v.filename.to_numpy(str),**scores)
    np.savez_compressed(OUT/'rotation_margins.npz',filename=v.filename.to_numpy(str),**{n:np.stack(m) for n,m in rotations.items()})
    np.savez_compressed(OUT/'handcrafted_features.npz',filename=v.filename.to_numpy(str),**vals)
    np.savez_compressed(OUT/'additional_features.npz',filename=v.filename.to_numpy(str),family=np.array([k[0] for k in wanted]),feature=np.array([k[1] for k in wanted]),scores=Z)
    for n,q in [('external_metrics',met),('recording_rates',gr),('paired_changes',pa),('recording_bootstrap',ci)]:q.to_csv(OUT/(n+'.csv'),index=False)
    plots(met,gr,v,scores,ev.roc,OUT);verify(h);write(OUT/'completed.json',dict(protocol_sha256=lh,models=len(families),clips=len(v),no_adaptation=True,outputs_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
    cols=['model','PD','PFA','PFA_helicopter','BA','BA_all_negative','FN','FP','FP_helicopter','worst_PD','worst_PFA','AUC','delta_PD','delta_PFA'];print('\nEXTERNAL ZERO-SHOT (PFA = ordinary background)\n'+met[cols].round(4).to_string(index=False));print('\nRECORDING MAJORITY (6/10 or more windows)\n'+met[['model','recording_PD','recording_PFA_BG','recording_PFA_helicopter']].round(4).to_string(index=False));print('\nPAIRED VS DSP RECOVERY4\n'+pa[pa.reference=='Recovery4'].to_string(index=False));print(f'\nSaved {OUT}; elapsed {time.perf_counter()-t0:.1f}s. No refit or threshold changes. Frozen inputs unchanged.',flush=True)
    if not a.no_show:
        for p in sorted(OUT.glob('*.png')):
            fig,ax=plt.subplots(figsize=(14,7));ax.imshow(plt.imread(p));ax.axis('off');fig.tight_layout()
        plt.show()

if __name__=='__main__':main()
