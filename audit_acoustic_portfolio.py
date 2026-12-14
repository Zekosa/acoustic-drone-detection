"""Read-only inventory and evidence collection for the acoustic research portfolio.
Python standard library only. Writes a new audit folder, never moves/deletes repository files.
No experiment imports, training, downloads, git modifications or network access.
Review the generated ZIP before sharing; heuristic secret detection is not a guarantee.
"""
from __future__ import annotations
import argparse, ast, collections, csv, datetime, hashlib, importlib.metadata, io, json, os, platform, re, subprocess, sys, tempfile, zipfile
from pathlib import Path

SKIP = {'.git','.venv','venv','env','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','node_modules','site-packages','.cache','cache','caches','checkpoints','weights','models','raw','audio','waveforms','datasets','downloads','embeddings','artifacts','build','dist','portfolio_audit'}
DATA_DIRS={'data','datasets','downloads','raw','audio','waveforms'}
MODEL_EXT={'.pt','.pth','.ckpt','.safetensors','.pkl','.pickle','.joblib','.onnx','.h5','.npz','.npy','.bin','.tflite'}
AUDIO_EXT={'.wav','.flac','.mp3','.ogg','.m4a','.aac','.aiff','.pcm','.opus'}
ARCH_EXT={'.zip','.tar','.gz','.7z','.rar','.bz2','.xz'}
SOURCE_EXT={'.py','.md','.rst','.toml','.yaml','.yml','.ini','.cfg','.c','.h','.cpp','.hpp','.m','.sh','.ps1'}
SOURCE_DIRS={'src','tests','scripts','docs','configs','config','experiments','notebooks','tools','references'}
SPECIAL={'README','LICENSE','COPYING','NOTICE','Makefile','.gitignore','.gitattributes','requirements.txt','requirements-dev.txt','pyproject.toml','setup.cfg','setup.py','environment.yml','Pipfile','Pipfile.lock','uv.lock'}
# Only aggregate reports/metadata, not per-window predictions, manifests of raw paths, or raw arrays.
EVIDENCE=re.compile(r'^(?:.*(?:metrics|summary|bootstrap|hypotheses|attribution|occlusion|interventions|domain_probe|concept_correlations|concept_associations|feature_selection|selection|geometry|subset_audit|diagnostic|condition_rates|conditions|timing|runtime|benchmark|ablation|synthetic_controls|training_loss|stage_status|analysis_complete|protocol|provenance|revision|report|limitations|decision_log|experiment_registry).*\.(?:csv|json|md|txt)|\d{2}[a-z]?_[\w.-]+\.(?:png|jpg|jpeg|webp))$',re.I)
NO_EVIDENCE=re.compile(r'(?:window_trace|predictions|inventory|manifest|file_list|per_window|waveform|checkpoint|recording_selection|scores|features\.csv|splits)',re.I)
SENSITIVE_NAME=re.compile(r'(?:^\.env(?:\.|$)|credential|secret|password|private[_-]?key|token(?:s)?\.(?:json|txt|yaml|yml)|^id_(?:rsa|ed25519)|\.pem$|\.key$|\.pfx$|\.p12$|^\.netrc$|^\.npmrc$)',re.I)
SECRET_TEXT=re.compile(r'(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bsk-[A-Za-z0-9_-]{20,}\b|\bAKIA[A-Z0-9]{16}\b|(?i:(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[\"\'][A-Za-z0-9_+./=-]{12,}[\"\'])|https?://[^\s/@:]+:[^\s/@]+@)',re.M)
MAX_SOURCE=2*1024*1024
MAX_EVIDENCE=3*1024*1024
TOTAL_EXPORT=48*1024*1024

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(data): return hashlib.sha256(data).hexdigest()
def digest_file(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def is_link(p): return p.is_symlink() or bool(getattr(p,'is_junction',lambda:False)())
def sensitive(rel): return any(SENSITIVE_NAME.search(part) for part in Path(rel).parts)
def safe_rel(root,p): return p.relative_to(root).as_posix()
def redact(s,root):
    # Path redaction for textual exports. Original file SHA is kept separately.
    for value,sub in [(str(root),'<REPO>'),(root.as_posix(),'<REPO>'),(str(Path.home()),'<HOME>'),(Path.home().as_posix(),'<HOME>')]:
        if len(value)>3:
            s=re.sub(re.escape(value),lambda _:sub,s,flags=re.I if os.name=='nt' else 0)
            s=re.sub(re.escape(value.replace('\\','\\\\')),lambda _:sub,s,flags=re.I if os.name=='nt' else 0)
    return s

def git(root,*args):
    try:
        env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0')
        p=subprocess.run(['git','-C',str(root),*args],capture_output=True,timeout=30,env=env)
        return p.returncode,p.stdout.decode('utf-8','replace')
    except (OSError,subprocess.TimeoutExpired):return -1,''

def git_inventory(root):
    rc,head=git(root,'rev-parse','HEAD'); inside,top=git(root,'rev-parse','--show-toplevel')
    if inside or Path(top.strip()).resolve()!=root: return {'available':False,'note':'No Git root at requested directory'},[],[]
    _,branch=git(root,'branch','--show-current'); _,raw=git(root,'ls-files','-z');tracked=[x for x in raw.split('\0') if x]
    _,status=git(root,'status','--porcelain=v1','-z','--untracked-files=normal');_,log=git(root,'log','-20','--format=%h%x09%cs')
    # No remote URLs, commit messages, emails or full status paths from sensitive files.
    changes=[]; tokens=status.split('\0');i=0
    while i<len(tokens):
        t=tokens[i];i+=1
        if len(t)<3:continue
        code=t[:2];name=t[3:]; old=''
        if ('R' in code or 'C' in code) and i<len(tokens):old=tokens[i];i+=1
        changes.append({'status':code,'path':'[sensitive path omitted]' if sensitive(name) else name,'old_path':'[sensitive path omitted]' if sensitive(old) else old})
    warnings=[]
    for n in tracked:
        p=root/n
        if sensitive(n):warnings.append({'path':'[sensitive path omitted]','reason':'Potential secret/config tracked'})
        elif Path(n).suffix.lower() in AUDIO_EXT|MODEL_EXT|ARCH_EXT or (Path(n).parts and Path(n).parts[0].lower() in DATA_DIRS):warnings.append({'path':n,'reason':'Tracked data/model/archive; review redistribution rights'})
        elif not is_link(p) and p.is_file() and p.stat().st_size>=50*1024*1024:warnings.append({'path':n,'reason':'Tracked file >=50 MiB'})
    return {'available':True,'head':head.strip() if not rc else None,'branch':branch.strip(),'tracked_count':len(tracked),'status_entries':len(changes),'recent_commit_dates':log.splitlines()},changes,warnings

def walk(root,base,skip_names):
    if not base.is_dir() or is_link(base):return
    for here,dirs,files in os.walk(base,followlinks=False):
        h=Path(here)
        dirs[:]=sorted(d for d in dirs if d.lower() not in skip_names and not d.startswith('portfolio_audit') and not d.startswith('.') and not sensitive(d) and not is_link(h/d))
        for name in sorted(files):
            p=h/name
            if not is_link(p) and p.is_file():yield p

def write_csv(p,rows,cols):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)

def ast_info(data):
    try: tree=ast.parse(data)
    except (SyntaxError,ValueError,UnicodeError) as e:return '',0,0,'syntax error: '+str(getattr(e,'lineno','?'))
    imports=set();fns=classes=0
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):imports.update(x.name for x in n.names)
        elif isinstance(n,ast.ImportFrom):imports.add('.'*n.level+(n.module or ''))
        elif isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):fns+=1
        elif isinstance(n,ast.ClassDef):classes+=1
    return ';'.join(sorted(imports)),fns,classes,'PASS'

def audit(root,out,include_source=True,include_evidence=True):
    root=root.resolve();out=out.resolve()
    if not root.is_dir():raise ValueError('Repository directory not found')
    if out.exists():raise FileExistsError('Output exists; choose a fresh directory: '+str(out))
    if out==root or not out.is_relative_to(root):raise ValueError('Audit output must be a new directory inside repository')
    # No custom output paths under existing experiments: only a new audit folder under results.
    if out.parent!=root/'results' or not out.name.startswith('portfolio_audit'):raise ValueError('Output must be results/portfolio_audit*')
    gitmeta,changes,risks=git_inventory(root)
    out.mkdir(parents=True)
    stage=out/'collected';stage.mkdir(); inventory=[]; dependencies=[]; evidence=[]; excluded=[]; groups=[]; exported=0
    def collect(p,category,limit,enabled):
        nonlocal exported
        rel=safe_rel(root,p); size=p.stat().st_size
        if sensitive(rel):excluded.append({'path':'[sensitive path omitted]','reason':'potential secret filename'});return None,None,'omitted'
        if size>limit:excluded.append({'path':rel,'reason':'per-file export limit'});return None,None,'too large'
        data=p.read_bytes();h=sha(data);is_text=p.suffix.lower() not in {'.png','.jpg','.jpeg','.webp'}
        if is_text:
            try: text=data.decode('utf-8-sig')
            except UnicodeDecodeError:excluded.append({'path':rel,'reason':'non-UTF8 text'});return h,None,'non-UTF8'
            if SECRET_TEXT.search(text):excluded.append({'path':rel,'reason':'potential credential in content'});return h,None,'potential credential'
            safe=redact(text,root).encode('utf-8')
        else:safe=data
        if not enabled:return h,None,'inventory only'
        if exported+len(safe)>TOTAL_EXPORT:excluded.append({'path':rel,'reason':'total export cap'});return h,None,'export cap'
        dest=stage/category/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(safe);exported+=len(safe)
        return h,sha(safe),'included' if data==safe else 'included; redacted or normalized'
    candidates=[]
    for p in sorted(root.iterdir()):
        if p==out or is_link(p):continue
        if p.is_file() and (p.suffix.lower() in SOURCE_EXT or p.name in SPECIAL or p.name.startswith('requirements')):candidates.append(p)
        elif p.is_dir() and p.name.lower() in SOURCE_DIRS:
            candidates.extend(q for q in walk(root,p,SKIP|DATA_DIRS|{'results'}) if q.suffix.lower() in SOURCE_EXT or q.name in SPECIAL)
    for p in candidates:
        rel=safe_rel(root,p)
        h,copyhash,status=collect(p,'source',MAX_SOURCE,include_source)
        row={'path':rel if not sensitive(rel) else '[sensitive path omitted]','bytes':p.stat().st_size,'sha256_original':h,'sha256_exported':copyhash,'export_status':status,'kind':'test' if 'tests' in p.relative_to(root).parts or p.name.startswith('test_') else 'source/docs'}
        if p.suffix.lower()=='.py' and h and status!='potential credential':
            imports,fn,cl,parse=ast_info(p.read_bytes());row.update(imports=imports,functions=fn,classes=cl,ast_parse=parse)
            dependencies.extend({'file':rel,'import':imp} for imp in imports.split(';') if imp)
        inventory.append(row)
    # Inventory data/model directories only as aggregate file counts and byte totals; no raw paths in the ZIP.
    for p in sorted(root.iterdir()):
        if not p.is_dir() or is_link(p) or p.name.startswith('.') or p.name.lower() in {'venv','env','node_modules'}:continue
        if p.name.lower() not in DATA_DIRS|{'models','checkpoints','results','weights'}:continue
        stats=collections.defaultdict(lambda:[0,0]);subskip={'.git','__pycache__','portfolio_audit'}
        for here,dirs,files in os.walk(p,followlinks=False):
            hh=Path(here);dirs[:]=[d for d in dirs if d not in subskip and not d.startswith('portfolio_audit') and not is_link(hh/d)]
            for f in files:
                q=hh/f
                if is_link(q):continue
                try:size=q.stat().st_size
                except OSError:continue
                ext=q.suffix.lower();kind='audio' if ext in AUDIO_EXT else 'model/array' if ext in MODEL_EXT else 'archive' if ext in ARCH_EXT else 'other'
                stats[kind][0]+=1;stats[kind][1]+=size
        groups.extend({'directory':p.name,'category':k,'files':v[0],'bytes':v[1]} for k,v in sorted(stats.items()))
    results=root/'results';campaigns=collections.Counter();
    if results.is_dir():
        for p in walk(root,results,SKIP|DATA_DIRS):
            rel=safe_rel(root,p);parts=p.relative_to(results).parts
            if parts[0].startswith('portfolio_audit'):continue
            campaign=parts[0] if len(parts)>1 else '(results root)'
            campaigns[campaign]+=1
            if not EVIDENCE.fullmatch(p.name) or NO_EVIDENCE.search(p.name):continue
            h,copyhash,status=collect(p,'evidence',MAX_EVIDENCE,include_evidence)
            rows=None; columns=''
            if p.suffix.lower()=='.csv' and h and status!='potential credential':
                try:
                    with p.open(encoding='utf-8-sig',newline='') as f:
                        r=csv.reader(f);columns=';'.join(next(r,[]));rows=sum(1 for _ in r)
                except (UnicodeError,csv.Error):pass
            evidence.append({'campaign':campaign,'path':rel,'bytes':p.stat().st_size,'sha256_original':h,'sha256_exported':copyhash,'export_status':status,'csv_rows':rows,'csv_columns':columns})
    versions={}
    for pkg in ['numpy','scipy','pandas','matplotlib','scikit-learn','pytest','torch','torchaudio','transformers','safetensors','huggingface-hub','librosa','soundfile','tqdm','PyYAML']:
        try:versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:versions[pkg]=None
    meta={'created_utc':now(),'python':platform.python_version(),'os':platform.system(),'os_release':platform.release(),'architecture':platform.machine(),'packages':versions,'git':gitmeta,'source_files':len(inventory),'python_files':sum(x['path'].endswith('.py') for x in inventory),'test_files':sum(x['kind']=='test' for x in inventory),'ast_parse_failures':sum(x.get('ast_parse','PASS')!='PASS' for x in inventory),'campaigns':dict(campaigns),'evidence_files':len(evidence),'exported_bytes':exported,'publication_risk_count':len(risks),'exclusions':len(excluded),'test_execution':'Not run: static read-only audit; no experiment imported or executed','license_review':'Pending: file presence does not establish redistribution permission','notes':['Source/evidence text scanned heuristically for credentials and local paths redacted. Review before sharing.','No raw audio, model checkpoints, arrays, Git internals, environment variables, remote URLs, or per-window predictions exported by design.','No assessment of numerical reproducibility or model performance made by this audit.']}
    (out/'audit.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    for name,rows,cols in [('source_inventory.csv',inventory,['path','kind','bytes','sha256_original','sha256_exported','export_status','imports','functions','classes','ast_parse']),('imports.csv',dependencies,['file','import']),('evidence_inventory.csv',evidence,['campaign','path','bytes','sha256_original','sha256_exported','export_status','csv_rows','csv_columns']),('storage_summary.csv',groups,['directory','category','files','bytes']),('git_status.csv',changes,['status','path','old_path']),('publication_risks.csv',risks,['path','reason']),('excluded.csv',excluded,['path','reason'])]:write_csv(out/name,rows,cols)
    report=['# Repository audit','',f'Created: {meta["created_utc"]}','','## Inventory',f'- Source/document files: {len(inventory)}',f'- Python files: {meta["python_files"]}; test files: {meta["test_files"]}',f'- Python static syntax failures: {meta["ast_parse_failures"]}',f'- Results campaigns: {len(campaigns)}; evidence files: {len(evidence)}',f'- Git publication risk flags: {len(risks)}',f'- Exported evidence/source: {exported/1024**2:.2f} MiB','','## Campaign inventory']+[f'- {k}: {v} scanned files' for k,v in sorted(campaigns.items())]+['','## Next packaging tasks','1. Verify dataset licenses and checkpoint redistribution terms.','2. Build an experiment-to-evidence map and consolidate metrics with protocol labels.','3. Select reproducible reference architectures; keep exploratory experiments separate.','4. Plan dependency lock, tests and a clean-checkout smoke run.','5. Draft technical report, README and executive summary.','','## Limitations']+['- '+v for v in meta['notes']]+['- Tests not executed; syntax parsing is not a runtime test.','- This archive is for private review, not an automatically publishable GitHub release.']
    (out/'AUDIT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    paths=sorted(p for p in out.rglob('*') if p.is_file());manifest={safe_rel(out,p):digest_file(p) for p in paths}
    (out/'SHA256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');paths.append(out/'SHA256.json')
    zpath=out/'portfolio_audit_bundle.zip'
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in paths:z.write(p,safe_rel(out,p))
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        assert all(sha(z.read(k))==v for k,v in manifest.items())
    print(f'PASS: {len(inventory)} source/docs, {meta["test_files"]} test files, {len(campaigns)} campaigns, {len(evidence)} evidence files')
    print(f'PASS: ZIP integrity and {len(manifest)} SHA256 checks; Git risk flags: {len(risks)}')
    print(f'Read-only audit complete. Review before sharing: {zpath}')
    return zpath

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--inventory-only',action='store_true');p.add_argument('--no-source',action='store_true');a=p.parse_args();root=a.root.resolve();stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');audit(root,root/'results'/('portfolio_audit_'+stamp),not(a.inventory_only or a.no_source),not a.inventory_only)
if __name__=='__main__':main()
