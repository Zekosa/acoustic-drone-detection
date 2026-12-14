"""Metadata-only audit of Southeast University UAV Acoustic Dataset v1.1.0.
Run in repository root, next to audit_external_ddl_v3.py.
Remote mode reads byte ranges only, not the complete archive. No model access.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from audit_external_ddl_v3 import RangeZIP

URL = ('https://zenodo.org/records/23613504/files/'
       'UAV_Acoustic_Dataset_v1.1.0_Data_and_Experiments_compressed.zip?download=1')
MD5 = '851a040d0eecb98c984a09555938f9a3'
SHA256 = '938de69c4b3631b70519e3f2a759f7161f781d5022a11c1c33be8836532648df'
DOI = '10.5281/zenodo.23613504'
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data/external/seu/audit_v1'
MAX_METADATA = 24 * 1024 * 1024
MAX_MEMBER = 8 * 1024 * 1024


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def dataset_tail(name):
    p = PurePosixPath(name)
    parts = p.parts
    # Do not accidentally inventory archived experiments or calibration recordings.
    candidates = [i for i, t in enumerate(parts) if t.lower() == 'dataset']
    if len(candidates) != 1:
        return None
    return parts[candidates[0]+1:]


def csv_summary(payload):
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            text = payload.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('Unsupported metadata text encoding')
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    fields = reader.fieldnames or []
    require(fields and len(fields) == len(set(fields)), 'Invalid CSV header')
    counts = {}
    for field in fields:
        c = collections.Counter(str(r.get(field, '')) for r in rows)
        if len(c) <= 24:
            counts[field] = dict(c)
    return dict(columns=fields, rows=len(rows), small_cardinality_values=counts,
                examples=rows[:2])


def inspect(z, out, strict=True):
    out.mkdir(parents=True, exist_ok=True)
    entries = [q for q in z.infolist() if not q.is_dir()]
    require(len(entries) == len({q.filename for q in entries}), 'Duplicate ZIP member names')
    wavs = [q for q in entries if q.filename.lower().endswith('.wav')]
    main = [q for q in wavs if dataset_tail(q.filename) is not None]
    print('Archive members:', len(entries), 'WAV total:', len(wavs), 'WAV under dataset/:', len(main), flush=True)
    print('Example WAV paths:', [q.filename for q in main[:8]], flush=True)
    print('Other WAV paths:', [q.filename for q in wavs if q not in main][:8], flush=True)
    # All paths and CRCs retained even if the package structure differs from documentation.
    with (out / 'archive_inventory.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['member', 'bytes', 'compressed_bytes', 'crc32', 'dataset_member'])
        for q in entries:
            w.writerow([q.filename, q.file_size, q.compress_size, f'{q.CRC:08x}', int(dataset_tail(q.filename) is not None)])
    parents = collections.Counter(str(PurePosixPath(q.filename).parent) for q in main)
    print('WAV parent folders:', len(parents), 'folder size histogram:', dict(collections.Counter(parents.values())), flush=True)
    print('Example parent folders:', parents.most_common(8), flush=True)
    # The release README documents recording/file/session indexes under dataset/metadata/.
    metadata = [q for q in entries if (t := dataset_tail(q.filename)) and t[0].lower() == 'metadata']
    print('Metadata directory members:', len(metadata), flush=True)
    print('Metadata paths:', [(q.filename,q.file_size) for q in metadata[:50]], flush=True)
    # Download only the small tabular indexes, not audio or archived models.
    candidates = [q for q in metadata if q.filename.lower().endswith(('.csv','.tsv','.json')) and 0 < q.file_size <= MAX_MEMBER]
    candidates.sort(key=lambda q: (not q.filename.lower().endswith('.csv'), q.filename))
    copied=[]; summaries={}; used=0; dest=out/'metadata'; dest.mkdir(exist_ok=True)
    for q in candidates:
        if used+q.file_size>MAX_METADATA:
            continue
        payload=z.read(q) # zipfile verifies CRC
        used+=len(payload)
        p=dest/(hashlib.sha256(q.filename.encode()).hexdigest()[:12]+'_'+PurePosixPath(q.filename).name)
        p.write_bytes(payload)
        copied.append(dict(member=q.filename, local=p.name, bytes=len(payload), crc32=f'{q.CRC:08x}', sha256=hashlib.sha256(payload).hexdigest()))
        if q.filename.lower().endswith('.csv'):
            try:
                s=csv_summary(payload); summaries[q.filename]=s
                print('\nINDEX:',q.filename,'rows:',s['rows'],'columns:',s['columns'],flush=True)
                print('Low-cardinality fields:',json.dumps(s['small_cardinality_values'],ensure_ascii=False),flush=True)
                # Print compact examples but retain full examples in audit JSON.
                print('Example row:',json.dumps(s['examples'][:1],ensure_ascii=False)[:5000],flush=True)
            except (ValueError,csv.Error) as e:
                print('Index not interpreted:',q.filename,str(e),flush=True)
    # Probe recording JSONs in distinct folders, only small files, no label inference.
    sidecars=[q for q in entries if (t:=dataset_tail(q.filename)) and t[0].lower()!='metadata' and q.filename.lower().endswith('.json') and 0<q.file_size<=128*1024]
    byfolder={}
    for q in sorted(sidecars,key=lambda q:q.filename):
        byfolder.setdefault(str(PurePosixPath(q.filename).parent),q)
    seq=list(byfolder.values()); chosen=[]
    if seq:
        chosen=[seq[i] for i in sorted({round(k*(len(seq)-1)/5) for k in range(6)})]
    for q in chosen:
        if used+q.file_size>MAX_METADATA:break
        payload=z.read(q); used+=len(payload)
        p=dest/(hashlib.sha256(q.filename.encode()).hexdigest()[:12]+'_'+PurePosixPath(q.filename).name);p.write_bytes(payload)
        copied.append(dict(member=q.filename,local=p.name,bytes=len(payload),crc32=f'{q.CRC:08x}',sha256=hashlib.sha256(payload).hexdigest()))
        print('\nRECORDING JSON:',q.filename,flush=True)
        print(payload.decode('utf-8',errors='replace')[:3500],flush=True)
    summary=dict(doi=DOI,source_url=URL,expected_md5=MD5,expected_sha256=SHA256,
                 archive_members=len(entries),all_wav=len(wavs),dataset_wav=len(main),
                 expected_dataset_wav=4368,expected_recordings={'drone':200,'field_background':28,'controlled_replay':45},
                 wav_parent_folders=len(parents),metadata_members=len(metadata),copied_metadata=copied,
                 csv_summaries=summaries,recording_json_count=len(sidecars),metadata_bytes=used,
                 model_access=False,audio_contents_verified=False,
                 structural_count_match=len(main)==4368,labels_verified=False)
    save_json(out/'audit.json',summary)
    print('\nAudit output:',out,flush=True)
    if strict:
        print('Published WAV count matches:',summary['structural_count_match'],flush=True)
        print('Metadata audit complete; class mapping and channel identity must be checked before scoring.',flush=True)
    return summary


def selftest():
    import tempfile
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        z.writestr('package/dataset/audio/rec1/channel_0.wav',b'not-read')
        z.writestr('package/dataset/audio/rec1/record.json','{"recording_id":"rec1","label":"uav"}')
        z.writestr('package/dataset/metadata/recordings.csv','id,label\nrec1,uav\nrec2,background\n')
        z.writestr('package/validation/calibration/channel_0.wav',b'not-read')
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(b) as z:
        s=inspect(z,Path(tmp),strict=False)
        require(s['dataset_wav']==1 and s['all_wav']==2,'Main/calibration separation failed')
        require(len(s['copied_metadata'])==2 and next(iter(s['csv_summaries'].values()))['rows']==2,'Metadata audit failed')
        require(not s['model_access'] and not s['audio_contents_verified'],'Audit scope failed')
    print('Synthetic ZIP inventory, metadata and calibration exclusion: PASS')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        selftest();return
    if a.archive:
        print('Verifying local archive SHA256...',flush=True)
        with a.archive.open('rb') as f:require(hashlib.file_digest(f,'sha256').hexdigest()==SHA256,'Archive SHA256 mismatch')
        with zipfile.ZipFile(a.archive) as z:s=inspect(z,OUT)
        s.update(mode='local',full_archive_verified=True)
    else:
        print('Inspecting remote ZIP using HTTP byte ranges; no full download...',flush=True)
        with RangeZIP(URL) as r:
            with zipfile.ZipFile(r) as z:s=inspect(z,OUT)
            s.update(mode='remote_ranges',archive_bytes=r.size,downloaded_bytes=r.bytes_read,etag=r.validator,full_archive_verified=False)
    save_json(OUT/'audit.json',s)
    print('Transport summary:',{k:s.get(k) for k in ['mode','archive_bytes','downloaded_bytes','full_archive_verified']},flush=True)
    print('No audio extraction or model inference performed.',flush=True)

if __name__=='__main__':main()
