"""Read-only DDL archive audit. No model access, training or extraction.
Default: try HTTP byte ranges; --archive PATH uses an existing local ZIP.
"""
import argparse
import collections
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import zipfile
from urllib.request import Request, urlopen

from scipy.io import wavfile
import numpy as np

URL = 'https://zenodo.org/records/6459183/files/MLSP_2022_Real_Data.zip?download=1'
MD5 = '4a6d4da4e1c732550c1ccd8d29dd16f8'
OUT = Path('data/external/ddl/audit_v3')
CLASSES = ('MINI', 'PRO4', 'XXXX')
PAT_DOCUMENTED = re.compile(r'^(\d{13})(MINI|PRO4|XXXX)(.{3})(.{3})(.{3})(.{4})(R)(.{6})(.{6})(\d{6})$')

# Observed archive convention: calendar time to seconds; flight-session-sequence.
PAT_ACTUAL = re.compile(r'^(\d{14})(MINI|PRO4|XXXX)(.{3})(.{3})(.{3})(.{4})(R)([A-Za-z0-9]+)-([A-Za-z0-9]+)-(\d{6})$')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


class RangeZIP(io.RawIOBase):
    """Seekable range-only reader. Reject servers that return the full file."""
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.pos = 0
        self.block = 1024 * 1024
        self.cache = collections.OrderedDict()
        self.validator = None
        self.size = None
        _, self.size = self.fetch(0, 0)
        self.bytes_read = 1
    def fetch(self, start, end):
        headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity', 'User-Agent': 'DDL-archive-audit/1.0'}
        if self.validator:
            headers['If-Range'] = self.validator
        with urlopen(Request(self.url, headers=headers), timeout=90) as r:
            require(r.status == 206, f'Server did not honor byte range (HTTP {r.status}); use --archive')
            m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range',''))
            require(m is not None, 'Missing Content-Range')
            a,b,n = map(int,m.groups())
            require(a == start and b == end and (self.size is None or n == self.size), 'Unexpected byte range/archive length')
            tag = r.headers.get('ETag')
            if tag and not tag.startswith('W/'):
                require(self.validator is None or self.validator == tag, 'Remote archive changed')
                self.validator = tag
            data = r.read(end-start+2)
            require(len(data) == end-start+1, 'Truncated or oversized range')
            return data,n
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        p = offset if whence == 0 else self.pos+offset if whence == 1 else self.size+offset if whence == 2 else -1
        require(p >= 0, 'Invalid seek'); self.pos = p; return p
    def read(self, n=-1):
        n = self.size-self.pos if n < 0 else min(n,self.size-self.pos)
        if n <= 0: return b''
        pieces=[]
        while n:
            k=self.pos//self.block
            start=k*self.block
            if k not in self.cache:
                z,_=self.fetch(start,min(start+self.block,self.size)-1)
                self.bytes_read += len(z);self.cache[k]=z
                if len(self.cache)>16:self.cache.popitem(last=False)
            z=self.cache[k];self.cache.move_to_end(k)
            off=self.pos-start;take=min(n,len(z)-off)
            pieces.append(z[off:off+take]);self.pos+=take;n-=take
        return b''.join(pieces)


def parse(name):
    path=PurePosixPath(name)
    stem=path.stem
    m=PAT_ACTUAL.fullmatch(stem)
    fmt='calendar_seconds'
    if m is None:
        m=PAT_DOCUMENTED.fullmatch(stem)
        fmt='epoch_milliseconds'
    if m is None: return None
    t,c,b,r,a,temp,typ,flight,session,seq=m.groups()
    try:
        if fmt=='calendar_seconds':
            dt=datetime.strptime(t,'%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
            timestamp_ms=int(dt.timestamp())*1000
            precision_ms=1000
        else:
            timestamp_ms=int(t)
            dt=datetime.fromtimestamp(timestamp_ms/1000,tz=timezone.utc)
            precision_ms=1
    except (ValueError, OverflowError, OSError):
        return None
    # Keep raw metadata; no guessing meanings of missing-value sentinels.
    return dict(member=name,timestamp_raw=t,timestamp_ms=timestamp_ms,
                timestamp_precision_ms=precision_ms,timestamp_format=fmt,
                timestamp_utc=dt.isoformat(),source_class=c,
                label='background' if c=='XXXX' else 'drone',bearing_raw=b,
                range_raw=r,altitude_raw=a,temperature_raw=temp,flight=flight,
                session=session,sequence=int(seq),archive_folder=str(path.parent))


def inventory(z, out):
    entries=[q for q in z.infolist() if not q.is_dir()]
    audio=[q for q in entries if q.filename.lower().endswith('.wav')]
    print('Archive members:',len(entries),'WAV:',len(audio),flush=True)
    print('Extensions:',dict(collections.Counter(PurePosixPath(q.filename).suffix.lower() for q in entries).most_common(15)))
    rows=[];bad=[];byname={}
    for q in audio:
        row=parse(q.filename)
        if row is None: bad.append(q.filename);continue
        row.update(zip_crc32=f'{q.CRC:08x}',uncompressed_bytes=q.file_size)
        rows.append(row);byname[q.filename]=q
    print('Parsed / unmatched WAV names:',len(rows),len(bad))
    print('Unmatched examples:',bad[:10]); print('Example parsed:',rows[:1])
    print('Timestamp formats:',dict(collections.Counter(r['timestamp_format'] for r in rows)))
    print('Unmatched name patterns (length, class token):',collections.Counter((len(PurePosixPath(n).stem), re.sub(r'[^A-Z]','',PurePosixPath(n).stem)[:8]) for n in bad).most_common(20))
    out.mkdir(parents=True,exist_ok=True)
    (out/'unmatched_wav_names.txt').write_text('\n'.join(bad),encoding='utf-8')
    if rows:
        with (out/'inventory.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    require(rows and not bad,'Cannot safely interpret all WAV names; inspect unmatched examples. No inference performed.')
    require(len(byname)==len(rows),'Duplicate archive member paths')
    # Group by actual flight + recording identifiers, never concatenate across them.
    groups=collections.defaultdict(list)
    for row in rows:groups[(row['archive_folder'],row['flight'],row['session'])].append(row)
    gaps=collections.Counter(); mixed=0; duplicates=0; timestamps=collections.Counter(); summary=[]
    for (folder,fl,sess),rs in sorted(groups.items()):
        rs.sort(key=lambda r:(r['sequence'],r['timestamp_ms'],r['member']))
        cls=collections.Counter(r['source_class'] for r in rs);mixed+=len(cls)>1
        dups=sum(a['sequence']==b['sequence'] for a,b in zip(rs,rs[1:]));duplicates+=dups
        for a,b in zip(rs,rs[1:]):
            d=b['sequence']-a['sequence'];gaps[d]+=1
            if d==1:timestamps[b['timestamp_ms']-a['timestamp_ms']]+=1
        summary.append(dict(archive_folder=folder,flight=fl,session=sess,members=len(rs),MINI=cls['MINI'],PRO4=cls['PRO4'],XXXX=cls['XXXX'],duplicate_sequence_pairs=dups))
    with (out/'sessions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print('Class counts:',dict(collections.Counter(r['source_class'] for r in rows)))
    print('Flight / recording groups:',len(set(r['flight'] for r in rows)),len(groups),'mixed-label groups:',mixed,'duplicate sequence pairs:',duplicates)
    print('Sequence increments:',gaps.most_common(10));print('Timestamp increments for adjacent sequences (ms):',timestamps.most_common(10))
    print('Calendar timestamps have one-second precision; repeated timestamps are expected for subsecond clips. Use sequence and WAV duration, not timestamp differences alone, for continuity.')
    print('Recording group examples:',summary[:5])
    # Probe only classes actually present. Record invalid audio separately from
    # transport/CRC errors (which must propagate). Do not infer absent labels.
    probes=[]; invalid=[]; class_counts=collections.Counter(r['source_class'] for r in rows)
    for c in CLASSES:
        rs=[r for r in rows if r['source_class']==c]
        if not rs:
            print('Class absent in inventory:',c,flush=True);continue
        sizes=collections.Counter(r['uncompressed_bytes'] for r in rs)
        print('WAV member size histogram',c,sizes.most_common(12),flush=True)
        # Original 3 probes + two quartiles; inspect up to 3 anomalous sizes.
        indices=set([0,len(rs)//4,len(rs)//2,3*len(rs)//4,len(rs)-1])
        unusual=sorted(sizes,key=lambda x:(sizes[x],x))
        modal=sizes.most_common(1)[0][0]
        for size in [v for v in unusual if v!=modal][:3]:
            indices.add(next(i for i,r in enumerate(rs) if r['uncompressed_bytes']==size))
        for i in sorted(indices):
            r=rs[i];q=byname[r['member']];require(q.file_size<=64*1024*1024,'Unexpected large WAV probe')
            payload=z.read(q) # ZIP CRC and remote errors are not bad WAVs.
            item={**r,'sample_rate':None,'samples':None,'channels':None,'dtype':None,'duration_s':None,'sha256':hashlib.sha256(payload).hexdigest(),'status':'invalid','reason':''}
            try:
                rate,x=wavfile.read(io.BytesIO(payload))
                item.update(sample_rate=int(rate),samples=int(x.shape[0]) if x.ndim else 0,channels=1 if x.ndim==1 else (int(x.shape[1]) if x.ndim==2 else None),dtype=str(x.dtype),duration_s=(len(x)/rate if x.ndim and rate>0 else None))
                require(x.ndim in (1,2) and len(x)>0 and rate>0,'Empty or unsupported WAV shape')
                require(x.ndim==2 and x.shape==(9600,8) and rate==96000 and x.dtype==np.int32,'Unexpected format; expected 9600 x 8 int32 at 96000 Hz')
                item['status']='valid'
            except (ValueError, EOFError, OSError, NotImplementedError) as e:
                item['reason']=str(e);invalid.append(item)
            probes.append(item)
            print('WAV probe',c,item['status'],item['sample_rate'],item['channels'],item['dtype'],item['samples'],item['duration_s'],PurePosixPath(q.filename).name,item['reason'],flush=True)
    fields=list(probes[0])
    for filename,records in [('wav_probes.csv',probes),('invalid_wav_probes.csv',invalid)]:
        with (out/filename).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    valid=[p for p in probes if p['status']=='valid']
    valid_classes=collections.Counter(p['source_class'] for p in valid)
    # Prepare a metadata-only inventory of nonoverlapping candidate windows.
    # File size is only a conservative screen, NOT proof of valid audio.
    # No crossing missing sequence numbers, >1-second calendar gaps, or sessions.
    rejected={p['member'] for p in invalid}
    candidates=[]; skipped=0
    for (folder,fl,sess),rs in sorted(groups.items()):
        buf=[]
        for r in rs:
            if r['member'] in rejected or r['uncompressed_bytes']<9600*8*4:
                buf=[];skipped+=1;continue
            if buf:
                a=buf[-1];delta=r['timestamp_ms']-a['timestamp_ms']
                valid_delta=(delta in (0,1000)) if r['timestamp_format']=='calendar_seconds' else (90<=delta<=110)
                if r['sequence']!=a['sequence']+1 or r['source_class']!=a['source_class'] or not valid_delta:
                    buf=[]
            buf.append(r)
            if len(buf)==10:
                # Across ten 0.1-s segments the first and last starts differ by 0.9 s.
                span=buf[-1]['timestamp_ms']-buf[0]['timestamp_ms']
                span_ok=(span in (0,1000)) if buf[0]['timestamp_format']=='calendar_seconds' else (810<=span<=990)
                if span_ok:
                    candidates.append(dict(archive_folder=folder,flight=fl,session=sess,source_class=r['source_class'],label=r['label'],start_sequence=buf[0]['sequence'],end_sequence=r['sequence'],start_timestamp_raw=buf[0]['timestamp_raw'],range_raw_start=buf[0]['range_raw'],range_raw_end=r['range_raw'],members_json=json.dumps([q['member'] for q in buf]),zip_crc32_json=json.dumps([q['zip_crc32'] for q in buf])))
                buf=[]
    if candidates:
        with (out/'candidate_windows.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(candidates[0]));w.writeheader();w.writerows(candidates)
    cc=collections.Counter(c['source_class'] for c in candidates)
    print('Valid / invalid WAV probes:',len(valid),len(invalid))
    print('Valid probe classes:',dict(valid_classes))
    print('Metadata-only 1-second candidate windows:',dict(cc))
    print('Members skipped by minimum size or known invalid probe:',skipped)
    print('Candidate audio contents and continuity must be verified during extraction.')
    scope='binary' if class_counts['XXXX'] else 'positive_only'
    if scope=='positive_only':print('POSITIVE-ONLY BENCHMARK: no real background labels. PFA, BA and AUC are unavailable.')
    require(all(valid_classes[c]>0 for c in class_counts),'At least one present class has no valid audio probes; inspect saved probe reports.')
    require(all(cc[c]>0 for c in class_counts),'At least one present class has no eligible candidate windows.')
    return dict(wav_members=len(rows),timestamp_formats=dict(collections.Counter(r['timestamp_format'] for r in rows)),classes=dict(class_counts),groups=len(groups),mixed_label_groups=mixed,duplicate_sequence_pairs=duplicates,sequence_increments=gaps.most_common(10),adjacent_timestamp_ms=timestamps.most_common(10),probe_formats=list(sorted(set((p['sample_rate'],p['channels'],p['dtype'],p['samples']) for p in valid))),valid_probes=len(valid),invalid_probes=len(invalid),candidate_windows=dict(cc),benchmark_scope=scope,all_audio_verified=False)


def selftest():
    example='real_data/290321-T004/20210329141240MINI0030240312886R290321-T004-005236.wav'
    r=parse(example)
    require(r is not None and r['flight']=='290321' and r['session']=='T004' and r['sequence']==5236 and r['range_raw']=='024' and r['altitude_raw']=='031' and r['timestamp_precision_ms']==1000,'Actual filename regression failed')
    require(parse(example.replace('MINI','XXXX'))['label']=='background','Background parse failed')
    require(parse(example.replace('MINI','PRO4'))['label']=='drone','PRO4 parse failed')
    require(parse(example.replace('MINI','BOAT')) is None,'Unknown class accepted')
    require(parse(example.replace('20210329','20210230')) is None,'Invalid calendar accepted')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'test.zip'
        buf=io.BytesIO();wavfile.write(buf,96000,np.zeros((9600,8),np.int32))
        empty=io.BytesIO();wavfile.write(empty,96000,np.zeros((0,8),np.int32))
        for classes in [('MINI','PRO4'),CLASSES]:
            with zipfile.ZipFile(p,'w') as z:
                for i,c in enumerate(classes):
                    for j in range(21):
                        name=f'real_data/290321-T{i:03d}/202103291412{40+j//10:02d}{c}0000100052930R290321-T{i:03d}-{j:06d}.wav'
                        z.writestr(name,empty.getvalue() if j==20 else buf.getvalue())
            with zipfile.ZipFile(p) as z:
                result=inventory(z,Path(d)/'out')
            require(result['wav_members']==21*len(classes) and result['groups']==len(classes),'Inventory selftest failed')
            require(result['probe_formats']==[(96000,8,'int32',9600)] and result['invalid_probes']==len(classes),'Probe selftest failed')
            require(result['candidate_windows']=={c:2 for c in classes},'Window selftest failed')
            require(result['benchmark_scope']==('binary' if 'XXXX' in classes else 'positive_only'),'Scope selftest failed')
    print('Filename, missing class, empty WAV, 8-channel format and candidate-window checks: PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:selftest();return
    OUT.mkdir(parents=True,exist_ok=True)
    # Never leave a stale PASS marker from an earlier audit.
    (OUT/'audit.json').unlink(missing_ok=True)
    for filename in ('candidate_windows.csv','wav_probes.csv','invalid_wav_probes.csv'):
        (OUT/filename).unlink(missing_ok=True)
    if a.archive:
        print('Checking official archive MD5 (streaming, no extraction)...',flush=True)
        h=hashlib.md5()
        with a.archive.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        require(h.hexdigest()==MD5,'Archive MD5 does not match the Zenodo release')
        with zipfile.ZipFile(a.archive) as z:s=inventory(z,OUT)
        s.update(mode='local',archive_md5=MD5,full_archive_verified=True)
    else:
        print('Trying remote ZIP inventory via HTTP byte ranges; no full download...',flush=True)
        try:
            with RangeZIP(URL) as r:
                with zipfile.ZipFile(r) as z:s=inventory(z,OUT)
                s.update(mode='remote_ranges',archive_bytes=r.size,downloaded_bytes=r.bytes_read,etag=r.validator,full_archive_verified=False)
        except Exception as e:
            raise SystemExit(f'Remote audit could not complete: {e}\nInspect the saved inventory and probe reports; a full download will not fix invalid audio or metadata. For a genuine HTTP range failure only, use --archive PATH with a local ZIP. No inference performed.') from e
    s.update(doi='10.5281/zenodo.6459183',source_url=URL,expected_md5=MD5,model_access=False)
    (OUT/'audit.json').write_text(json.dumps(s,indent=2),encoding='utf-8');print(json.dumps(s,indent=2));print('DDL AUDIT PASS. Saved:',OUT.resolve())

if __name__=='__main__':main()
