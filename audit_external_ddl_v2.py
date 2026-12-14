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
OUT = Path('data/external/ddl/audit_v2')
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
    # Probe at most 3 per class, spread by archive order; no predictions.
    probes=[]
    for c in CLASSES:
        rs=[r for r in rows if r['source_class']==c]
        require(rs,f'No class {c}')
        for i in sorted(set([0,len(rs)//2,len(rs)-1])):
            r=rs[i];q=byname[r['member']];require(q.file_size<=64*1024*1024,'Unexpected large WAV probe')
            payload=z.read(q);rate,x=wavfile.read(io.BytesIO(payload));require(x.ndim in (1,2) and len(x)>0,'Bad WAV shape')
            item={**r,'sample_rate':int(rate),'samples':len(x),'channels':1 if x.ndim==1 else x.shape[1],'dtype':str(x.dtype),'duration_s':len(x)/rate,'sha256':hashlib.sha256(payload).hexdigest()};probes.append(item)
            print('WAV probe',c,rate,item['channels'],x.dtype,len(x),f"{item['duration_s']:.6f}s",PurePosixPath(q.filename).name,flush=True)
    with (out/'wav_probes.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(probes[0]));w.writeheader();w.writerows(probes)
    return dict(wav_members=len(rows),timestamp_formats=dict(collections.Counter(r['timestamp_format'] for r in rows)),classes=dict(collections.Counter(r['source_class'] for r in rows)),groups=len(groups),mixed_label_groups=mixed,duplicate_sequence_pairs=duplicates,sequence_increments=gaps.most_common(10),adjacent_timestamp_ms=timestamps.most_common(10),probe_formats=list(sorted(set((p['sample_rate'],p['channels'],p['dtype'],p['samples']) for p in probes))))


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
        buf=io.BytesIO();wavfile.write(buf,48000,np.zeros((4800,8),np.int16))
        with zipfile.ZipFile(p,'w') as z:
            for i,c in enumerate(CLASSES):
                for j in range(3):
                    for style in ('actual','documented'):
                        if style=='actual':
                            name=f'real_data/290321-T{i:03d}/20210329141240{c}0000100052930R290321-T{i:03d}-{j:06d}.wav'
                        else:
                            name=f'{1640995200000+j*100:013d}{c}0000100052930R{i:06d}{i:06d}{j:06d}.wav'
                        z.writestr(name,buf.getvalue())
        with zipfile.ZipFile(p) as z:
            result=inventory(z,Path(d)/'out')
        require(result['wav_members']==18 and result['groups']==6 and dict(result['adjacent_timestamp_ms'])=={100:6,0:6} and result['probe_formats']==[(48000,8,'int16',4800)],'Selftest failed')
    print('Actual-name regression, both formats, class validation, synthetic ZIP and WAV checks: PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:selftest();return
    OUT.mkdir(parents=True,exist_ok=True)
    # Never leave a stale PASS marker from an earlier audit.
    (OUT/'audit.json').unlink(missing_ok=True)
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
            raise SystemExit(f'Remote audit could not complete: {e}\nIf metadata parsing failed, send the unmatched examples; downloading the archive will not fix a parser error. For a genuine HTTP range failure only, use --archive PATH with a local ZIP. No inference performed.') from e
    s.update(doi='10.5281/zenodo.6459183',source_url=URL,expected_md5=MD5,model_access=False)
    (OUT/'audit.json').write_text(json.dumps(s,indent=2),encoding='utf-8');print(json.dumps(s,indent=2));print('DDL AUDIT PASS. Saved:',OUT.resolve())

if __name__=='__main__':main()
