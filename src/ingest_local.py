"""Local-only extraction of the exact Akhbarona source used by this study."""
from pathlib import Path
import zipfile,re,hashlib,shutil
from data import write_jsonl,sha256

def ingest(archive,data_dir):
 archive=Path(archive);data=Path(data_dir);data.mkdir(parents=True,exist_ok=True)
 expected='e80a437e19db95fb455d6dee39602351fb953168fab09b9a2c65e75903364ef5'
 if sha256(archive)!=expected:raise ValueError('Archive differs from the measured study; use a new explicitly documented study.')
 inner_dir=data/'publisher_archives';inner_dir.mkdir(exist_ok=True)
 with zipfile.ZipFile(archive) as outer:
  for name in ['Akhbarona.zip','Arabiya.zip','Khaleej.zip','SANAD_SUBSET.zip']:
   target=inner_dir/name
   if not target.exists():
    with outer.open(name) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst)
 records=[];out=data/'extracted/SANAD_SUBSET'
 from preprocessing import clean
 with zipfile.ZipFile(inner_dir/'SANAD_SUBSET.zip') as z:
  for info in z.infolist():
   name=info.filename.replace('\\','/');parts=name.split('/')
   if info.is_dir() or parts[0].lower()!='akhbarona':continue
   blob=z.read(info);text=blob.decode('utf-8-sig');title='';body=text
   match=re.match(r'\s*Title\s*\r?\n(.*?)\r?\n\s*\r?\nBody\s*\r?\n(.*)',text,re.S)
   if match:title,body=match.group(1).strip(),match.group(2).strip()
   elif re.match(r'^\s*Body\s*\r?\n',text):body=re.sub(r'^\s*Body\s*\r?\n','',text).strip()
   dest=(out/name).resolve()
   if not dest.is_relative_to(out.resolve()):raise ValueError('Unsafe ZIP path')
   dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():dest.write_bytes(blob)
   records.append({'id':hashlib.sha256(('SANAD_SUBSET/'+name+'\0'+body).encode()).hexdigest()[:24],'text':body,'title':title,'label':parts[-2],'publisher':'akhbarona','source_path':'SANAD_SUBSET/'+name,'original_partition':parts[1],'canonical_hash':hashlib.sha256(clean(body).encode()).hexdigest()})
 target=data/'akhbarona_source.jsonl'
 if target.exists():
  from data import read_jsonl
  if read_jsonl(target)!=records:raise ValueError('Existing source JSONL differs; refusing overwrite')
 else:write_jsonl(target,records)
 print('Local Akhbarona records:',len(records));return records
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--data',required=True);a=p.parse_args();ingest(a.archive,a.data)
