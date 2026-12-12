"""SANAD ingestion, exact near-duplicate filtering, sample and frozen split."""
from __future__ import annotations
import csv,hashlib,json,math,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from preprocessing import clean

LABEL_ALIASES={'culture':'Culture','finance':'Finance','economy':'Finance','medical':'Medical','health':'Medical','politics':'Politics','religion':'Religion','sports':'Sports','sport':'Sports','tech':'Tech','technology':'Tech','ثقافة':'Culture','اقتصاد':'Finance','صحة':'Medical','سياسة':'Politics','دين':'Religion','رياضة':'Sports','تقنية':'Tech'}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def json_write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f:return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def label_from_path(name):
    for part in reversed(Path(name).parts[:-1]):
        key=part.casefold().strip()
        if key in LABEL_ALIASES:return LABEL_ALIASES[key]
    return None

def read_records(path):
    path=Path(path)
    if not path.exists(): raise FileNotFoundError(f'SANAD input does not exist: {path}')
    records=[]
    if path.is_dir():
        for p in sorted(path.rglob('*.txt')):
            label=label_from_path(str(p.relative_to(path)))
            if label:records.append({'text':p.read_text(encoding='utf-8-sig'),'label':label,'source_path':p.relative_to(path).as_posix()})
    elif path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as archive:
            for info in sorted(archive.infolist(),key=lambda x:x.filename):
                if not info.filename.lower().endswith('.txt') or info.is_dir():continue
                label=label_from_path(info.filename)
                if label:
                    if info.file_size>10_000_000:raise ValueError('Unexpectedly large text record')
                    records.append({'text':archive.read(info).decode('utf-8-sig'),'label':label,'source_path':info.filename})
    elif path.suffix.lower()=='.csv':
        with path.open(encoding='utf-8-sig',newline='') as f:records=list(csv.DictReader(f))
    elif path.suffix.lower()=='.jsonl':records=read_jsonl(path)
    else:raise ValueError('Use a SANAD directory, ZIP, UTF-8 CSV or JSONL with text,label fields')
    if not records:raise ValueError('No SANAD records found. Expected class folders or text,label columns.')
    for i,row in enumerate(records):
        if not str(row.get('text','')).strip() or not str(row.get('label','')).strip():
            raise ValueError(f'Record {i} needs nonempty text and label')
        label=str(row['label']).strip()
        row['label']=LABEL_ALIASES.get(label.casefold(),label)
        row['source_path']=row.get('source_path',f'{path.name}:row:{i}')
        row['id']=hashlib.sha256((row['source_path']+'\0'+row['text']).encode()).hexdigest()[:24]
    return records

def deduplicate(records,threshold=0.85,min_tokens=15):
    """Exact normalized duplicates and exact Jaccard >= threshold on word trigrams.
    Prefix filtering under one global shingle ordering is a lossless candidate filter.
    All edges are unioned; a cluster is entirely discarded on conflicting labels.
    """
    normalized=[];short=0
    for row in records:
        text=clean(row['text'],True);words=text.split()
        if len(words)<min_tokens:short+=1;continue
        normalized.append((row,text,words))
    parents=list(range(len(normalized)))
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b:parents[max(a,b)]=min(a,b)
    exact={};shingle_sets=[];frequencies=Counter()
    for i,(_,text,words) in enumerate(normalized):
        if text in exact:union(i,exact[text])
        else:exact[text]=i
        shingles={tuple(words[j:j+3]) for j in range(len(words)-2)}
        shingle_sets.append(shingles);frequencies.update(shingles)
    global_order={s:i for i,s in enumerate(sorted(frequencies,key=lambda s:(frequencies[s],s)))}
    postings=defaultdict(list);comparisons=0;edges=0
    # Ascending cardinality enables length pruning.
    for i in sorted(range(len(shingle_sets)),key=lambda j:(len(shingle_sets[j]),j)):
        ss=shingle_sets[i];n=len(ss)
        ordered=sorted((global_order[s] for s in ss))
        prefix=ordered[:n-math.ceil(threshold*n)+1]
        candidates=set()
        for s in prefix:candidates.update(postings[s])
        for j in candidates:
            other=shingle_sets[j]
            if len(other)<threshold*n or root(i)==root(j):continue
            comparisons+=1
            intersection=len(ss&other)
            if intersection/(n+len(other)-intersection)>=threshold:
                union(i,j);edges+=1
        for s in prefix:postings[s].append(i)
    clusters=defaultdict(list)
    for i in range(len(normalized)):clusters[root(i)].append(i)
    retained=[];discarded=[];conflicts=0
    for group in clusters.values():
        labels={normalized[i][0]['label'] for i in group}
        gid=hashlib.sha256('\n'.join(sorted(normalized[i][0]['id'] for i in group)).encode()).hexdigest()[:24]
        if len(labels)>1:
            conflicts+=len(group)
            for i in group:discarded.append({'id':normalized[i][0]['id'],'reason':'conflicting_duplicate_cluster','cluster':gid})
            continue
        chosen=min(group,key=lambda i:normalized[i][0]['id'])
        row=dict(normalized[chosen][0]);row['cluster']=gid;retained.append(row)
        for i in group:
            if i!=chosen:discarded.append({'id':normalized[i][0]['id'],'reason':'duplicate','cluster':gid})
    retained.sort(key=lambda x:x['id'])
    return retained, {'raw_records':len(records),'too_short':short,'exact_unique_normalized':len(exact),'near_threshold':threshold,'near_candidates_checked':comparisons,'near_edges':edges,'conflict_records_removed':conflicts,'retained':len(retained),'discarded':discarded}

def prepare(input_path,external_dir,results_dir,provenance_path,per_class=2000,seed=2026,expected_dataset="SANAD"):
    out=Path(external_dir);results=Path(results_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'splits.json').exists():raise FileExistsError('Frozen split already exists. Use a new external directory for a new study.')
    provenance=json.loads(Path(provenance_path).read_text(encoding='utf-8-sig'))
    for field in ['dataset','source_url','version','license','license_evidence','verified_by']:
        if not provenance.get(field) or str(provenance[field]).lower() in ('unknown','pending','todo'):
            raise ValueError(f'Provenance needs verified {field}; do not guess the licence')
    if provenance['dataset'].upper()!=expected_dataset:raise ValueError('The university requires SANAD; provenance dataset does not match')
    records=read_records(input_path)
    cleaned,audit=deduplicate(records)
    rng=np.random.default_rng(seed);by_label=defaultdict(list)
    for row in cleaned:by_label[row['label']].append(row)
    if len(by_label)<2:raise ValueError('At least two classes required')
    sample=[]
    for label,rows in sorted(by_label.items()):
        chosen=rng.choice(len(rows),min(per_class,len(rows)),replace=False)
        sample.extend(rows[int(i)] for i in sorted(chosen))
    if any(n<20 for n in Counter(r['label'] for r in sample).values()):raise ValueError('Need at least 20 retained records per class')
    labels=[r['label'] for r in sample];idx=np.arange(len(sample))
    train,remainder=train_test_split(idx,test_size=0.30,stratify=labels,random_state=seed)
    val,test=train_test_split(remainder,test_size=0.5,stratify=[labels[i] for i in remainder],random_state=seed)
    split={name:[sample[int(i)]['id'] for i in sorted(indices)] for name,indices in [('train',train),('validation',val),('test',test)]}
    assert not(set(split['train'])&set(split['validation']) or set(split['train'])&set(split['test']) or set(split['validation'])&set(split['test']))
    write_jsonl(out/'sample.jsonl',sample);json_write(out/'splits.json',split)
    counts={name:dict(Counter(sample[int(i)]['label'] for i in indices)) for name,indices in [('train',train),('validation',val),('test',test)]}
    audit.update({'raw_class_counts':dict(Counter(r['label'] for r in records)),'retained_class_counts':dict(Counter(r['label'] for r in cleaned)),'sample_size':len(sample),'sample_per_class_cap':per_class,'split_seed':seed,'split_counts':counts,'sample_sha256':sha256(out/'sample.jsonl'),'splits_sha256':sha256(out/'splits.json'),'source_sha256':sha256(input_path) if Path(input_path).is_file() else None,'provenance':provenance,'semantic_deduplication_limit':'Lexical near duplicates at Jaccard >=0.85 are removed. Paraphrases and separate stories about the same event may remain.'})
    json_write(results/'dataset_audit.json',audit)
    json_write(results/'split_manifest.json',split)
    return audit

def load_splits(external_dir):
    p=Path(external_dir);rows=read_jsonl(p/'sample.jsonl');by_id={r['id']:r for r in rows}
    split=json.loads((p/'splits.json').read_text())
    return {name:[by_id[x] for x in ids] for name,ids in split.items()}
