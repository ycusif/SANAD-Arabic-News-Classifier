"""Local SANAD study preparation; no network. Does not merge publishers or releases."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,json,time
import numpy as np
from sklearn.model_selection import train_test_split
from data import read_jsonl,write_jsonl,json_write,sha256,deduplicate
from preprocessing import clean

def prepare_real(root,cap=700,candidate_cap=1000,data_dir=None,results_dir=None):
 root=Path(root);data=Path(data_dir) if data_dir else root/'data_external';results=Path(results_dir) if results_dir else root/'D01 New Team 1/results'
 if (data/'splits.json').exists():raise RuntimeError('Frozen real split exists; inspect rather than overwrite')
 records=read_jsonl(data/'akhbarona_source.jsonl');groups=defaultdict(list)
 for r in records:groups[r['canonical_hash']].append(r)
 unique=[];conflicts=[];exact_removed=0;short=0;missing_title=0
 for h,group in sorted(groups.items()):
  if len({r['label'] for r in group})>1:
   conflicts.extend(r['id'] for r in group);continue
  r=min(group,key=lambda r:r['id']);exact_removed+=len(group)-1
  if len(clean(r['text']).split())<15:short+=1;continue
  if not r['title'].strip():missing_title+=1;continue
  unique.append(r)
 rng=np.random.default_rng(2026);by_class=defaultdict(list)
 for r in unique:by_class[r['label']].append(r)
 candidates=[]
 for label,rows in sorted(by_class.items()):
  rows.sort(key=lambda r:r['id']);indices=rng.choice(len(rows),min(candidate_cap,len(rows)),replace=False)
  candidates.extend(rows[int(i)] for i in sorted(indices))
 print('Near-duplicate audit candidates:',len(candidates),flush=True)
 retained,near=deduplicate(candidates)
 sampled=[]
 for label in sorted(by_class):
  rows=sorted([r for r in retained if r['label']==label],key=lambda r:r['id'])
  selected=rng.choice(len(rows),min(cap,len(rows)),replace=False);sampled.extend(rows[int(i)] for i in sorted(selected))
 labels=[r['label'] for r in sampled];idx=np.arange(len(sampled))
 train,remaining=train_test_split(idx,test_size=.3,stratify=labels,random_state=2026)
 val,test=train_test_split(remaining,test_size=.5,stratify=[labels[i] for i in remaining],random_state=2026)
 indices={'train':train,'validation':val,'test':test};splits={name:[sampled[int(i)]['id'] for i in sorted(ids)] for name,ids in indices.items()}
 write_jsonl(data/'sample.jsonl',sampled);json_write(data/'splits.json',splits)
 provenance={'dataset':'SANAD','source_url':'https://data.mendeley.com/','version':'Exact release unverified; local archive fingerprint identifies this study','license':'Not included in archive; cannot verify from available local metadata','license_evidence':'No licence or metadata files in outer/nested ZIPs; do not assume redistribution rights','verified_by':'Local archive inspection and Windows Zone.Identifier; scope limited to host, filenames and hashes','publisher':'Akhbarona','collection':'SANAD_SUBSET.zip/akhbarona','outer_sha256':sha256(data/'Arabicdataset.zip'),'inner_sha256':sha256(data/'publisher_archives/SANAD_SUBSET.zip'),'release_claim':'Do not claim verified Mendeley V2 without release evidence','redistribution':'Raw news and trained retrieval bundles excluded from submission ZIP'}
 json_write(data/'provenance.json',provenance)
 audit={**near,'raw_records':len(records),'raw_class_counts':dict(Counter(r['label'] for r in records)),'full_collection_exact_duplicates_removed':exact_removed,'full_collection_conflicting_records_removed':len(conflicts),'full_collection_short_removed':short,'full_collection_missing_title_removed':missing_title,'eligible_after_exact_filter':len(unique),'candidate_sample_size':len(candidates),'near_duplicate_audit_scope':'Deterministic stratified candidate sample, after full Akhbarona exact deduplication; all final split records included','retained_class_counts':dict(Counter(r['label'] for r in retained)),'sample_size':len(sampled),'sample_per_class_cap':cap,'candidate_per_class_cap':candidate_cap,'split_seed':2026,'split_counts':{name:dict(Counter(sampled[int(i)]['label'] for i in ids)) for name,ids in indices.items()},'sample_sha256':sha256(data/'sample.jsonl'),'splits_sha256':sha256(data/'splits.json'),'source_sha256':sha256(data/'publisher_archives/SANAD_SUBSET.zip'),'provenance':provenance,'original_split_policy':'Original train/test partitions pooled, then fresh duplicate-filtered splits; not comparable to original SANAD benchmark','fields':{'text':'Body only; Title excluded from all classifier, embedding and retrieval input','label':'category directory','reference':'Title retained for headline-overlap proxy ROUGE, not gold multi-sentence summary'},'semantic_deduplication_limit':'No exact normalized duplicate or Jaccard>=0.85 word-trigram duplicate remains among selected records. Semantic paraphrases/shared events may remain.'}
 json_write(results/'dataset_audit.json',audit);json_write(results/'split_manifest.json',splits)
 check={}
 for a,b in [('train','validation'),('train','test'),('validation','test')]:
  ra=[sampled[int(i)] for i in indices[a]];rb=[sampled[int(i)] for i in indices[b]]
  check[a+'_'+b]={'overlapping_ids':len({r['id'] for r in ra}&{r['id'] for r in rb}),'overlapping_normalized_bodies':len({r['canonical_hash'] for r in ra}&{r['canonical_hash'] for r in rb}),'overlapping_clusters':len({r['cluster'] for r in ra}&{r['cluster'] for r in rb})}
 # Independently repeat the near-duplicate test on the final sample, including cross-partition pairs.
 checked,second=deduplicate(sampled)
 assert len(checked)==len(sampled), 'Duplicate survived into the final sample'
 assert all(all(v==0 for v in x.values()) for x in check.values())
 json_write(results/'leakage_audit.json',{'pairs':check,'final_sample_near_duplicate_excess':len(sampled)-len(checked),'final_sample_jaccard_threshold':.85,'final_sample_candidates_checked':second['near_candidates_checked'],'publisher_count':len({r['publisher'] for r in sampled}),'train_only_feature_fitting':'enforced by experiment.fit_model(train)','title_exclusion':'text contains parsed Body; title only used as held-out reference'})
 print(json.dumps({k:v for k,v in audit.items() if k!='discarded'},ensure_ascii=True,indent=2),flush=True)
 return audit
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parents[2]));a=p.parse_args();prepare_real(a.root)
