"""Audit naturally repeated headlines without changing any model or split."""
from pathlib import Path
import json,csv,numpy as np
from data import load_splits,json_write
from preprocessing import clean
from experiment import write_csv

def audit_headlines(data_dir,results_dir):
 results=Path(results_dir);test=load_splits(data_dir)['test']
 flags={r['id']:bool(clean(r['title']) and clean(r['title']) in clean(r['text'])) for r in test}
 with (results/'headline_rouge_per_article.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 summary=[]
 for subset,keep in [('all',lambda r:True),('headline_not_verbatim_in_body',lambda r:not flags[r['id']]),('headline_verbatim_in_body',lambda r:flags[r['id']])]:
  for method in ['lead','tfidf']:
   rr=[r for r in rows if r['method']==method and keep(r)]
   summary.append({'subset':subset,'method':method,'n_articles':len(rr),**{metric+'_mean':float(np.mean([float(r[metric]) for r in rr])) for metric in ['rouge1_f','rouge2_f','rougeL_f']}})
 write_csv(results/'headline_overlap_sensitivity.csv',summary)
 json_write(results/'headline_overlap_audit.json',{'test_articles':len(test),'headline_verbatim_in_body':sum(flags.values()),'headline_not_verbatim_in_body':sum(not x for x in flags.values()),'note':'Title field was never concatenated to Body. Some original bodies repeat the headline. All-article proxy ROUGE can be inflated by these copies. Report the separate non-verbatim subset; not a gold-summary evaluation. No model or split was changed.'})
 p=results/'headline_summary_protocol.json';protocol=json.loads(p.read_text());protocol['headline_copy_audit']='headline_overlap_audit.json';protocol['sensitivity_results']='headline_overlap_sensitivity.csv';json_write(p,protocol)
 print(json.dumps(summary,indent=2))
