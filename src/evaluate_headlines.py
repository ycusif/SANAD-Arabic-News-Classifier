"""Held-out headline-overlap evaluation. Titles are proxy references, not gold summaries."""
from pathlib import Path
import json,joblib,numpy as np
from data import load_splits,json_write
from experiment import write_csv
from algorithms import summarize,rouge
from preprocessing import tokenize,PreprocessConfig,split_sentences

def evaluate_headlines(data_dir,models_dir,results_dir):
 results=Path(results_dir);models=Path(models_dir)
 selection=json.loads((results/'selection.json').read_text())
 bundle=joblib.load(models/f"{selection['best_sparse']}_13.joblib")
 rows=load_splits(data_dir)['test'];metrics=[];outputs=[]
 for row in rows:
  if not row.get('title','').strip():continue
  for method in ['lead','tfidf']:
   output=summarize(row['text'],bundle['vectorizer'],bundle['config'],sentences=3,method=method)
   scores=rouge(row['title'],output['summary'])
   metrics.append({'id':row['id'],'method':method,**scores,'article_tokens':len(tokenize(row['text'],PreprocessConfig(stopwords=False,stem=False))),'summary_tokens':len(tokenize(output['summary'],PreprocessConfig(stopwords=False,stem=False))),'selected_sentences':len(output['indices'])})
   outputs.append({'id':row['id'],'label':row['label'],'reference_headline':row['title'],'method':method,'summary':output['summary'],'selected_indices':json.dumps(output['indices']),**scores})
 write_csv(results/'headline_rouge_per_article.csv',metrics)
 # Full summaries/reference headlines are news-derived; keep detailed texts external.
 write_csv(Path(data_dir)/'headline_summary_outputs.csv',outputs)
 agg=[]
 for method in ['lead','tfidf']:
  sub=[r for r in metrics if r['method']==method]
  agg.append({'method':method,'n_articles':len(sub),**{k+'_mean':float(np.mean([r[k] for r in sub])) for k in ['rouge1_f','rouge2_f','rougeL_f','summary_tokens']},**{k+'_sd_articles':float(np.std([r[k] for r in sub],ddof=1)) for k in ['rouge1_f','rouge2_f','rougeL_f']}})
 write_csv(results/'headline_rouge_summary.csv',agg)
 lead=np.array([r['rougeL_f'] for r in metrics if r['method']=='lead']);scored=np.array([r['rougeL_f'] for r in metrics if r['method']=='tfidf'])
 rng=np.random.default_rng(2026);delta=scored-lead
 boot=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(2000)])
 protocol={'reference_type':'Publisher Title field; headline-overlap proxy, NOT gold summary','model_inputs':'Body only; no title concatenation','n_articles':len(lead),'deterministic_summaries':True,'sd_unit':'articles, not model seeds','rougeL_difference_tfidf_minus_lead':float(delta.mean()),'paired_bootstrap_95_ci':[float(x) for x in np.quantile(boot,[.025,.975])],'bootstrap_seed':2026,'bootstrap_replicates':2000,'human_review':'Not performed; worksheet exported; no ratings fabricated','limitation':'Headlines are much shorter than three-sentence outputs; F1 penalizes verbosity and does not establish overall summary quality.'}
 json_write(results/'headline_summary_protocol.json',protocol)
 # Persist genuinely held-out data for human review outside the submission ZIP.
 review=results/'human_summary_review.csv'
 if review.exists():
  target=Path(data_dir)/'human_summary_review.csv'
  if not target.exists():target.write_bytes(review.read_bytes())
  review.unlink()
 json_write(results/'human_review_status.json',{'required_articles':30,'completed_human_reviews':0,'worksheet':str(Path(data_dir)/'human_summary_review.csv'),'note':'Human review cannot be invented. Automated headline ROUGE is reported separately.'})
 print(json.dumps(agg,indent=2));return agg
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--data',default='../data_external');p.add_argument('--models',default='../models_external');p.add_argument('--results',default='results');a=p.parse_args();evaluate_headlines(a.data,a.models,a.results)
