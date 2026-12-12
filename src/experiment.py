"""Fixed-split train/validation studies and explicitly separate final evaluation."""
from __future__ import annotations
import argparse,csv,json,time,platform,os
from pathlib import Path
import joblib,numpy as np
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score,accuracy_score,classification_report,confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from data import load_splits,json_write,read_jsonl,write_jsonl,sha256
from preprocessing import preprocess,tokenize,PreprocessConfig
from embeddings import Word2VecSGNS
from algorithms import cosine_scores,top_k,summarize,retrieval_metrics,rouge

SEEDS=[13,37,73]

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def specs():
    full={'normalize':True,'stopwords':True,'stem':True}
    return [
      {'name':'majority','representation':'majority','classifier':'majority','preprocessing':full},
      {'name':'bow_nb','representation':'bow','classifier':'nb','alpha':1.0,'ngrams':1,'features':20000,'preprocessing':full},
      {'name':'tfidf_nb','representation':'tfidf','classifier':'nb','alpha':1.0,'ngrams':1,'features':20000,'preprocessing':full},
      {'name':'tfidf_nb_a01','representation':'tfidf','classifier':'nb','alpha':0.1,'ngrams':1,'features':20000,'preprocessing':full},
      {'name':'tfidf_svm_c05','representation':'tfidf','classifier':'svm','C':0.5,'ngrams':1,'features':20000,'preprocessing':full},
      {'name':'tfidf_svm_full','representation':'tfidf','classifier':'svm','C':1.0,'ngrams':1,'features':20000,'preprocessing':full},
      {'name':'tfidf_svm_c2','representation':'tfidf','classifier':'svm','C':2.0,'ngrams':1,'features':20000,'preprocessing':full},
      {'name':'tfidf_svm_bigram','representation':'tfidf','classifier':'svm','C':1.0,'ngrams':2,'features':40000,'preprocessing':full},
      {'name':'tfidf_svm_no_stem','representation':'tfidf','classifier':'svm','C':1.0,'ngrams':1,'features':20000,'preprocessing':{**full,'stem':False}},
      {'name':'tfidf_svm_no_norm_stem','representation':'tfidf','classifier':'svm','C':1.0,'ngrams':1,'features':20000,'preprocessing':{**full,'stem':False,'normalize':False}},
      {'name':'tfidf_svm_keep_stops','representation':'tfidf','classifier':'svm','C':1.0,'ngrams':1,'features':20000,'preprocessing':{**full,'stopwords':False}},
      {'name':'w2v50_svm','representation':'word2vec','classifier':'svm','C':1.0,'dimensions':50,'window':3,'epochs':3,'max_tokens_per_document':200,'preprocessing':full},
      {'name':'w2v100_svm','representation':'word2vec','classifier':'svm','C':1.0,'dimensions':100,'window':3,'epochs':3,'max_tokens_per_document':200,'preprocessing':full},
    ]

def fit_model(spec,train,seed):
    cfg=PreprocessConfig(**spec['preprocessing']);texts=[preprocess(r['text'],cfg) for r in train];y=[r['label'] for r in train]
    bundle={'spec':spec,'seed':seed,'config':cfg,'classes':sorted(set(y))}
    if spec['representation']=='majority':
        counts={label:y.count(label) for label in sorted(set(y))};bundle['majority']=max(counts,key=counts.get);return bundle
    if spec['representation']=='word2vec':
        embedding=Word2VecSGNS(dimensions=spec['dimensions'],window=spec['window'],epochs=spec['epochs'],max_tokens_per_document=spec.get('max_tokens_per_document',400),seed=seed).fit([x.split() for x in texts])
        X=embedding.transform([x.split() for x in texts]);bundle['embedding']=embedding
        model=make_pipeline(StandardScaler(),LinearSVC(C=spec['C'],dual=False,random_state=seed,max_iter=10000))
    else:
        cls=TfidfVectorizer if spec['representation']=='tfidf' else CountVectorizer
        kwargs={'tokenizer':str.split,'preprocessor':None,'token_pattern':None,'lowercase':False,'min_df':2,'max_features':spec['features'],'ngram_range':(1,spec['ngrams'])}
        if cls is TfidfVectorizer:kwargs['sublinear_tf']=True
        vectorizer=cls(**kwargs);X=vectorizer.fit_transform(texts);bundle['vectorizer']=vectorizer
        model=MultinomialNB(alpha=spec['alpha']) if spec['classifier']=='nb' else LinearSVC(C=spec['C'],dual=False,random_state=seed,max_iter=10000)
    model.fit(X,y);bundle['classifier']=model;return bundle

def transform(bundle,texts):
    processed=[preprocess(t,bundle['config']) for t in texts]
    if 'embedding' in bundle:return bundle['embedding'].transform([t.split() for t in processed])
    return bundle['vectorizer'].transform(processed)

def predict(bundle,texts):
    if 'majority' in bundle:return np.array([bundle['majority']]*len(texts))
    return bundle['classifier'].predict(transform(bundle,texts))

def aggregate(rows,group='method'):
    output=[]
    metrics=[k for k in rows[0] if k not in [group,'seed','split','seconds'] and isinstance(rows[0][k],(int,float))] if rows else []
    for name in sorted({r[group] for r in rows}):
        subset=[r for r in rows if r[group]==name];item={group:name,'runs':len(subset)}
        for metric in metrics:
            values=[r[metric] for r in subset]
            item[metric+'_mean']=float(np.mean(values));item[metric+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else 0.
        output.append(item)
    return output

def validate(external_dir,models_dir,results_dir):
    data=load_splits(external_dir);train,val=data['train'],data['validation']
    models=Path(models_dir);results=Path(results_dir);models.mkdir(parents=True,exist_ok=True);results.mkdir(parents=True,exist_ok=True)
    if (results/'test_results.csv').exists():raise RuntimeError('Final test already evaluated. Use a fresh study directory; do not retune on the test set.')
    if (results/'selection.json').exists():raise RuntimeError('Validation selection already frozen; use a new study directory to repeat.')
    rows=[];study=specs();json_write(results/'hyperparameters.json',study)
    with threadpool_limits(limits=min(4,os.cpu_count() or 1)):
        for spec in study:
            for seed in SEEDS:
                start=time.perf_counter();bundle=fit_model(spec,train,seed);prediction=predict(bundle,[r['text'] for r in val]);truth=[r['label'] for r in val]
                row={'method':spec['name'],'seed':seed,'split':'validation','macro_f1':float(f1_score(truth,prediction,average='macro',zero_division=0)),'accuracy':float(accuracy_score(truth,prediction)),'seconds':round(time.perf_counter()-start,3)}
                rows.append(row);write_csv(results/'validation_runs.csv',rows)
                joblib.dump(bundle,models/f"{spec['name']}_{seed}.joblib",compress=3)
                print(json.dumps(row),flush=True)
    means=aggregate(rows);write_csv(results/'validation_summary.csv',means)
    score={r['method']:r['macro_f1_mean'] for r in means}
    family=lambda s:(s['representation'],s['classifier'])
    selected=[]
    for fam in sorted({family(s) for s in study}):
        candidates=[s for s in study if family(s)==fam]
        selected.append(max(candidates,key=lambda s:(score[s['name']],s['name']))['name'])
    best=max((s for s in study if s['representation']!='majority'),key=lambda s:(score[s['name']],s['name']))['name']
    best_sparse=max((s for s in study if s['representation']=='tfidf'),key=lambda s:(score[s['name']],s['name']))['name']
    best_dense=max((s for s in study if s['representation']=='word2vec'),key=lambda s:score[s['name']])['name']
    selection={'best_classifier':best,'best_sparse':best_sparse,'best_dense':best_dense,'selected_families':selected,'seeds':SEEDS,'selection_metric':'validation macro-F1 mean; deterministic lexical tie break','training_policy':'train only; no train+validation refit; seed 13 used for demo, never selected by test score','split_sha256':sha256(Path(external_dir)/'splits.json'),'sample_sha256':sha256(Path(external_dir)/'sample.jsonl')}
    json_write(results/'selection.json',selection)
    ablations=[]
    for name in ['tfidf_svm_no_stem','tfidf_svm_no_norm_stem','tfidf_svm_keep_stops','tfidf_svm_bigram']:
        ablations.append({'method':name,'validation_macro_f1':score[name],'full_macro_f1':score['tfidf_svm_full'],'delta':score[name]-score['tfidf_svm_full']})
    write_csv(results/'ablation.csv',ablations)
    json_write(results/'hypotheses.json',{'H1':{'supported_on_validation':max(score[s['name']] for s in study if s['representation']=='tfidf' and s['classifier']=='svm')>score[best_dense],'sparse':'validation-selected TF-IDF SVM','dense':best_dense,'difference':max(score[s['name']] for s in study if s['representation']=='tfidf' and s['classifier']=='svm')-score[best_dense]},'H2':{'supported_on_validation':score['tfidf_svm_full']>score['tfidf_svm_no_norm_stem'],'difference':score['tfidf_svm_full']-score['tfidf_svm_no_norm_stem']},'H3':{'status':'requires independent reference summaries'}})
    return selection

def evaluate(external_dir,models_dir,results_dir):
    results=Path(results_dir);models=Path(models_dir)
    if (results/'test_results.csv').exists() or (results/'test_evaluation_started.json').exists():raise RuntimeError('Final test evaluation is locked. Inspect previous output before any deliberate recovery.')
    selection=json.loads((results/'selection.json').read_text())
    if sha256(Path(external_dir)/'splits.json')!=selection['split_sha256'] or sha256(Path(external_dir)/'sample.jsonl')!=selection['sample_sha256']:raise ValueError('Frozen study data was modified')
    data=load_splits(external_dir);test,train=data['test'],data['train'];truth=[r['label'] for r in test];classes=sorted(set(truth));texts=[r['text'] for r in test]
    json_write(results/'test_evaluation_started.json',{'selection_sha256':sha256(results/'selection.json'),'time':time.strftime('%Y-%m-%dT%H:%M:%S')})
    rows=[];predictions=[]
    for method in selection['selected_families']:
        for seed in SEEDS:
            bundle=joblib.load(models/f'{method}_{seed}.joblib');pred=predict(bundle,texts)
            rows.append({'method':method,'seed':seed,'split':'test','macro_f1':float(f1_score(truth,pred,average='macro',zero_division=0)),'accuracy':float(accuracy_score(truth,pred))})
            for row,p in zip(test,pred):predictions.append({'id':row['id'],'method':method,'seed':seed,'true_label':row['label'],'predicted_label':p})
            report=classification_report(truth,pred,labels=classes,output_dict=True,zero_division=0)
            json_write(results/f'per_class_{method}_{seed}.json',report)
            matrix=confusion_matrix(truth,pred,labels=classes)
            write_csv(results/f'confusion_{method}_{seed}.csv',[{'true_label':label,**dict(zip(classes,map(int,matrix[i])))} for i,label in enumerate(classes)])
    write_csv(results/'test_results.csv',rows);write_csv(results/'test_summary.csv',aggregate(rows));write_csv(results/'test_predictions.csv',predictions)
    best=joblib.load(models/f"{selection['best_classifier']}_13.joblib")
    pred=predict(best,texts);failures=[]
    for record,p in zip(test,pred):
        if p==record['label']:continue
        words=tokenize(record['text'],best['config'])
        category='short_text' if len(words)<50 else 'cross_topic_or_ambiguous_label'
        if 'vectorizer' in best:
            coverage=sum(w in best['vectorizer'].vocabulary_ for w in words)/max(1,len(words))
            if coverage<0.4:category='low_vocabulary_coverage'
        else:coverage=sum(w in best['embedding'].key_to_index_ for w in words)/max(1,len(words))
        failures.append({'id':record['id'],'true_label':record['label'],'predicted_label':str(p),'error_category':category,'category_status':'automatic triage; requires human confirmation','coverage':coverage,'excerpt':record['text'][:900],'likely_cause':'Inspect topic overlap, labels and top features; causal claim is not established.'})
    write_csv(results/'classification_failures.csv',failures)
    json_write(results/'error_analysis_status.json',{'actual_failures':len(failures),'minimum_ten_met':len(failures)>=10,'human_review':'pending','note':'All failures retained. Never fabricate cases if fewer than ten exist.'})
    # Related articles are always retrieved from training documents; queries are held out.
    retrieval=[];neighbours=[]
    for seed in SEEDS:
        for kind,method in [('tfidf',selection['best_sparse']),('word2vec',selection['best_dense'])]:
            bundle=joblib.load(models/f'{method}_{seed}.joblib');docs=transform(bundle,[r['text'] for r in train]);query=transform(bundle,texts)
            all_metrics=[]
            for i,record in enumerate(test):
                scores=cosine_scores(query[i],docs);order=top_k(scores,len(train));labels=[train[j]['label'] for j in order]
                all_metrics.append(retrieval_metrics(labels,record['label'],sum(r['label']==record['label'] for r in train)))
            retrieval.append({'method':kind,'seed':seed,**{k:float(np.mean([r[k] for r in all_metrics])) for k in all_metrics[0]}})
            if kind=='word2vec':
                e=bundle['embedding']
                queries=[w for w in ['رياضه','اقتصاد','سياسه','تكنولوجيا','طب','تعليم','فريق','حكومه'] if w in e.key_to_index_]
                queries=(queries+e.words_[:8])[:8]
                for w in queries:neighbours.append({'seed':seed,'word':w,'neighbours':e.neighbours(w),'interpretation':'inspect semantic relatedness; similarity is learned distributional association'})
        rng=np.random.default_rng(seed);values=[]
        for record in test:
            order=rng.permutation(len(train));values.append(retrieval_metrics([train[j]['label'] for j in order],record['label'],sum(r['label']==record['label'] for r in train)))
        retrieval.append({'method':'random','seed':seed,**{k:float(np.mean([r[k] for r in values])) for k in values[0]}})
    write_csv(results/'retrieval_runs.csv',retrieval);write_csv(results/'retrieval_summary.csv',aggregate(retrieval));json_write(results/'nearest_neighbours.json',neighbours)
    sparse_bundle=joblib.load(models/f"{selection['best_sparse']}_13.joblib")
    dense_bundle=joblib.load(models/f"{selection['best_dense']}_13.joblib")
    # A fixed seeded sample of 30 held-out articles for independent human summaries/ratings.
    indices=np.random.default_rng(2026).choice(len(test),min(30,len(test)),replace=False)
    evaluation=[]
    for i in indices:
        r=test[int(i)];lead=summarize(r['text'],method='lead');scored=summarize(r['text'],sparse_bundle['vectorizer'],sparse_bundle['config'])
        evaluation.append({'id':r['id'],'article':r['text'],'lead_summary':lead['summary'],'tfidf_summary':scored['summary'],'reference_summary':'','reference_author':'','reviewer':'','lead_relevance_1_5':'','tfidf_relevance_1_5':'','lead_coherence_1_5':'','tfidf_coherence_1_5':'','notes':''})
    write_csv(results/'human_summary_review.csv',evaluation)
    # Model and training-index files stay outside the submission ZIP.
    joblib.dump({'classifier':best,'sparse':sparse_bundle,'dense':dense_bundle,'train_records':train,'retrieval_features':transform(sparse_bundle,[r['text'] for r in train]),'selection':selection},models/'demo_bundle.joblib',compress=3)
    make_figures(results,truth,pred,classes)
    json_write(results/'final_evaluation_complete.json',{'status':'classification and retrieval evaluated','summarization':'awaiting independent references and human ratings','test_size':len(test)})
    return rows

def evaluate_summaries(review_path,results_dir):
    with Path(review_path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)<30:raise ValueError('The university asks for human review of 30 summaries')
    metrics=[]
    for row in rows:
        if not row['reference_summary'].strip() or not row['reference_author'].strip() or not row['reviewer'].strip():raise ValueError('Every row needs an independent reference, author and human reviewer')
        if row['reference_summary'].strip() in (row['lead_summary'].strip(),row['tfidf_summary'].strip()):raise ValueError('Reference identical to a system output; audit independence before evaluation')
        for method,key in [('lead','lead_summary'),('tfidf','tfidf_summary')]:
            ratings={name:float(row[f'{method}_{name}_1_5']) for name in ['relevance','coherence']}
            if not all(1<=x<=5 for x in ratings.values()):raise ValueError('Ratings must be between 1 and 5')
            metrics.append({'id':row['id'],'method':method,**rouge(row['reference_summary'],row[key]),**ratings})
    write_csv(Path(results_dir)/'summary_per_article.csv',metrics)
    # Here SD is across articles, explicitly not across model seeds (summaries deterministic).
    write_csv(Path(results_dir)/'summary_aggregate.csv',aggregate(metrics))
    json_write(Path(results_dir)/'summary_protocol.json',{'n_articles':len(rows),'sd_unit':'articles','reference_policy':'independently authored human reference, no self-reference','tokenization':'Arabic normalization, no stopword removal or stemming','input_sha256':sha256(review_path)})

def make_figures(results,truth,pred,classes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (results/'test_summary.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(9,4));ax.barh([r['method'] for r in rows],[float(r['macro_f1_mean']) for r in rows],xerr=[float(r['macro_f1_sd']) for r in rows],color='#168b87');ax.set_xlim(0,1);ax.set_xlabel('Test macro-F1 (mean ± sample SD, 3 model seeds)');fig.tight_layout();fig.savefig(results/'model_comparison.png',dpi=180);plt.close(fig)
    matrix=confusion_matrix(truth,pred,labels=classes);fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(matrix,cmap='Blues');ax.set_xticks(range(len(classes)),classes,rotation=45,ha='right');ax.set_yticks(range(len(classes)),classes);ax.set_xlabel('Predicted');ax.set_ylabel('True');fig.colorbar(im,ax=ax)
    for i in range(len(classes)):
        for j in range(len(classes)):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    fig.tight_layout();fig.savefig(results/'confusion_matrix.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['validate','evaluate','summaries']);p.add_argument('--data',default='../data_external');p.add_argument('--models',default='../models_external');p.add_argument('--results',default='results');p.add_argument('--reviews');a=p.parse_args()
    if a.stage=='validate':validate(a.data,a.models,a.results)
    elif a.stage=='evaluate':evaluate(a.data,a.models,a.results)
    else:evaluate_summaries(a.reviews,a.results)
