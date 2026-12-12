"""SANAD live interface. Models and the retrieval corpus are kept outside the ZIP."""
from pathlib import Path
import html,json,os,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joblib,numpy as np,pandas as pd,streamlit as st
from preprocessing import tokenize,split_sentences
from algorithms import cosine_scores,top_k,summarize
from experiment import predict,transform

st.set_page_config(page_title='SANAD | Arabic News Studio',page_icon='📰',layout='wide')
st.markdown('''<style>
.stApp {background:linear-gradient(145deg,#f5f8fc,#eaf5f3);color:#12243b;}
.block-container{max-width:1250px;padding-top:2rem;}
h1,h2,h3 {letter-spacing:-.03em;color:#12243b;}
.news-card{background:#fff;border:1px solid #d9e7e8;border-radius:16px;padding:20px;margin:12px 0;box-shadow:0 5px 20px #142a3c08;}
.arabic{direction:rtl;text-align:right;font-size:1.15rem;line-height:2.05;white-space:pre-wrap;}
.badge{display:inline-block;background:#d8f0e9;color:#12604e;padding:5px 12px;border-radius:30px;font-size:.8rem;}
textarea{direction:rtl;text-align:right;}
</style>''',unsafe_allow_html=True)
st.markdown('<span class="badge">D01 NEW TEAM 1 · AI407</span>',unsafe_allow_html=True)
st.title('SANAD · Arabic News Studio')
st.caption('Classify an Arabic article, create an extractive digest, and explore related reporting.')
package=Path(__file__).resolve().parents[1]
default=package.parent/'models_external'/'demo_bundle.joblib'
model_path=Path(os.environ.get('SANAD_MODEL_PATH',str(default)))

@st.cache_resource
def load_bundle(path,mtime):return joblib.load(path)

with st.sidebar:
 st.header('Reading preferences')
 count=st.slider('Summary sentences',1,6,3)
 strategy=st.radio('Summary method',['TF-IDF sentence scoring','First sentences'])
 related_count=st.slider('Related articles',1,10,5)
 st.divider();st.caption('Classical NLP · trained Word2Vec · no external prediction services')
 st.caption('Related articles share vocabulary; similarity does not verify factual accuracy.')

if not model_path.exists():
 st.warning('The trained SANAD model is not available. Complete dataset preparation, validation experiments and final evaluation to enable analysis.')
 st.info('Place the locally trained demo_bundle.joblib at the configured model path, or reproduce the experiment using the notebooks.')
 with st.expander('Local setup'):
  st.code('python src/run_pipeline.py\nstreamlit run src/app.py',language='bash')
 st.stop()

bundle=load_bundle(str(model_path),model_path.stat().st_mtime_ns)
st.caption('Trained on 3,430 Akhbarona bodies from a 4,900-article SANAD sample. Evaluation uses 735 held-out articles; results do not describe the full collection.')
article_tab,results_tab,words_tab=st.tabs(['Analyze an article','Measured results','Word neighbours'])
with article_tab:
 with st.form('article_form'):
  text=st.text_area('Arabic article',height=245,placeholder='الصق نص الخبر العربي هنا...')
  run=st.form_submit_button('Analyze article',type='primary',use_container_width=True)
 if run:
  cfg=bundle['classifier']['config'];words=tokenize(text,cfg)
  if len(words)<5:st.error('Enter at least five usable Arabic words.');st.stop()
  if len(text)>100000:st.error('Please use an article below 100,000 characters.');st.stop()
  features=transform(bundle['classifier'],[text])
  known=features.nnz if hasattr(features,'nnz') else np.count_nonzero(features)
  if not known:st.error('No article terms are covered by the trained vocabulary.');st.stop()
  label=predict(bundle['classifier'],[text])[0]
  summary=summarize(text,bundle['sparse']['vectorizer'],bundle['sparse']['config'],count,'lead' if strategy=='First sentences' else 'tfidf')
  c1,c2,c3=st.columns(3);c1.metric('Predicted category',str(label));c2.metric('Usable tokens',len(words));c3.metric('Summary sentences',len(summary['indices']))
  st.subheader('Your digest')
  st.markdown('<div class="news-card arabic">'+html.escape(summary['summary'])+'</div>',unsafe_allow_html=True)
  st.download_button('Download summary',summary['summary'],'arabic_summary.txt','text/plain')
  st.subheader('Related articles')
  q=transform(bundle['sparse'],[text]);scores=cosine_scores(q,bundle['retrieval_features'])
  # Exclude exact normalized duplicates of pasted training articles from retrieval.
  from preprocessing import clean
  duplicate_ids=[i for i,r in enumerate(bundle['train_records']) if clean(r['text'])==clean(text)]
  for i in top_k(scores,related_count,duplicate_ids):
   row=bundle['train_records'][int(i)]
   with st.expander(f"{row['label']} · cosine {scores[i]:.3f} · {row['id'][:10]}"):
    st.markdown('<div class="arabic">'+html.escape(row['text'])+'</div>',unsafe_allow_html=True)
  with st.expander('How the result was produced'):
   st.write('Category model:',bundle['classifier']['spec']['name'])
   st.write('Summary preserves selected source sentences in their original order. Scores use training-set IDF with a small position preference and a repeated-content penalty.')
   st.caption('SVM decision margins and cosine scores are not probabilities. The model can be wrong on unfamiliar topics, dialects or mixed-topic stories.')
with results_tab:
 for file,label in [('test_summary.csv','Classification'),('retrieval_summary.csv','Related-article retrieval'),('headline_rouge_summary.csv','Headline-overlap ROUGE (proxy references)')]:
  path=Path(os.environ.get('SANAD_RESULTS_DIR',str(package/'results')))/file
  if path.exists():st.subheader(label);st.dataframe(pd.read_csv(path),hide_index=True,width='stretch')
  else:st.info(f'{label} results are unavailable.')
 st.caption('ROUGE uses held-out publisher headlines, not human reference summaries. Human summary ratings remain pending.')
 st.caption('Retrieval relevance uses shared category as a proxy, not a human judgement of whether two stories describe the same event.')
with words_tab:
 query=st.text_input('Arabic word')
 if query:
  tokens=tokenize(query,bundle['dense']['config'])
  neighbours=bundle['dense']['embedding'].neighbours(tokens[0]) if tokens else []
  if neighbours:st.dataframe(pd.DataFrame(neighbours,columns=['Word','Cosine similarity']),hide_index=True)
  else:st.info('This word is outside the training vocabulary.')
