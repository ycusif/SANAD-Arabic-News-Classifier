"""Software fixtures only: NOT SANAD, NOT report experiments."""
import json,sys,tempfile,unittest,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from preprocessing import clean,tokenize,light_stem,split_sentences,PreprocessConfig
from algorithms import cosine_scores,top_k,summarize,rouge,retrieval_metrics
from data import deduplicate,read_records
from embeddings import Word2VecSGNS
from experiment import specs,fit_model,predict

class AlgorithmsTest(unittest.TestCase):
 def test_arabic_clean(self):self.assertEqual(clean('إِلَى مَدْرَسَةٍ ـ 123 https://a.b'),'الي مدرسه')
 def test_html(self):self.assertEqual(clean('<p>أخبار &amp; رياضة</p>'),'اخبار رياضه')
 def test_negation_retained(self):self.assertIn('ليس',tokenize('ليس هذا صحيحا'))
 def test_no_stem_option(self):self.assertIn('اللاعبون',tokenize('اللاعبون',PreprocessConfig(stem=False)))
 def test_stem_minimum(self):self.assertEqual(light_stem('ال'),'ال')
 def test_sentence_boundaries(self):self.assertEqual(len(split_sentences('خبر أول. خبر ثان؟\nخبر ثالث')),3)
 def test_cosine_dense(self):
  rng=np.random.default_rng(42);docs=rng.normal(size=(30,7));docs[0]=0;q=rng.normal(size=(1,7))
  np.testing.assert_allclose(cosine_scores(q,docs),cosine_similarity(q,docs).ravel(),atol=1e-12)
 def test_cosine_sparse(self):
  docs=sparse.csr_matrix([[1.,0,2],[0,0,0],[2,1,0]]);q=docs[0]
  np.testing.assert_allclose(cosine_scores(q,docs),cosine_similarity(q,docs).ravel(),atol=1e-12)
 def test_zero_query(self):np.testing.assert_array_equal(cosine_scores([0,0],np.eye(2)),[0,0])
 def test_top_k(self):self.assertEqual(top_k([.5,.5,.2],8,exclude=[0]).tolist(),[1,2])
 def test_rouge_identity(self):self.assertEqual(rouge('فريق حقق فوز','فريق حقق فوز'),{'rouge1_f':1.,'rouge2_f':1.,'rougeL_f':1.})
 def test_rouge_lcs(self):
  r=rouge('فريق حقق فوز','فريق سجل فوز');self.assertAlmostEqual(r['rouge1_f'],2/3);self.assertAlmostEqual(r['rougeL_f'],2/3);self.assertEqual(r['rouge2_f'],0)
 def test_empty_rouge(self):self.assertEqual(rouge('','خبر')['rouge1_f'],0)
 def test_retrieval(self):
  m=retrieval_metrics(['B','A','B','A','A'],'A',10);self.assertEqual(m,{'precision_at_5':.6,'recall_at_5':.3,'hit_at_5':1.,'mrr':.5})
 def test_lead(self):self.assertEqual(summarize('أول. ثاني. ثالث.',sentences=2,method='lead')['summary'],'أول. ثاني.')
 def test_summary_extractive(self):
  cfg=PreprocessConfig();text='حقق الفريق فوزا في المباراة. ارتفعت الاسعار في السوق. سجل الفريق هدفا رائعا.'
  v=TfidfVectorizer().fit([' '.join(tokenize(text,cfg))]);r=summarize(text,v,cfg,sentences=2)
  self.assertEqual(r['indices'],sorted(r['indices']));self.assertEqual(len(r['indices']),2);self.assertEqual(r['summary'],' '.join(split_sentences(text)[i] for i in r['indices']))
 def test_duplicate_conflict(self):
  text=' '.join(['فريق','مباراه','نادي','لاعب','هدف']*5)
  rows=[{'id':str(i),'text':text,'label':label} for i,label in enumerate(['A','A','B'])]
  retained,audit=deduplicate(rows);self.assertEqual(retained,[]);self.assertEqual(audit['conflict_records_removed'],3)
 def test_near_duplicates(self):
  words=['خبر'+chr(0x0628+i%10)+chr(0x0628+i//10) for i in range(70)];a=' '.join(words);b=' '.join(words[:-1]+['تعديل'])
  retained,_=deduplicate([{'id':'1','text':a,'label':'A'},{'id':'2','text':b,'label':'A'}]);self.assertEqual(len(retained),1)
 def test_missing_data(self):
  with self.assertRaises(FileNotFoundError):read_records('missing_SANAD_input.zip')
 def test_word2vec_reproducible(self):
  docs=[['فريق','مباراه','هدف','نادي','لاعب']*20,['سوق','اسهم','مال','شركه','اقتصاد']*20]*8
  a=Word2VecSGNS(dimensions=8,epochs=2,min_count=1,seed=13).fit(docs);b=Word2VecSGNS(dimensions=8,epochs=2,min_count=1,seed=13).fit(docs)
  np.testing.assert_array_equal(a.vectors_,b.vectors_);self.assertTrue(np.isfinite(a.vectors_).all());self.assertGreater(a.pairs_seen_,0);self.assertEqual(a.transform([['مجهول']]).sum(),0);self.assertEqual(len(a.neighbours('فريق',3)),3)
 def test_models_and_train_only_vocabulary(self):
  train=[{'text':('فريق مباراه هدف نادي لاعب ' if i%2 else 'سوق مال اسهم شركه اقتصاد ')*6,'label':'Sports' if i%2 else 'Finance'} for i in range(20)]
  for spec in specs():
   if spec['representation']=='word2vec':spec={**spec,'epochs':1,'dimensions':8}
   b=fit_model(spec,train,13);self.assertEqual(len(predict(b,['تجربه مجهوله'])),1)
   if 'vectorizer' in b:self.assertNotIn('مجهوله',b['vectorizer'].vocabulary_)

if __name__=='__main__':unittest.main(verbosity=2)

