"""Manual similarity, ranking, summary scoring, ROUGE and retrieval metrics."""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy import sparse
from preprocessing import tokenize, split_sentences, PreprocessConfig

def cosine_scores(query, documents):
    """Manual cosine; handles sparse and dense arrays, including zero vectors."""
    if sparse.issparse(documents):
        q = sparse.csr_matrix(query)
        if q.shape[0] != 1: raise ValueError('Expected one query')
        numerator = (documents @ q.T).toarray().ravel()
        norms = np.sqrt(np.asarray(documents.multiply(documents).sum(axis=1)).ravel())
        qnorm = float(np.sqrt(q.multiply(q).sum()))
    else:
        docs = np.asarray(documents, dtype=float)
        q = np.asarray(query, dtype=float).reshape(-1)
        numerator = docs @ q
        norms = np.sqrt((docs*docs).sum(axis=1)); qnorm = np.sqrt((q*q).sum())
    denominator = norms*qnorm
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator>0)

def top_k(scores, k=5, exclude=None):
    if k <= 0: return np.array([], dtype=int)
    s=np.asarray(scores, dtype=float).copy()
    if exclude is not None: s[np.asarray(exclude,dtype=int)] = -np.inf
    # Stable ties make repeated runs deterministic; never pad with duplicate IDs.
    order=np.argsort(-s,kind='stable')
    return order[np.isfinite(s[order])][:min(k,len(s))]

def summarize(text, vectorizer=None, config=PreprocessConfig(), sentences=3, method='tfidf', redundancy=0.25):
    sents=split_sentences(text)
    if sentences<1: raise ValueError('sentences must be positive')
    if method=='lead': return {'summary':' '.join(sents[:sentences]),'indices':list(range(min(sentences,len(sents)))),'scores':[]}
    if method!='tfidf': raise ValueError('Unknown summarization method')
    if vectorizer is None: raise ValueError('A training-fitted vectorizer is required')
    if not sents: return {'summary':'','indices':[],'scores':[]}
    features=vectorizer.transform([' '.join(tokenize(s,config)) for s in sents])
    # Mean TF-IDF weight in each sentence, with mild lead prior, then redundancy penalty.
    counts=np.maximum(np.diff(features.indptr),1)
    salience=np.asarray(features.sum(axis=1)).ravel()/np.sqrt(counts)
    if salience.max()>0: salience=salience/salience.max()
    salience=0.9*salience+0.1/(1+np.arange(len(sents)))
    chosen=[]
    for _ in range(min(sentences,len(sents))):
        scores=salience.copy()
        if chosen:
            max_similarity=np.max(np.stack([cosine_scores(features[i],features) for i in chosen]),axis=0)
            scores-=redundancy*max_similarity
        scores[chosen]=-np.inf
        chosen.append(int(np.argmax(scores)))
    chosen.sort()
    return {'summary':' '.join(sents[i] for i in chosen),'indices':chosen,'scores':salience.tolist()}

def rouge(reference, candidate):
    """Macro aggregation is done by caller. Arabic normalized tokens, no stemming."""
    cfg=PreprocessConfig(normalize=True,stopwords=False,stem=False)
    a,b=tokenize(reference,cfg),tokenize(candidate,cfg)
    if not a or not b: return {name:0.0 for name in ('rouge1_f','rouge2_f','rougeL_f')}
    def fscore(overlap,na,nb):
        return 2*overlap/(na+nb) if na+nb else 0.0
    result={}
    for n in (1,2):
        ca=Counter(tuple(a[i:i+n]) for i in range(len(a)-n+1)); cb=Counter(tuple(b[i:i+n]) for i in range(len(b)-n+1))
        result[f'rouge{n}_f']=fscore(sum((ca&cb).values()),sum(ca.values()),sum(cb.values()))
    # LCS in O(len(a)*len(b)) time, O(len(b)) memory.
    previous=[0]*(len(b)+1)
    for x in a:
        current=[0]
        for j,y in enumerate(b,1): current.append(previous[j-1]+1 if x==y else max(previous[j],current[-1]))
        previous=current
    result['rougeL_f']=fscore(previous[-1],len(a),len(b))
    return result

def retrieval_metrics(ranked_labels, query_label, relevant_total, k=5):
    hits=np.array([x==query_label for x in ranked_labels],dtype=bool)
    first=np.flatnonzero(hits)
    return {'precision_at_5':float(hits[:k].sum()/min(k,len(hits))) if len(hits) else 0.0,
            'recall_at_5':float(hits[:k].sum()/relevant_total) if relevant_total else 0.0,
            'hit_at_5':float(hits[:k].any()),'mrr':float(1/(first[0]+1)) if len(first) else 0.0}
