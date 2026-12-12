"""Small, deterministic Word2Vec skip-gram with negative sampling, written manually.
No attention, transformers, pretrained language model or external inference service.
"""
from __future__ import annotations
from collections import Counter
import numpy as np

class Word2VecSGNS:
    def __init__(self, dimensions=100, window=3, min_count=3, epochs=5, negative=5,
                 seed=13, max_vocab=20000, max_tokens_per_document=400, batch_size=256, learning_rate=0.025):
        self.dimensions=dimensions; self.window=window; self.min_count=min_count; self.epochs=epochs
        self.negative=negative; self.seed=seed; self.max_vocab=max_vocab
        self.max_tokens_per_document=max_tokens_per_document; self.batch_size=batch_size
        self.learning_rate=learning_rate
    def fit(self, documents):
        rng=np.random.default_rng(self.seed)
        docs=[list(doc[:self.max_tokens_per_document]) for doc in documents]
        counts=Counter(w for doc in docs for w in doc)
        vocab=sorted((w for w,n in counts.items() if n>=self.min_count),key=lambda w:(-counts[w],w))[:self.max_vocab]
        if len(vocab)<2: raise ValueError('Word2Vec requires at least two sufficiently frequent tokens')
        self.words_=vocab; self.key_to_index_={w:i for i,w in enumerate(vocab)}
        frequencies=np.array([counts[w] for w in vocab],dtype=float)
        p_negative=frequencies**0.75; p_negative/=p_negative.sum()
        frequency=frequencies/frequencies.sum()
        # Standard frequent-word subsampling; protects function words from dominating.
        keep=np.minimum(1,(np.sqrt(frequency/0.001)+1)*0.001/frequency)
        encoded=[np.array([self.key_to_index_[w] for w in doc if w in self.key_to_index_],dtype=np.int32) for doc in docs]
        self.vectors_=rng.uniform(-0.5/self.dimensions,0.5/self.dimensions,(len(vocab),self.dimensions)).astype(np.float32)
        output=np.zeros_like(self.vectors_)
        self.loss_history_=[]; self.pairs_seen_=0
        for epoch in range(self.epochs):
            centers=[];contexts=[]; loss_sum=0.; batches=0
            rate=self.learning_rate*(1-0.9*epoch/max(1,self.epochs-1))
            def train_batch(c,o):
                nonlocal loss_sum,batches
                c=np.asarray(c,dtype=np.int32); o=np.asarray(o,dtype=np.int32)
                negatives=rng.choice(len(vocab),(len(c),self.negative),p=p_negative)
                targets=np.column_stack((o,negatives))
                u=self.vectors_[c].copy(); v=output[targets].copy()
                logits=np.einsum('bd,bkd->bk',u,v)
                sigmoid=1/(1+np.exp(-np.clip(logits,-15,15)))
                labels=np.zeros_like(sigmoid); labels[:,0]=1
                error=(labels-sigmoid)
                # Ignore accidental positive-context draws in the negative slots.
                error[:,1:]*=(negatives!=o[:,None])
                du=np.einsum('bk,bkd->bd',error,v)
                dv=error[:,:,None]*u[:,None,:]
                np.add.at(self.vectors_,c,rate*du)
                np.add.at(output,targets.ravel(),rate*dv.reshape(-1,self.dimensions))
                loss=np.logaddexp(0,logits)-labels*logits
                loss[:,1:]*=(negatives!=o[:,None])
                loss_sum+=float(loss.mean());batches+=1;self.pairs_seen_+=len(c)
            for index in rng.permutation(len(encoded)):
                doc=encoded[index]; doc=doc[rng.random(len(doc))<keep[doc]]
                for i,center in enumerate(doc):
                    radius=int(rng.integers(1,self.window+1))
                    for j in range(max(0,i-radius),min(len(doc),i+radius+1)):
                        if i==j:continue
                        centers.append(center);contexts.append(doc[j])
                        if len(centers)>=self.batch_size:
                            train_batch(centers,contexts);centers=[];contexts=[]
            if centers:train_batch(centers,contexts)
            self.loss_history_.append(loss_sum/max(1,batches))
        if self.pairs_seen_==0: raise ValueError('No Word2Vec context pairs survived preprocessing')
        self.counts_=dict(counts)
        return self
    def transform(self,documents):
        result=[]
        for doc in documents:
            indices=[self.key_to_index_[w] for w in doc if w in self.key_to_index_]
            result.append(self.vectors_[indices].mean(axis=0) if indices else np.zeros(self.dimensions,dtype=np.float32))
        return np.asarray(result,dtype=np.float32)
    def neighbours(self,word,k=8):
        from algorithms import cosine_scores,top_k
        if word not in self.key_to_index_:return []
        i=self.key_to_index_[word];scores=cosine_scores(self.vectors_[i],self.vectors_)
        return [(self.words_[j],float(scores[j])) for j in top_k(scores,k,exclude=[i])]
