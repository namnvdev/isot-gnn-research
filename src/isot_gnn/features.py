"""Sparse raw term frequency and two explicitly distinct TF-IDF variants."""
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

def features(articles,cfg):
    df=Counter()
    for a in articles: df.update(set(a.tokens))
    candidates=sorted((w for w,n in df.items() if n>=cfg["min_df"]),key=lambda w:(-df[w],w))
    if cfg["max_vocab"] is not None: candidates=candidates[:cfg["max_vocab"]]
    vocab=sorted(candidates)
    if not vocab: raise ValueError("Empty vocabulary; reduce min_df")
    index={w:i for i,w in enumerate(vocab)}
    indices=[]; values=[]; ptr=[0]
    for a in articles:
        for w,n in sorted(Counter(a.tokens).items()):
            if w in index:indices.append(index[w]);values.append(n)
        ptr.append(len(indices))
    tf=csr_matrix((np.asarray(values,dtype=np.float64),np.asarray(indices,dtype=np.int32),np.asarray(ptr)),shape=(len(articles),len(vocab)))
    N=len(articles); dfs=np.array([df[w] for w in vocab],dtype=float)
    smooth=normalize(tf.multiply(1+np.log((N+1)/(dfs+1))).tocsr(),norm="l2")
    raw=tf.multiply(np.log(N/dfs)).tocsr();raw.eliminate_zeros()
    return vocab,index,tf,smooth,raw

def top_words(article,index,cap):
    counts=Counter(w for w in article.tokens if w in index)
    words=sorted(counts,key=lambda w:(-counts[w],w))
    return words if cap is None else words[:cap]
