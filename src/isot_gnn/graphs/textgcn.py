import numpy as np
from scipy.sparse import csr_matrix,triu
from isot_gnn.export import ExportGraph,save_json

def pmi_counts(articles,index,window,stride,batch=10000):
    """Sparse window incidence accumulation; each token counted at most once per window."""
    n=len(index);total=0;counts=csr_matrix((n,n),dtype=np.int64)
    ptr=[0];cols=[]
    def accumulate(counts,cols,ptr):
        if len(ptr)==1:return counts
        M=csr_matrix((np.ones(len(cols),dtype=np.int64),np.array(cols,dtype=np.int32),np.array(ptr)),shape=(len(ptr)-1,n))
        return counts+M.T@M
    for a in articles:
        for start in range(0,max(1,len(a.tokens)-window+1),stride):
            ids=sorted({index[w] for w in a.tokens[start:start+window] if w in index})
            cols.extend(ids);ptr.append(len(cols));total+=1
            if len(ptr)>batch:counts=accumulate(counts,cols,ptr);cols=[];ptr=[0]
    counts=accumulate(counts,cols,ptr)
    return total,counts

def build(path,articles,vocab,index,raw,cfg):
    with ExportGraph(path,False) as g:
        total,counts=pmi_counts(articles,index,cfg["pmi_window"],cfg["pmi_stride"])
        marginal=counts.diagonal()
        for a in articles:g.node(a.id,"article",a.label,a.id,a.id)
        for w in vocab:g.node("W:"+w,"word",display=w)
        for i,a in enumerate(articles):
            s,e=raw.indptr[i:i+2]
            for j,v in zip(raw.indices[s:e],raw.data[s:e]):
                if v>0:g.edge(a.id,"W:"+vocab[j],"tfidf",float(v))
        upper=triu(counts,k=1).tocoo()
        for i,j,c in zip(upper.row,upper.col,upper.data):
            if c<cfg["pmi_min_count"]:continue
            pmi=float(np.log(float(c)*total/(float(marginal[i])*float(marginal[j]))))
            if pmi>0:g.edge("W:"+vocab[i],"W:"+vocab[j],"ppmi",pmi,int(c))
        for a in articles:g.edge(a.id,a.id,"self_loop",1)
        for w in vocab:g.edge("W:"+w,"W:"+w,"self_loop",1)
    save_json(path/"pmi_stats.json",{"windows":total,"window":cfg["pmi_window"],"stride":cfg["pmi_stride"],"min_cooccurrences":cfg["pmi_min_count"],"vocab":len(vocab)})
