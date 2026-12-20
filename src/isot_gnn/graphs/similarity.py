import numpy as np
from isot_gnn.export import ExportGraph,write_csv
from scipy.sparse import csr_matrix,save_npz,diags

def knn_edges(X,k,threshold,batch):
    """Exact sparse cosine dot product; X is L2 normalized. Batch rows, deterministic ties."""
    chosen={}
    n=X.shape[0]
    for start in range(0,n,batch):
        product=(X[start:start+batch]@X.T).tocsr()
        for offset in range(product.shape[0]):
            i=start+offset
            s,e=product.indptr[offset:offset+2]
            pairs=[(int(j),float(v)) for j,v in zip(product.indices[s:e],product.data[s:e]) if j!=i and v>=threshold and v>0]
            pairs.sort(key=lambda pair:(-pair[1],pair[0]))
            for j,v in pairs[:k]:
                key=tuple(sorted((i,j)));chosen[key]=max(chosen.get(key,0.),v)
    return chosen

def build(path,articles,X,cfg):
    with ExportGraph(path,False) as g:
        for a in articles:g.node(a.id,"article",a.label,a.id,a.id)
        edges=knn_edges(X,cfg["knn_k"],cfg["cosine_threshold"],cfg["knn_batch"])
        for (i,j),w in sorted(edges.items()):g.edge(articles[i].id,articles[j].id,"cosine_knn",w)
    n=len(articles);r=[];c=[]
    for i,j in edges:r.extend((i,j));c.extend((j,i))
    A=csr_matrix((np.ones(len(r)),(r,c)),shape=(n,n))
    save_npz(path/"adjacency_binary.npz",A)
    A=A+diags(np.ones(n));deg=np.asarray(A.sum(axis=1)).ravel();D=diags(deg**(-.5))
    norm=(D@A@D).tocsr();save_npz(path/"gcn_normalized.npz",norm)
    if cfg["profile"]=="jerusalem":
        write_csv(path/"gcn_D1_weights.csv",["target","source","normalized_weight"],[(articles[0].id,articles[j].id,float(norm[0,j])) for j in norm[0].indices])
