"""Build one sparse feature vector per document for each exported representation.

No labels are read by the five feature builders. G02 uses cosine before k-NN.
G05 is a fixed one-step propagation on PPMI, not a trained TextGCN.
"""
import csv
import gzip
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize

GRAPHS = ("G01", "G02", "G03", "G04", "G05")


def rows(path):
    """Read a compressed graph export."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _vectors(items, named=False):
    if not any(items):
        x = sp.csr_matrix((len(items), 0), dtype=float)
        return (x, []) if named else x
    dv = DictVectorizer()
    x = dv.fit_transform(items).tocsr()
    return (x, dv.get_feature_names_out().tolist()) if named else x


def g01(root, index, named=False):
    """Weighted unordered word pairs from each local article graph."""
    x = [{} for _ in index]
    for r in rows(root / "G01/edges.csv.gz"):
        d, u = r["source"].split("::", 1)
        e, v = r["target"].split("::", 1)
        if d != e:
            raise ValueError("G01 edge crosses article graphs")
        x[index[d]]["|".join(sorted((u, v)))] = float(r["weight"])
    return _vectors(x, named)


def g02(root, index, named=False):
    """Smoothed TF-IDF, original feature matrix before k-NN filtering."""
    with (root / "features/article_index.csv").open(encoding="utf-8", newline="") as f:
        mapping = list(csv.DictReader(f))
    row_map = {r["article_id"]: int(r["row"]) for r in mapping}
    if set(row_map) != set(index) or sorted(row_map.values()) != list(range(len(index))):
        raise ValueError("G02 feature row index does not match articles")
    x = sp.load_npz(root / "features/tfidf_smooth_l2.npz").tocsr()
    if x.shape[0] != len(index):
        raise ValueError("G02 feature matrix row count does not match articles")
    x = x[[row_map[d] for d in index]]
    if not named:
        return x
    with (root / "features/vocabulary.csv").open(encoding="utf-8", newline="") as f:
        vocab = sorted(csv.DictReader(f), key=lambda r: int(r["column"]))
    if [int(r["column"]) for r in vocab] != list(range(x.shape[1])):
        raise ValueError("Vocabulary columns do not match TF-IDF matrix")
    return x, [r["token"] for r in vocab]


def g03(root, index, named=False):
    """Binary entity and relationship evidence per source article."""
    x = [{} for _ in index]
    for r in rows(root / "G03/mentions.csv.gz"):
        x[index[r["article_id"]]]["entity:" + r["entity"]] = 1
    for r in rows(root / "G03/evidence.csv.gz"):
        key = r["relation"] + ":" + r["entity_a"] + "|" + r["entity_b"]
        x[index[r["article_id"]]][key] = 1
    return _vectors(x, named)


def g04(root, index, named=False):
    """Binary article -> word/entity neighbors; inverse edges ignored."""
    x = [{} for _ in index]
    for r in rows(root / "G04/edges.csv.gz"):
        if r["relation"] in ("contains", "mentions"):
            x[index[r["source"]]][r["target"]] = 1
    return _vectors(x, named)


def g05(root, index, named=False):
    """B @ Q, B=TF-IDF, Q=row-normalized (PPMI + identity)."""
    vocab = {r["node_id"]: i for i, r in enumerate(
        r for r in rows(root / "G05/nodes.csv.gz") if r["node_type"] == "word")}
    br, bc, bv, pr, pc, pv = [], [], [], [], [], []
    for r in rows(root / "G05/edges.csv.gz"):
        u, v, w = r["source"], r["target"], float(r["weight"])
        if r["relation"] == "tfidf":
            br.append(index[u]); bc.append(vocab[v]); bv.append(w)
        elif r["relation"] == "ppmi":
            i, j = vocab[u], vocab[v]
            pr.extend((i, j)); pc.extend((j, i)); pv.extend((w, w))
    size = len(vocab)
    b = sp.csr_matrix((bv, (br, bc)), shape=(len(index), size))
    q = sp.csr_matrix((pv, (pr, pc)), shape=(size, size))
    if size:
        q = normalize(q + sp.eye(size, format="csr"), norm="l1", axis=1)
    x = (b @ q).tocsr()
    return (x, list(vocab)) if named else x


BUILDERS = dict(zip(GRAPHS, (g01, g02, g03, g04, g05)))


def cosine_matrix(x):
    """L2 normalization; zero-vector rows have similarity 0."""
    if x.shape[1] == 0:
        return np.zeros((x.shape[0], x.shape[0]))
    z = normalize(x, norm="l2", axis=1)
    return np.clip((z @ z.T).toarray(), 0, 1)


def load_profile(root, max_documents=1000):
    root = Path(root)
    articles = list(rows(root / "articles.csv.gz"))
    ids = [r["id"] for r in articles]
    if not 2 <= len(ids) <= max_documents:
        raise ValueError(f"Analysis requires 2..{max_documents} articles (dense n² matrices); got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate article ID")
    index = {d: i for i, d in enumerate(ids)}
    labels = np.array([int(r["label"]) for r in articles])
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected ISOT labels 0 or 1")
    matrices = {g: cosine_matrix(builder(root, index)) for g, builder in BUILDERS.items()}
    return ids, labels, matrices
