"""Label agreement and PCA on cosine Gram matrices, as defined in report V9."""
import numpy as np


def nearest_label_agreement(matrix, labels, tolerance=1e-12):
    """Average same-label fraction over all tied positive nearest neighbors."""
    records = []
    for i in range(len(labels)):
        v = matrix[i].copy()
        v[i] = -1.0
        best = float(v.max())
        tied = np.flatnonzero(np.isclose(v, best, atol=tolerance, rtol=0)) if best > tolerance else []
        score = float(np.mean(labels[tied] == labels[i])) if len(tied) else None
        records.append((list(map(int, tied)), best if len(tied) else None, score))
    scores = [r[2] for r in records if r[2] is not None]
    return {"coverage": len(scores), "total": len(labels),
            "agreement": float(np.mean(scores)) if scores else None}, records


def random_agreement(labels):
    """Expected agreement when drawing another document uniformly."""
    n = len(labels)
    _, counts = np.unique(labels, return_counts=True)
    return float(sum(counts * (counts - 1)) / (n * (n - 1)))


def gram_eigensystem(matrix):
    """Center the cosine Gram matrix and return descending eigenpairs."""
    k = matrix - matrix.mean(axis=0)[None, :] - matrix.mean(axis=1)[:, None] + matrix.mean()
    val, vec = np.linalg.eigh(k)
    order = np.argsort(val)[::-1]
    val, vec = val[order], vec[:, order]
    return k, val, vec


def pca_from_cosine(matrix):
    """PCA of L2-normalized feature vectors via centered linear Gram matrix."""
    _, val, vec = gram_eigensystem(matrix)
    coords = vec[:, :2] * np.sqrt(np.maximum(val[:2], 0))
    total = np.maximum(val, 0).sum()
    variance = 100 * np.maximum(val[:2], 0) / total if total > 1e-12 else np.zeros(2)
    return coords, variance


def agreement_by_label(labels, records):
    """Class-conditional agreement and matched random baseline.

    Reuses the positive-neighbor coverage from nearest_label_agreement;
    classwise rates are conditional on covered anchors. Not classifier recall.
    """
    n = len(labels)
    detail = {}
    for y in (0, 1):
        indices = np.flatnonzero(labels == y)
        scores = [records[i][2] for i in indices if records[i][2] is not None]
        detail[str(y)] = {
            "total": int(len(indices)), "coverage": len(scores),
            "agreement": float(np.mean(scores)) if scores else None,
            "random_baseline": float((len(indices)-1)/(n-1)) if len(indices) else None,
        }
    covered = sum(d["coverage"] for d in detail.values())
    baseline_covered = sum(d["coverage"]*d["random_baseline"] for d in detail.values() if d["coverage"]) / covered if covered else None
    macro = float(np.mean([d["agreement"] for d in detail.values()])) if all(d["agreement"] is not None for d in detail.values()) else None
    return {"by_label":detail, "covered_random_baseline":baseline_covered, "macro_agreement":macro}
