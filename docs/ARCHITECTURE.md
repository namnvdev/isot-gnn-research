# Architecture & implementation boundaries

## Design

`isot_gnn.__main__.run` is the composition root. Each builder takes prepared articles/config/features and exports via a shared graph writer. No builder mutates input; graph outputs are versioned by a distinct output directory. Config and source checksums stored per run.

| Source file | Responsibility |
|---|---|
| data.py | CSV source audit; row lineage; exact normalized body duplicate grouping; selection; tokenization |
| features.py | Count/DF vocabulary; scipy CSR; different IDF formulas |
| graphs/word.py | Streaming disjoint local word graphs, per-document stats |
| graphs/similarity.py | Batch sparse exact cosine top-k / threshold, symmetric union, normalized GCN |
| graphs/entities.py | Regex dictionary and conservative predicate match; article evidence |
| graphs/heterogeneous.py | Typed graph, reverse relations |
| graphs/textgcn.py | Window incidence/positive PMI via sparse matrix multiplication; raw TF-IDF; loops |
| export.py | Compressed CSV, union-find connectivity, numeric statistics |
| visualize.py | Configurable Vietnamese/English bounded subgraph views from exported graph; redraw without graph construction |
| __main__.py | CLI, pipeline, manifest, comparison exports |

## Future GĐ3 (NOT implemented here)

1. Add train/validation/test splits and leakage checks.
2. Add feature/graph loaders (PyTorch/PyG/DGL) with mapping and sparse data contracts. Node features for Word and Entity must be specified; article features available. G03 standalone is entity-centric: classify articles only after adding article→entity aggregation or readout. G01 requires per-article pooling/readout.
3. G02 common input for GCN, GraphSAGE, GAT; G04 shared typed graph for R-GCN, HAN, HGT. Derive explicit D-W-D/D-E-D projections for HAN. G05 separate TextGCN graph and evaluation protocol. Learn attention rather than assume numeric weights.
4. Add training/evaluation, repeated seeds, macro-F1, per-class precision/recall, time.
5. Keep architecture-vs-input comparisons controlled. A comparison across G02/G04/G05 is pipeline-level, not purely architectural.

No PyTorch, model checkpoints or Accuracy/F1 tables in phase 2.

## v0.3.0 extension: V9 descriptive comparison
- analysis/representations.py: five fixed article-level feature extractors; cosine Gram matrix.
- analysis/metrics.py: tie-aware nearest-neighbor label agreement, random baseline, PCA.
- analysis/plots.py: JSON-configured figures; no changes to graph data or metrics.
- analysis/__main__.py: CLI, output data tables and lineage manifest. No training.

## v0.4.0
- data.py supports post-dedup keyword filtering and deterministic balanced subset.
- analysis/__main__.py supports optional two topic runs; existing CLI remains valid.
- analysis/metrics.py adds class-conditioned agreement/coverage, macro agreement and covered-anchor random baseline.
- analysis/plots.py adds class-conditioned comparison figures. No trainable models.

## v0.6.0
- analysis/representations.py: chế độ named trả ma trận và từ điển đặc trưng cùng trật tự cột.
- analysis/metrics.py: tách gram_eigensystem để dùng chung thuật toán PCA cũ.
- analysis/pca_trace.py: truy vết số học, xuất file trung gian và hình minh họa theo từng biểu diễn.
