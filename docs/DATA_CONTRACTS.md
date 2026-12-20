# Data contracts and statistical definitions

Inputs: title, text, subject, date; source file gives label True=1/Fake=0. ID D1–D6 is stable in Jerusalem; other profiles T/F + 0-based original row. Source titles checked for sample. Audit counts duplicates per input before filtering. For pilot/full, blank bodies excluded; normalized body (Reuters-leading dateline stripped, whitespace collapsed and casefold) hashed; retain first exact normalized duplicate of same label, exclude groups with conflicting labels. This is not near-duplicate detection.

Feature processing: title + text; leading Reuters dateline stripped; lowercase [a-z]{2,}; sklearn English stopwords plus reuters. In min_df/max_vocab selection, ties lexical; all vocabulary trained/described on currently selected group. In G01/G04 max_words_per_doc applies to top count words after shared vocabulary restriction. G01 co-occurrence within original filtered token sequence (not bridging discarded tokens). G02 smooth IDF 1+ln((N+1)/(df+1)) with raw count and L2 normalization. G05 raw IDF ln(N/df), positive TF-IDF only, PMI ln(n_ww' * Nwin / (n_w n_w')), clip to positive, pair count threshold; windows don't cross document boundaries, short article one window, stride per config (empty retained-vocabulary windows still count). G05 self loop weight 1 already present.

## Export fields

- articles.csv.gz: ID, source, row, label, title, subject, date, token_count. Metadata for audit/evaluation, never a numeric feature.
- nodes.csv.gz: node_id, node_type, label (article only), article_id (if applicable), display.
- edges.csv.gz: source, target, relation, weight, evidence_count. One row per undirected edge in G01/G02/G05; replicate direction for a learning framework if needed (except self-loop). G03/G04 directed rows. G03 co_mentions both directions; evidence one per unordered pair per article. G02 cosine weight and adjacency binary are separate. G04 inverse explicit.
- G03 evidence.csv.gz and mentions.csv.gz: article lineage for relation and mentions. Co-mention is not a factual relation. Title predicate candidates can be ambiguous or false; not verified. Entity aliases may conflate similarly named entities and do not cover every entity.
- G02 adjacency_binary.npz, gcn_normalized.npz: CSR matrices, order from features/article_index.csv. A binary no self loops; add I then normalize D^-1/2 (A+I) D^-1/2. 
- features/{tf,tfidf_smooth_l2,tfidf_raw}.npz: CSR, row mapping article_index.csv, col vocabulary.csv (load via scipy.sparse.load_npz).
- G01 per_document.csv.gz: counts and mean degree per article.
- G05 pmi_stats.json: counts and window config.
- comparison.csv / comparison.json: graph-level metrics and type counts.
- preview.png: bounded actual graph subset; G01 uses D1 title token induced subgraph of full article (so can have extra edges/weights not present in title-only V7 illustration). G04 displays forward edges; G03 collapses duplicate co-mention directions for readability; G05 hides self-loops. Diagrams aren't trained embeddings.

## Statistics

- nodes: number of unique exported node IDs.
- nonloop_edges: unique exported relation edge rows excluding loops (G03 parallel relation types counted separately, G04 directed inverse pairs included).
- edge_rows = nonloop_edges + self_loops.
- mean_degree_or_outdegree = 2E/N for undirected, E/N for directed; loops excluded.
- density_simple_nonloop = 2E/(N(N-1)) undirected or E/(N(N-1)) directed. Null for directed multi-relation graphs (conservative; parallel edges possible); global disjoint density G01 not equal to mean per-document density.
- weak_components, isolated_nodes_nonloop, largest_weak_component: connectivity ignoring direction and loops; G01 accumulates independent per-article components.
- edge_homophily = same-label article–article edges / labeled article–article edges. Null when no such edges; never compare to typed edges. Label only enters descriptive stats after graph built.
- build_export_seconds: builder and CSV writing elapsed wall time, not training. Excludes preparation, visualization, model inference; dependent on machine.
- weights of different edge types have different meanings; their averages are not cross-model scores.

All statistics are reproducible for fixed input/version/config except elapsed times. CSV numbers rounded at export to 12 significant digits.

## v0.2.0 — Visualization
PNG 300 DPI và SVG vector; visualization_used.json ghi cấu hình và ID được hiển thị. Các thay đổi trình bày không sửa nodes/edges/weights. Xem VISUALIZATION.md.
