# Validation report — v0.1.0

Validated on actual ISOT files supplied in chat, not generated text. Two completed profiles; full profile provided but not executed.

## jerusalem: 6 articles, 783 vocabulary terms
Measured complete pipeline time: 3.644 s in this particular runtime. Not a hardware benchmark.

|Graph|Nodes|Edges excluding self-loop|Self loops|Weak components|Same-label article edge ratio|
|---|---:|---:|---:|---:|---:|
|G01|1254|1688|0|6|N/A|
|G02|6|9|0|1|55.56%|
|G03|5|19|0|1|N/A|
|G04|794|2556|0|1|N/A|
|G05|789|19327|789|1|N/A|

## pilot: 300 articles, 4000 vocabulary terms
Measured complete pipeline time: 8.985 s in this particular runtime. Not a hardware benchmark.

|Graph|Nodes|Edges excluding self-loop|Self loops|Weak components|Same-label article edge ratio|
|---|---:|---:|---:|---:|---:|
|G01|25228|26334|0|3299|N/A|
|G02|300|691|0|32|75.40%|
|G03|47|1020|0|1|N/A|
|G04|4205|52234|0|1|N/A|
|G05|4300|248216|4300|1|N/A|

## Additional checks

- Input audit: True=21,417; Fake=23,481; total 44,898 rows.
- Full corpus normalized-body eligibility: 38,637 rows before token filtering (cleaning rule recorded; no graph built for full).
- Jerusalem: six original source IDs match report V7; 783 vocabulary terms; 1,700 PPMI windows; G02 9 edges / 5 same-label; D1 normalized GCN coefficients 1/3, 1/sqrt(15), 1/sqrt(18).
- G05 D1–peace TF-IDF 0.81093; PPMI peace–israeli ≈0.501; embassy–jerusalem ≈0.295.
- G03 predicate candidate EU → warns → Trump traceable to D1 title; no factual verification.
- CSV endpoint and row counts validated for every graph of both profiles.
- Unit and real-export integration tests: 10/10 passing (see test-log.txt).
- No graph training, accuracy, validation/test performance, or full-corpus runtime claimed.
