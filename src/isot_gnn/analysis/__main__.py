"""CLI: analyze existing output runs without reading the original CSV dataset."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import platform
from importlib.metadata import version
from .representations import load_profile, GRAPHS
from .metrics import nearest_label_agreement, pca_from_cosine, random_agreement, agreement_by_label
from . import plots


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run(jerusalem, pilot, output, config, max_documents=1000, jerusalem_all=None, jerusalem_balanced=None):
    roots = {"jerusalem": Path(jerusalem), "pilot": Path(pilot)}
    if jerusalem_all is not None: roots["jerusalem_all"]=Path(jerusalem_all)
    if jerusalem_balanced is not None: roots["jerusalem_balanced"]=Path(jerusalem_balanced)
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    if not cfg["formats"] or any(x not in ("png", "svg", "pdf") for x in cfg["formats"]):
        raise ValueError("formats must contain png, svg or pdf")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    plots.configure(cfg)
    profiles, results, lineage = {}, {}, {}
    for profile, root in roots.items():
        print("Analyzing", profile, root, flush=True)
        ids, labels, matrices = load_profile(root, max_documents)
        profiles[profile] = (ids, labels, matrices)
        folder = output / profile; folder.mkdir()
        records, summaries, projections = [], {}, {}
        for g in GRAPHS:
            mat = matrices[g]
            summaries[g], neighbors = nearest_label_agreement(mat, labels)
            summaries[g].update(agreement_by_label(labels, neighbors))
            projections[g] = pca_from_cosine(mat)
            write_csv(folder / f"{g}_cosine.csv", ["article_id", *ids],
                      ([d, *mat[i]] for i, d in enumerate(ids)))
            coords, var = projections[g]
            write_csv(folder / f"{g}_pca.csv", ["article_id","label","PC1","PC2"],
                      ([d, int(labels[i]), *coords[i]] for i, d in enumerate(ids)))
            for i, (tied, best, score) in enumerate(neighbors):
                records.append((g, ids[i], int(labels[i]), ";".join(ids[j] for j in tied), best, score))
        baseline = random_agreement(labels)
        results[profile] = {"graphs":summaries, "random_baseline":baseline,
                            "pca_variance_percent": {g: projections[g][1].tolist() for g in GRAPHS}}
        write_csv(folder / "nearest_neighbors.csv", ["graph","article_id","label","nearest_ids","cosine","same_label_fraction"], records)
        write_csv(folder / "comparison.csv", ["graph", "coverage", "total", "agreement_fraction", "pc1_variance_percent", "pc2_variance_percent"],
                  ([g, summaries[g]["coverage"], summaries[g]["total"], summaries[g]["agreement"], *projections[g][1]] for g in GRAPHS))
        write_csv(folder / "agreement_by_class.csv",
                  ["graph","label","coverage","total","agreement_fraction","random_baseline","macro_agreement","covered_random_baseline"],
                  ([g,y,d["coverage"],d["total"],d["agreement"],d["random_baseline"],
                    summaries[g]["macro_agreement"],summaries[g]["covered_random_baseline"]]
                    for g in GRAPHS for y,d in summaries[g]["by_label"].items()))
        source_files = ["run_manifest.json","config_used.json","entity_rules_used.json","data_audit.json","articles.csv.gz","features/article_index.csv","features/tfidf_smooth_l2.npz",
                        "G01/edges.csv.gz","G03/mentions.csv.gz","G03/evidence.csv.gz","G04/edges.csv.gz","G05/nodes.csv.gz","G05/edges.csv.gz"]
        lineage[profile] = {"run_dir":str(root), "input_sha256":{s:hashlib.sha256((root/s).read_bytes()).hexdigest() for s in source_files}}
        if profile == "jerusalem":
            plots.heatmaps(ids, labels, matrices, output, cfg)
        elif profile == "pilot":
            plots.agreement(summaries, labels, baseline, output, cfg)
            plots.pca_plots(projections, labels, output, cfg)
        else:
            # Separate output folders so existing V9 figures are not overwritten.
            plots.agreement(summaries, labels, baseline, folder, cfg)
            plots.pca_plots(projections, labels, folder, cfg)
            plots.class_agreement(summaries, labels, folder, cfg)
    write_csv(output / "all_profiles_comparison.csv",
              ["profile","graph","coverage","total","agreement_fraction","random_baseline","covered_random_baseline",
               "agreement_minus_covered_baseline","macro_agreement","true_agreement","fake_agreement","true_coverage","fake_coverage"],
              ([profile,g,r["coverage"],r["total"],r["agreement"],group["random_baseline"],r["covered_random_baseline"],
                r["agreement"]-r["covered_random_baseline"] if r["agreement"] is not None else None,
                r["macro_agreement"],r["by_label"]["1"]["agreement"],r["by_label"]["0"]["agreement"],
                r["by_label"]["1"]["coverage"],r["by_label"]["0"]["coverage"]]
               for profile,group in results.items() for g,r in group["graphs"].items()))
    write_json(output / "results.json", results)
    write_json(output / "analysis_config_used.json", cfg)
    write_json(output / "analysis_manifest.json", {"status":"completed","scope":"descriptive V9/V10; no GNN training or test performance",
                "python":platform.python_version(),"dependencies":{x:version(x) for x in ("numpy","scipy","scikit-learn","matplotlib")},
                "lineage":lineage,"max_documents":max_documents})
    print("Completed:", output, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jerusalem", default="outputs/jerusalem")
    parser.add_argument("--pilot", default="outputs/pilot")
    parser.add_argument("--jerusalem-all", help="Optional cleaned topic run directory")
    parser.add_argument("--jerusalem-balanced", help="Optional balanced topic run directory")
    parser.add_argument("--config", default="configs/analysis.vi.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-documents", type=int, default=1000, help="Safety limit for dense cosine matrices")
    args = parser.parse_args()
    run(args.jerusalem, args.pilot, args.output, args.config, args.max_documents, args.jerusalem_all, args.jerusalem_balanced)


if __name__ == "__main__":
    main()
