#!/usr/bin/env python3
"""Evaluate local 5 metrics and compile full 8-metric Table 2 for all methods.

Modes:
  --mode local5    : Run in eval-venv. Computes ROUGE-L, BERTScore F1 (roberta-large L17),
                     and CardiffNLP Sentiment/Emotion/Intimacy (reusing frozen reference labels).
  --mode summarize : Computes speaker-macro mean +/- sample std (n-1) across 10 speakers
                     for all 8 Table 2 metrics, runs exact paired sign & Wilcoxon tests
                     (Ours vs each baseline), and writes Markdown + LaTeX + JSON reports.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any


METHODS_ORDER = [
    ("memory", "Memory-Based User Modeling", "Memory"),
    ("rag", "Memory-Based User Modeling", "RAG"),
    ("phf", "Structured User Modeling", "PHF"),
    ("aum", "Structured User Modeling", "AUM"),
    ("humanlm", "Latent State Modeling", "HumanLM"),
]

COLUMNS = [
    ("Lexical", True),
    ("Semantic", True),
    ("Reflective", True),
    ("Grounding", True),
    ("Sentiment", True),
    ("Emotion", True),
    ("Intimacy", False),
    ("Empathy", False),
]


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            if obj.get("result_id"):
                out[obj["result_id"]] = obj
    return out


def exact_sign_test_p(diffs: list[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    pos = sum(1 for d in nz if d > 0)
    k = min(pos, n - pos)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def exact_wilcoxon_p(diffs: list[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    # Average ranks for ties
    abs_vals = sorted((abs(d), idx) for idx, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_vals[j + 1][0] - abs_vals[i][0]) <= 1e-12:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for t in range(i, j + 1):
            ranks[abs_vals[t][1]] = avg_rank
        i = j + 1
    w_pos = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0)
    w_neg = sum(ranks[idx] for idx, d in enumerate(nz) if d < 0)
    w_obs = min(w_pos, w_neg)
    # Exact enumeration (n <= 10 -> at most 1024 sign patterns)
    total = 0
    extreme = 0
    for signs in product((1, -1), repeat=n):
        total += 1
        wp = sum(ranks[idx] for idx, s in enumerate(signs) if s > 0)
        wn = sum(ranks[idx] for idx, s in enumerate(signs) if s < 0)
        if min(wp, wn) <= w_obs + 1e-12:
            extreme += 1
    return min(1.0, extreme / total)


def run_local5(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.repo))
    from src.experiments.realtalk_evaluator import RealTalkLabelEvaluator
    from bert_score import BERTScorer

    frozen = read_jsonl_map(args.frozen / "local/results_with_local_metrics.jsonl")
    evaluator = RealTalkLabelEvaluator()
    print("Loaded RealTalkLabelEvaluator:", json.dumps(evaluator.metadata(), ensure_ascii=False)[:220], flush=True)

    methods = args.methods.split(",")
    for m in methods:
        mdir = args.work_dir / "out" / m
        gen_path = mdir / "generated.jsonl"
        if not gen_path.exists():
            print(f"[{m}] skipping: missing {gen_path}", flush=True)
            continue
        gen = read_jsonl_map(gen_path)
        ids = [i for i in frozen if i in gen and gen[i].get("generated_message")]
        print(f"[{m}] messages={len(ids)}", flush=True)

        ann_path = mdir / "local_annotations.json"
        ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
        todo = [i for i in ids if i not in ann]
        print(f"[{m}] cardiff pending={len(todo)}", flush=True)
        t0 = time.time()
        errs = 0
        for idx, rid in enumerate(todo, 1):
            try:
                ann[rid] = evaluator.annotate(gen[rid]["generated_message"])
            except Exception as exc:  # noqa: BLE001
                errs += 1
                if errs <= 5:
                    print(f"  [{m}] annotate error {rid}: {exc}", flush=True)
            if idx % 50 == 0 or idx == len(todo):
                ann_path.write_text(json.dumps(ann, ensure_ascii=False), encoding="utf-8")
                print(f"  [{m}] cardiff {idx}/{len(todo)} err={errs} ({time.time()-t0:.1f}s)", flush=True)
        ann_path.write_text(json.dumps(ann, ensure_ascii=False), encoding="utf-8")

    # BERTScore in one batch per method
    scorer = BERTScorer(
        model_type="roberta-large",
        num_layers=17,
        lang="en",
        idf=False,
        rescale_with_baseline=False,
        device="cpu",
    )
    for m in methods:
        mdir = args.work_dir / "out" / m
        gen_path = mdir / "generated.jsonl"
        bs_path = mdir / "bertscore_f1.json"
        if not gen_path.exists():
            continue
        gen = read_jsonl_map(gen_path)
        ids = [i for i in frozen if i in gen and gen[i].get("generated_message")]
        bs = json.loads(bs_path.read_text(encoding="utf-8")) if bs_path.exists() else {}
        todo = [i for i in ids if i not in bs]
        if todo:
            t0 = time.time()
            gts = [frozen[i]["ground_truth"] for i in todo]
            gms = [gen[i]["generated_message"] for i in todo]
            _, _, f1 = scorer.score(gms, gts, batch_size=32)
            for rid, val in zip(todo, f1.tolist()):
                bs[rid] = float(val)
            bs_path.write_text(json.dumps(bs, ensure_ascii=False), encoding="utf-8")
            print(f"[{m}] bertscore scored {len(todo)} in {time.time()-t0:.1f}s", flush=True)
        else:
            print(f"[{m}] bertscore already complete ({len(bs)})", flush=True)


def compute_method_metrics(
    frozen: dict[str, dict],
    ref_judge: dict[str, dict],
    gen: dict[str, dict],
    ann: dict[str, dict],
    bs: dict[str, float],
    judge_ckpt: dict[str, Any],
    compute_rouge_l: Any,
) -> dict[str, Any]:
    ids = [i for i in frozen if i in gen and gen[i].get("generated_message")]
    per: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i in ids:
        s = frozen[i]["speaker"]
        gt = frozen[i]["ground_truth"]
        gm = gen[i]["generated_message"]
        per[s]["Lexical"].append(float(compute_rouge_l(gt, gm)))
        if i in bs:
            per[s]["Semantic"].append(float(bs[i]))
        if i in ann:
            r = frozen[i]["local_labels"]["reference"]
            per[s]["Sentiment"].append(float(r["sentiment"] == ann[i]["sentiment"]))
            per[s]["Emotion"].append(float(r["emotion"] == ann[i]["emotion"]))
            per[s]["Intimacy"].append(abs(float(r["intimacy"]) - float(ann[i]["intimacy"])))
        if judge_ckpt and f"{i}:reflectiveness" in judge_ckpt and i in ref_judge:
            rr = ref_judge[i]["reference"]
            per[s]["Reflective"].append(
                float(bool(judge_ckpt[f"{i}:reflectiveness"]) == bool(rr["reflectiveness"]))
            )
            per[s]["Grounding"].append(
                float(bool(judge_ckpt[f"{i}:grounding"]) == bool(rr["grounding"]))
            )
            per[s]["Empathy"].append(
                abs(
                    sum(judge_ckpt[f"{i}:empathy"].values())
                    - sum(rr["empathy"].values())
                )
            )

    speakers = sorted(per.keys())
    per_speaker: dict[str, dict[str, float]] = {}
    for s in speakers:
        per_speaker[s] = {}
        for col, _ in COLUMNS:
            vals = per[s].get(col, [])
            per_speaker[s][col] = st.mean(vals) if vals else float("nan")

    macro: dict[str, float] = {}
    std_n1: dict[str, float] = {}
    for col, _ in COLUMNS:
        vals = [per_speaker[s][col] for s in speakers if not math.isnan(per_speaker[s][col])]
        macro[col] = st.mean(vals) if vals else float("nan")
        std_n1[col] = st.stdev(vals) if len(vals) >= 2 else float("nan")

    return {
        "n_messages": len(ids),
        "n_speakers": len(speakers),
        "macro": macro,
        "std_n1": std_n1,
        "per_speaker": per_speaker,
    }


def run_summarize(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.repo))
    from src.metrics import compute_rouge_l

    frozen = read_jsonl_map(args.frozen / "local/results_with_local_metrics.jsonl")
    ref_judge = read_jsonl_map(args.judge_ref)

    results: dict[str, Any] = {}
    for key, family, label in METHODS_ORDER:
        mdir = args.work_dir / "out" / key
        jdir = args.work_dir / "out" / f"judge-{key}"
        gen = read_jsonl_map(mdir / "generated.jsonl")
        ann = json.loads((mdir / "local_annotations.json").read_text(encoding="utf-8"))
        bs = json.loads((mdir / "bertscore_f1.json").read_text(encoding="utf-8"))
        jck = json.loads((jdir / "checkpoint.json").read_text(encoding="utf-8"))
        mres = compute_method_metrics(frozen, ref_judge, gen, ann, bs, jck, compute_rouge_l)
        mres["family"] = family
        mres["label"] = label
        results[key] = mres

    # Load frozen Ours (V9 + Rule A+B r2) directly from server outputs for exact paired tests
    ours_gen = read_jsonl_map(args.ours_gen)
    ours_ann = json.loads(args.ours_ann.read_text(encoding="utf-8"))
    ours_bs_all = json.loads(args.ours_bs.read_text(encoding="utf-8"))
    ours_bs = ours_bs_all.get("ruleAB-r2", ours_bs_all)
    ours_jck = json.loads(args.ours_judge.read_text(encoding="utf-8"))
    ours_res = compute_method_metrics(
        frozen, ref_judge, ours_gen, ours_ann, ours_bs, ours_jck, compute_rouge_l
    )
    ours_res["family"] = "Ours"
    ours_res["label"] = "Ours"
    results["ours"] = ours_res

    # Paired tests: Ours vs each baseline (positive delta means Ours is better)
    paired: dict[str, dict[str, Any]] = {}
    for key, _, label in METHODS_ORDER:
        paired[key] = {}
        speakers = sorted(ours_res["per_speaker"].keys())
        for col, higher_better in COLUMNS:
            diffs = []
            for s in speakers:
                ov = ours_res["per_speaker"][s][col]
                bv = results[key]["per_speaker"][s][col]
                d = (ov - bv) if higher_better else (bv - ov)
                diffs.append(d)
            wins = sum(1 for d in diffs if d > 1e-12)
            ties = sum(1 for d in diffs if abs(d) <= 1e-12)
            losses = sum(1 for d in diffs if d < -1e-12)
            paired[key][col] = {
                "mean_gain_for_ours": round(st.mean(diffs), 4),
                "wins_ties_losses": f"{wins}/{ties}/{losses}",
                "sign_p": round(exact_sign_test_p(diffs), 4),
                "wilcoxon_p": round(exact_wilcoxon_p(diffs), 4),
            }

    summary = {
        "methods": results,
        "paired_ours_vs_baseline": paired,
    }
    out_json = args.work_dir / "summary_all_methods.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown table
    md_lines = [
        "# Updated REALTALK Table 2 (Reviewer 3 W1 Comparison)",
        "",
        "| Category | Method | Lexical ↑ | Semantic ↑ | Reflective ↑ | Grounding ↑ | Sentiment ↑ | Emotion ↑ | Intimacy ↓ | Empathy ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| Baseline | REALTALK (w/o FT) | 0.14 ± 0.04 | 0.76 ± 0.08 | 0.62 ± 0.13 | 0.40 ± 0.13 | 0.53 ± 0.22 | 0.43 ± 0.22 | 0.06 ± 0.01 | 1.80 ± 0.55 |",
        "| Baseline | REALTALK (w/ FT) | 0.14 ± 0.05 | 0.78 ± 0.04 | 0.77 ± 0.09 | 0.62 ± 0.08 | 0.59 ± 0.18 | 0.46 ± 0.21 | 0.07 ± 0.01 | 1.24 ± 0.12 |",
    ]
    for key, family, label in METHODS_ORDER + [("ours", "Ours", "Ours")]:
        r = results[key]
        cells = [
            f"{r['macro'][c]:.2f} ± {r['std_n1'][c]:.2f}" for c, _ in COLUMNS
        ]
        if key == "ours":
            md_lines.append(f"| **{family}** | **{label}** | " + " | ".join(f"**{x}**" for x in cells) + " |")
        else:
            md_lines.append(f"| {family} | {label} | " + " | ".join(cells) + " |")

    md_lines += [
        "",
        "## Exact 4-Decimal Macro Means",
        "",
        "| Method | n | Lexical ↑ | Semantic ↑ | Reflective ↑ | Grounding ↑ | Sentiment ↑ | Emotion ↑ | Intimacy ↓ | Empathy ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, _, label in METHODS_ORDER + [("ours", "Ours", "Ours")]:
        r = results[key]
        cells = [f"{r['macro'][c]:.4f}" for c, _ in COLUMNS]
        md_lines.append(f"| {label} | {r['n_messages']} | " + " | ".join(cells) + " |")

    md_lines += [
        "",
        "## Paired Speaker-Level Comparisons (Ours vs. Each Prompt-Based Baseline, n=10 Speakers)",
        "",
        "Positive gain = Ours is better (for Intimacy/Empathy, gain = Baseline - Ours).",
        "",
        "| Baseline | Metric | Gain (Ours) | W/T/L | Sign p | Wilcoxon p |",
        "|---|---|---:|---|---:|---:|",
    ]
    for key, _, label in METHODS_ORDER:
        for col, _ in COLUMNS:
            p = paired[key][col]
            md_lines.append(
                f"| {label} | {col} | {p['mean_gain_for_ours']:+.4f} | {p['wins_ties_losses']} | {p['sign_p']:.4f} | {p['wilcoxon_p']:.4f} |"
            )

    md_text = "\n".join(md_lines) + "\n"
    (args.work_dir / "SUMMARY_TABLE2.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("local5", "summarize"), required=True)
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/releases/exp2-realtalk-v9-code"),
    )
    ap.add_argument(
        "--frozen",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/base-v9-frozen"),
    )
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--methods", default="memory,rag,phf,aum,humanlm")
    ap.add_argument(
        "--judge-ref",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/out/full-paperalign-pinned/scored.jsonl"),
    )
    ap.add_argument(
        "--ours-gen",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/out/actor-ruleAB-r2/generated.jsonl"),
    )
    ap.add_argument(
        "--ours-ann",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/out/ann-ruleAB-r2.json"),
    )
    ap.add_argument(
        "--ours-bs",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/out/bertscore_multi.json"),
    )
    ap.add_argument(
        "--ours-judge",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/out/judge-ruleAB-r2/checkpoint.json"),
    )
    args = ap.parse_args()

    if args.mode == "local5":
        run_local5(args)
    else:
        run_summarize(args)


if __name__ == "__main__":
    main()
