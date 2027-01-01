#!/usr/bin/env python3
"""
Frozen Phase 4 Table & Summary Generator (G13 Checklist Item #22).

Reads ONLY `ptq_icml/results/phase4_confirmatory/phase4_unblinded_summary.json` and emits:
  1. Exact LaTeX rows for Table `tab:confirmatory_12` in `paper/icml2027/main.tex`
  2. Complete 60-seed breakdown Markdown table (`ptq_icml/results/phase4_confirmatory/phase4_tables.md`)
Deterministic, zero manual transcription, preserves all 12 contrasts and all 60 seed differences.
"""

import json
from pathlib import Path

PHASE4_DIR = Path("/home/kaiky/ann-ip/ptq_icml/results/phase4_confirmatory")
SUMMARY_PATH = PHASE4_DIR / "phase4_unblinded_summary.json"


def format_latex_rows(summary: dict) -> str:
    corpus_labels = {"wt2": "WikiText-2", "c4": "C4 (res.)"}
    ctl_labels = {"Base": "Base", "Global_1.05": "Global-1.05", "ER_cent": "ER-cent"}
    lines = []
    prev_model = None
    for c in summary["contrasts"]:
        m = c["model"]
        if prev_model is not None and m != prev_model:
            lines.append(r"\midrule")
        prev_model = m
        ci_lo, ci_hi = c["ci95_basic"]
        lines.append(
            f"{m} & {corpus_labels[c['corpus']]} & {ctl_labels[c['control']]} "
            f"& ${c['D']:+.5f}$ & $[{ci_lo:+.5f}, {ci_hi:+.5f}]$ "
            f"& ${c['calibration_sd']:.5f}$ & {c['negative_seeds']}/5 "
            f"& ${c['p_holm']:.5f}$ \\\\"
        )
    return "\n".join(lines)


def format_markdown_report(summary: dict) -> str:
    out = [
        f"# Phase 4 Confirmatory Summary — Verdict: `{summary['verdict']}`",
        "",
        f"- Statistically supported (`Dbar < 0` and `p_Holm <= 0.05`): **{summary['n_supported']}/12**",
        f"- Statistically supported AND directionally consistent (5/5 negative seeds): **{summary['n_supported_and_consistent']}/12**",
        "",
        "## 12 Primary Contrasts",
        "",
        "| Model | Corpus | Control | Dbar (nats) | 95% Basic CI | s_cal | Seeds < 0 | p_raw | p_Holm | Supported |",
        "|---|---|---|---:|---|---:|---:|---:|---:|:---:|",
    ]
    for c in summary["contrasts"]:
        ci_lo, ci_hi = c["ci95_basic"]
        sup = "YES" if c["statistically_supported"] else "NO"
        out.append(
            f"| {c['model']} | {c['corpus']} | {c['control']} | {c['D']:+.5f} "
            f"| [{ci_lo:+.5f}, {ci_hi:+.5f}] | {c['calibration_sd']:.5f} | {c['negative_seeds']}/5 "
            f"| {c['p_raw']:.5f} | {c['p_holm']:.5f} | {sup} |"
        )
    out.extend(["", "## All 60 Seed-Level Differences (Seeds 101, 202, 303, 404, 505)", ""])
    out.append("| Model | Corpus | Control | Seed 101 | Seed 202 | Seed 303 | Seed 404 | Seed 505 |")
    out.append("|---|---|---|---:|---:|---:|---:|---:|")
    for c in summary["contrasts"]:
        sd = c["seed_differences"]
        out.append(
            f"| {c['model']} | {c['corpus']} | {c['control']} | "
            + " | ".join(f"{v:+.5f}" for v in sd)
            + " |"
        )
    return "\n".join(out) + "\n"


def main():
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Phase 4 summary not yet generated: {SUMMARY_PATH}")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    latex = format_latex_rows(summary)
    md = format_markdown_report(summary)
    (PHASE4_DIR / "phase4_table_rows.tex").write_text(latex + "\n", encoding="utf-8")
    (PHASE4_DIR / "phase4_tables.md").write_text(md, encoding="utf-8")
    print(f"Generated {PHASE4_DIR / 'phase4_table_rows.tex'} and phase4_tables.md")


if __name__ == "__main__":
    main()
