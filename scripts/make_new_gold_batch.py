"""
scripts/make_new_gold_batch.py

Draws a fresh batch of candidate rows for manual gold annotation, held out
from the 800 rows already in GOLD_ACCOUNTABILITY.csv -- built to answer a
simple question: do the prompts generalize, or were they over-fit to the
800 rows we iterated on? A genuinely unseen sample is the only way to
check that.

Background (2026-11-30): the original 800-row gold was built in two
passes of 400 (gold_batch 1-8, then 9-16, 50 rows per batch), drawn
"stratifie, seed=42" per the very first analysis note
(CODES/_ARCHIVE_analyses_sept_oct/Accountability_GOLD_vs_Apertus_analyse.md,
28 sept.) -- but the script that did that original draw was never found
again (searched ACCOUNTABILITY_REPO, CODES and THESIS_REPO). This script
is a clean reimplementation for the *next* batch, not a recovery of the
original one. Per Maxime's explicit choice (2026-11-30): plain random
sampling, no stratification.

It draws from the authoritative full corpus (25,790 rows, calendar year
2025) -- NOT the smaller/stale copy that happens to live in this repo's
own data/processed/step2_clean.parquet (9,364 rows, confirmed a different,
older vintage) -- but from the canonical copy kept in CODES:
  CODES/step2_clean_FULL_CORPUS_2025_25790rows.parquet
(itself copied from the NAS's ACCOUNTABILITY/step2_clean.csv, the only
place the real 25,790-row corpus was found intact).

Usage:
  python scripts/make_new_gold_batch.py \
      --full_corpus /path/to/step2_clean_FULL_CORPUS_2025_25790rows.parquet \
      --gold_csv    /path/to/GOLD_ACCOUNTABILITY.csv \
      --n           500 \
      --seed        43 \
      --first_batch_number 17 \
      --output      /path/to/GOLD_ACCOUNTABILITY_candidate_batch17-26.csv

Output: one row per candidate (article_id, keyword, matched_alias,
target_type, ... pubtime, medium_name, ... -- same identifying/content
columns as GOLD_ACCOUNTABILITY.csv), row_id continuing on from gold's own
max row_id, gold_batch assigned in groups of 50 continuing the existing
numbering (17..26 for n=500), and every judgment column
(keyword_answer_draft through gold_annotator) left empty -- ready to run
through the pipeline for drafts and then hand-annotate, exactly like the
original 800 were. This script does NOT touch GOLD_ACCOUNTABILITY.csv or
the full corpus file; it only reads them and writes a new candidate file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Judgment/annotation columns that exist in GOLD_ACCOUNTABILITY.csv but not
# in step2's own output -- left empty in the candidate file, to be filled
# in by the pipeline (the _draft/_justification columns) and then by hand
# (the final columns + manually_verified_by_maxime/gold_annotator).
GOLD_ONLY_COLUMNS = [
    "keyword_answer_draft", "keyword_justification", "keyword_answer",
    "source_attribution_draft", "source_attribution_justification", "source_attribution",
    "source_attribution_forced",
    "source_category_draft", "source_category_justification", "source_category",
    "content_type_draft", "content_type_justification", "content_type",
    "admin_response_draft", "admin_response_justification", "admin_response",
    "keyword_answer_original_LLM_gold", "manually_verified_by_maxime", "gold_annotator",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full_corpus", required=True,
                     help="The full step2-shaped corpus (parquet or csv), e.g. "
                          "CODES/step2_clean_FULL_CORPUS_2025_25790rows.parquet.")
    ap.add_argument("--gold_csv", required=True,
                     help="GOLD_ACCOUNTABILITY.csv -- used only to exclude rows already "
                          "annotated and to continue row_id/gold_batch numbering.")
    ap.add_argument("--n", type=int, default=500, help="How many new candidate rows to draw.")
    ap.add_argument("--seed", type=int, default=43,
                     help="random_state for the draw. The original 800 used seed=42, so this "
                          "defaults to 43 to guarantee a different draw even if the exclusion "
                          "logic below were ever bypassed by mistake.")
    ap.add_argument("--batch_size", type=int, default=50,
                     help="Rows per gold_batch group, matching the existing convention.")
    ap.add_argument("--first_batch_number", type=int, default=None,
                     help="First gold_batch number to assign (continues after gold's own max "
                          "batch number if not given).")
    ap.add_argument("--output", required=True, help="Where to write the candidate CSV.")
    args = ap.parse_args()

    corpus_path = Path(args.full_corpus)
    gold_path = Path(args.gold_csv)
    if not corpus_path.exists():
        print(f"[ERROR] full corpus not found: {corpus_path}", file=sys.stderr)
        return 1
    if not gold_path.exists():
        print(f"[ERROR] gold CSV not found: {gold_path}", file=sys.stderr)
        return 1

    corpus = (pd.read_parquet(corpus_path) if corpus_path.suffix == ".parquet"
              else pd.read_csv(corpus_path, low_memory=False))
    gold = pd.read_csv(gold_path, low_memory=False)

    for col in ("article_id", "keyword"):
        if col not in corpus.columns:
            print(f"[ERROR] '{col}' missing from corpus columns: {list(corpus.columns)}", file=sys.stderr)
            return 1

    corpus = corpus.copy()
    gold = gold.copy()
    corpus["_jid"] = corpus["article_id"].astype(str).str.strip() + "\x1f" + corpus["keyword"].astype(str).str.strip()
    gold["_jid"] = gold["article_id"].astype(str).str.strip() + "\x1f" + gold["keyword"].astype(str).str.strip()

    gold_ids = set(gold["_jid"])
    pool = corpus[~corpus["_jid"].isin(gold_ids)].drop(columns=["_jid"]).copy()

    print(f"[make_new_gold_batch] full corpus:        {len(corpus):,} rows")
    print(f"[make_new_gold_batch] already in gold:     {len(gold_ids):,} rows")
    print(f"[make_new_gold_batch] available pool:      {len(pool):,} rows")

    if args.n > len(pool):
        print(f"[ERROR] asked for {args.n} rows but only {len(pool)} are available outside gold.", file=sys.stderr)
        return 1

    sample = pool.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    print(f"[make_new_gold_batch] drew {len(sample):,} rows (seed={args.seed})")

    # Continue row_id / gold_batch numbering from the existing gold file.
    max_row_id = int(gold["row_id"].max()) if "row_id" in gold.columns else 0
    sample.insert(0, "row_id", range(max_row_id + 1, max_row_id + 1 + len(sample)))

    max_batch = int(gold["gold_batch"].max()) if "gold_batch" in gold.columns else 0
    first_batch = args.first_batch_number if args.first_batch_number is not None else max_batch + 1
    sample["gold_batch"] = first_batch + (sample.index // args.batch_size)

    for col in GOLD_ONLY_COLUMNS:
        if col not in sample.columns:
            sample[col] = pd.NA

    # Match GOLD_ACCOUNTABILITY.csv's own column order where possible.
    ordered_cols = [c for c in gold.columns if c != "_jid" and c in sample.columns]
    remaining = [c for c in sample.columns if c not in ordered_cols]
    sample = sample[ordered_cols + remaining]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out_path, index=False)
    print(f"[make_new_gold_batch] -> {out_path}  ({len(sample):,} rows, "
          f"row_id {sample['row_id'].min()}-{sample['row_id'].max()}, "
          f"gold_batch {sample['gold_batch'].min()}-{sample['gold_batch'].max()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
