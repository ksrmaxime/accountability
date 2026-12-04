"""
scripts/step2_clean_targets_generic.py

STEP 2 of the GENERIC-KEYWORDS pipeline (download -> step2 -> step3 -> step4a
-> step4b, no step5/step6 — see src/keywords_list_generic.py's module
docstring for why). Quasi-clone of scripts/step2_clean_targets.py: same
article-level cleaning, same sentence splitting / photo-credit stripping /
caption skipping (reused directly from step2_clean_targets.py, imported as a
module, so the two never drift apart on that shared logic), but matching
against the two generic concepts of src/keywords_list_generic.py
(src/step2_targets_generic.py) instead of the federal departments / units /
agencies / councillors of the main pipeline.

Differences from the main step2:
  - no councillor in-office filter (no councillors here) ;
  - no department / target_status / parent_dept metadata (always None —
    see src/step2_targets_generic.py's target_metadata()) ;
  - its own pointer file (data/processed/.last_step2_generic) and its own
    keywords_reference_generic.csv, so the two pipelines' outputs are never
    mixed up or overwritten.

Outputs (in --output_dir):
  step2_clean_generic.parquet / .csv   the dataset
  keywords_reference_generic.csv       the 2 generic concepts searched
  step2_target_counts_generic.csv      rows per concept (quick sanity check)

Usage
-----
  python scripts/step2_clean_targets_generic.py \\
      --input  data/input/download_generic_job<ID>/swissdox_articles_lead.parquet \\
      --output_dir data/processed/step2_generic_job<ID> \\
      --workers 16
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from src.step2_targets_generic import (  # noqa: E402
    build_pattern,
    reference_table,
    resolve_sentence,
    target_metadata,
)

# Reused as-is from the main pipeline's step2 script: sentence splitting,
# photo-credit stripping, caption detection, title dedup, loading. Importing
# this module does NOT run its main() (guarded by `if __name__ ==
# "__main__"` in that file) — it only loads its functions and constants.
import step2_clean_targets as _specific  # noqa: E402

strip_credits = _specific.strip_credits
is_caption = _specific.is_caption
split_sentences = _specific.split_sentences
load = _specific.load
drop_duplicate_titles = _specific.drop_duplicate_titles
STEP2_MAX_SENTENCE_CHARS = _specific.STEP2_MAX_SENTENCE_CHARS
_HTML_ENTITY = _specific._HTML_ENTITY
_day = _specific._day


# ════════════════════════════════════════════════════════════════════════════
# Article -> generic concepts (same shape as the main step2's article_targets)
# ════════════════════════════════════════════════════════════════════════════
def article_targets(text, lang, pubtime, pattern, stats: dict) -> list[tuple[str, str, int]]:
    """[(keyword, matched_alias, n_mentions)] for one article, sorted by keyword."""
    found: dict[str, dict[str, int]] = {}
    counts: dict[str, int] = {}
    day = _day(pubtime)
    offset = 0
    for sent in split_sentences(text if isinstance(text, str) else ""):
        start, offset = offset, offset + len(sent) + 1
        sent = strip_credits(sent)
        if not sent:
            continue
        if is_caption(sent):
            stats["captions"] += 1
            continue
        if len(sent) > STEP2_MAX_SENTENCE_CHARS:
            stats["too_long"] += 1
            continue
        if _HTML_ENTITY.search(sent):
            stats["html_entity"] += 1
            continue
        resolve_sentence(sent, pattern, lang, day, start, found, counts)
    best = lambda aliases: max(aliases, key=lambda a: (len(a), -aliases[a]))  # noqa: E731
    return sorted((kw, best(aliases), counts[kw]) for kw, aliases in found.items())


def extract_chunk(chunk: pd.DataFrame, text_col: str, lang_col: str, pubtime_col: str,
                  pattern) -> tuple[list[dict], dict]:
    stats = {"captions": 0, "too_long": 0, "html_entity": 0}
    rows = []
    for row in chunk.to_dict("records"):
        lang = row.get(lang_col)
        pubtime = row.get(pubtime_col)
        for keyword, alias, n in article_targets(row.get(text_col), lang, pubtime, pattern, stats):
            out = dict(row)
            out["keyword"] = keyword
            out["matched_alias"] = alias
            out["keyword_mentions"] = n
            out.update(target_metadata(keyword, pubtime, lang))
            rows.append(out)
    return rows, stats


# Parallelism: each worker compiles its own pattern once.
_WORKER_PATTERN = None
_WORKER_COLS = None


def _init_worker(cols):
    global _WORKER_PATTERN, _WORKER_COLS
    _WORKER_PATTERN = build_pattern()
    _WORKER_COLS = cols


def _extract_in_worker(chunk):
    return extract_chunk(chunk, *_WORKER_COLS, _WORKER_PATTERN)


FRONT_COLS = [
    "article_id", "keyword", "matched_alias", "keyword_abbrev", "keyword_mentions",
    "target_type", "target_name_fr", "target_name_de",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Download output: parquet or csv")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--title_col", default="title")
    ap.add_argument("--lang_col", default="language")
    ap.add_argument("--pubtime_col", default="pubtime")
    ap.add_argument("--chunk_size", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    help="Parallel processes (default: SLURM_CPUS_PER_TASK, else 1)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = reference_table()
    ref.to_csv(out_dir / "keywords_reference_generic.csv", index=False, encoding="utf-8-sig")
    print(f"[step2-generic] keywords_reference_generic.csv: {ref['keyword'].nunique()} concepts, "
          f"{int(ref['n_surfaces'].sum())} searched spellings")

    print(f"[step2-generic] Reading {in_path} ...")
    df = load(in_path)
    print(f"[step2-generic] {len(df):,} articles loaded")

    df = drop_duplicate_titles(df, title_col=args.title_col, pubtime_col=args.pubtime_col)
    df = df.reset_index(drop=True)

    cols = (args.text_col, args.lang_col, args.pubtime_col)
    chunks = [df.iloc[s:s + args.chunk_size] for s in range(0, len(df), args.chunk_size)]
    workers = max(1, args.workers)
    print(f"[step2-generic] {len(chunks)} chunks of {args.chunk_size} articles, {workers} process(es)", flush=True)

    rows: list[dict] = []
    stats = {"captions": 0, "too_long": 0, "html_entity": 0}
    if workers > 1:
        with mp.Pool(workers, initializer=_init_worker, initargs=(cols,)) as pool:
            results = pool.imap(_extract_in_worker, chunks)
            for i, (chunk_rows, chunk_stats) in enumerate(results, 1):
                rows.extend(chunk_rows)
                for k, v in chunk_stats.items():
                    stats[k] += v
                if i % 50 == 0 or i == len(chunks):
                    print(f"[step2-generic] chunk {i}/{len(chunks)} -> {len(rows):,} rows", flush=True)
    else:
        pattern = build_pattern()
        for i, chunk in enumerate(chunks, 1):
            chunk_rows, chunk_stats = extract_chunk(chunk, *cols, pattern)
            rows.extend(chunk_rows)
            for k, v in chunk_stats.items():
                stats[k] += v
            if i % 50 == 0 or i == len(chunks):
                print(f"[step2-generic] chunk {i}/{len(chunks)} -> {len(rows):,} rows", flush=True)

    print(f"[step2-generic] sentences skipped: captions {stats['captions']:,} | "
          f"> {STEP2_MAX_SENTENCE_CHARS} chars {stats['too_long']:,} | "
          f"HTML entity {stats['html_entity']:,}")

    final = pd.DataFrame.from_records(rows)
    if final.empty:
        final = pd.DataFrame(columns=FRONT_COLS + list(df.columns))
    print(f"[explode] {len(df):,} articles -> {len(final):,} article-concept rows "
          f"({final['keyword'].nunique() if not final.empty else 0} distinct concepts)")

    # Safety net: same as the main pipeline (reused article_id, same target).
    before = len(final)
    final = final.sort_values(args.pubtime_col, na_position="last", kind="stable")
    final = final.drop_duplicates(subset=["article_id", "keyword"], keep="first")
    if before - len(final):
        print(f"[dedup] {before - len(final):,} rows dropped for reused article_id "
              f"(same article_id, same concept; kept the earliest-published version)")
    final = final.sort_values(["article_id", "keyword"], kind="stable").reset_index(drop=True)

    other = [c for c in final.columns if c not in FRONT_COLS]
    final = final[[c for c in FRONT_COLS if c in final.columns] + other]

    out_parquet = out_dir / "step2_clean_generic.parquet"
    out_csv = out_dir / "step2_clean_generic.csv"
    final.to_parquet(out_parquet, index=False)
    final.to_csv(out_csv, index=False)

    counts = (final.groupby(["keyword", "target_type"]).size().rename("rows")
              .reset_index().sort_values("rows", ascending=False))
    counts.to_csv(out_dir / "step2_target_counts_generic.csv", index=False)

    print(f"\n[step2-generic] Final dataset: {len(final):,} article-concept rows "
          f"({final['article_id'].nunique():,} distinct articles, "
          f"{final['keyword'].nunique():,} distinct concepts)")
    if not final.empty:
        print(final["target_type"].value_counts().to_string())
    print(f"[step2-generic] Saved -> {out_parquet}")
    print(f"[step2-generic] Saved -> {out_csv}")
    print(f"[step2-generic] Saved -> {out_dir / 'keywords_reference_generic.csv'}")
    print(f"[step2-generic] Saved -> {out_dir / 'step2_target_counts_generic.csv'}")

    # Pointer for the next step — its OWN pointer, never confused with the
    # main pipeline's data/processed/.last_step2.
    pointer = out_dir.parent / ".last_step2_generic"
    pointer.write_text(str(out_parquet.resolve()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
