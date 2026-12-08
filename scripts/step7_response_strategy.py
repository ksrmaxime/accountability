"""
scripts/step7_response_strategy.py

STEP 7 of the accountability pipeline -- response strategy typology.

NEW STEP (2026-12-08, Maxime's request). Runs ONLY on rows step 6 confirmed
as having a response (admin_response == "YES") -- the smallest-population
gate in the pipeline so far (narrower than step 4a/4b/5/6, which all run on
keyword_answer == "YES" alone). For every such row, classifies the response
into Maxime's 7-category typology, built from manually reading 91 real
justifications and cross-checking representative cases against full article
text:

  DENIAL, JUSTIFICATION, RESPONSIBILITY_DEFLECTION, MINIMIZATION,
  ACKNOWLEDGMENT, CORRECTIVE_ACTION, PROCEDURAL_RESPONSE

MULTI-label, unlike every previous step: several categories can apply to the
same response at once (e.g. minimizing a problem while also announcing a
corrective action). See src/step7_prompts_remote.py's module docstring for
the full logit-vs-free-text design discussion (decided with Maxime): one
generation call per row, STRICT fixed-format output (one YES/NO line per
category, always in the same order), parsed per-category below rather than
by scanning free prose for keyword mentions -- the latter would false-match
a category that is merely discussed/ruled out in the explanation text (e.g.
"this is not denial, but...").

Single pass, no verify/pass-2 for v1 -- see src/step7_prompts_remote.py's
docstring for why (step 6's own history of two separate failed verify-pass
attempts). Each of the 7 categories is parsed independently and tolerates
partial failure: if the model's response is missing/garbles ONE category's
line but the other 6 parse fine, only that one category comes back NA for
this row rather than discarding the whole row (a deliberate difference from
the single-label steps' all-or-nothing src/verify_utils.py:parse_draft_labeled,
appropriate here because each category is an independent yes/no flag, not
one shared "the" answer).

REMOTE BACKEND ONLY for now: no local/GPU prompt fork
(src/step7_prompts.py) has been written yet -- every other step has one
because the classic pipeline started on local Apertus-8B before the remote
backend existed; step 7 was created directly for the remote/litellm chain
Maxime is currently running, so there has been no local-GPU version to fork
from. Add src/step7_prompts.py and wire --backend transformers/vllm here
the same way scripts/step6_admin_response.py does, if/when a local run of
this step is wanted.

Output columns: response_strategy_denial                  -> "YES" | "NO" | NA
                response_strategy_justification            -> "YES" | "NO" | NA
                response_strategy_responsibility_deflection -> "YES" | "NO" | NA
                response_strategy_minimization              -> "YES" | "NO" | NA
                response_strategy_acknowledgment            -> "YES" | "NO" | NA
                response_strategy_corrective_action         -> "YES" | "NO" | NA
                response_strategy_procedural_response       -> "YES" | "NO" | NA
                response_strategy_explanation      -> free text | NA
                response_strategy_labels           -> "; "-joined category names
                                                       that came back YES, "None"
                                                       if none did, or NA if the
                                                       whole response failed to parse

Usage
-----
  python scripts/step7_response_strategy.py \\
      --input       data/output/step6_remote/results.parquet \\
      --output_base data/output/step7_remote \\
      --model_path  qwen3.8-flash-next --backend litellm \\
      --concurrency 4 --batch_size 4 --temperature 0.0 \\
      --max_new_tokens 220 --max_input_tokens 24576
"""
from __future__ import annotations

import math
import os
import re
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd

from src.client import build_client
from src.runner import run_llm_dataframe, RunConfig
from src.step7_prompts_remote import (
    SYSTEM_PROMPT as SYSTEM_PROMPT_REMOTE,
    build_user_prompt as build_user_prompt_remote,
    CATEGORIES,
)
from src.step7_config import build_mask

EXPLANATION_COL = "response_strategy_explanation"
LABELS_COL = "response_strategy_labels"
CATEGORY_COLS = [f"response_strategy_{c.lower()}" for c in CATEGORIES]
ALL_COLS = CATEGORY_COLS + [EXPLANATION_COL, LABELS_COL]


def _cat_pattern(cat: str) -> str:
    """Allow a space OR underscore between words of a multi-word category
    name (RESPONSIBILITY_DEFLECTION / RESPONSIBILITY DEFLECTION both match)
    -- cheap hardening against a model that doesn't echo the underscore."""
    return cat.replace("_", "[ _]")


_LINE_RE = {
    cat: re.compile(rf"^\s*{_cat_pattern(cat)}\s*[:\-]\s*(YES|NO)\b", re.IGNORECASE | re.MULTILINE)
    for cat in CATEGORIES
}

_PREFIX_RE = re.compile(r"^(EXPLANATION|RATIONALE)\s*[:\-]\s*", re.IGNORECASE)


def parse_response_strategy(raw: str) -> dict:
    """Parse step 7's fixed-format multi-label output. See the module
    docstring and src/step7_prompts_remote.py for the full design
    rationale. Returns a dict with all of ALL_COLS as keys."""
    empty = {col: pd.NA for col in ALL_COLS}
    if not raw or not raw.strip():
        return empty

    text = raw.strip()
    result: dict = {}
    found_any = False
    first_match_start = None
    matched_labels = []

    for cat in CATEGORIES:
        col = f"response_strategy_{cat.lower()}"
        m = _LINE_RE[cat].search(text)
        if m:
            value = m.group(1).upper()
            result[col] = value
            found_any = True
            if first_match_start is None or m.start() < first_match_start:
                first_match_start = m.start()
            if value == "YES":
                matched_labels.append(cat)
        else:
            result[col] = pd.NA

    if not found_any:
        return empty

    explanation = text[:first_match_start].strip() if first_match_start else ""
    explanation = _PREFIX_RE.sub("", explanation).strip()
    result[EXPLANATION_COL] = explanation if explanation else pd.NA
    result[LABELS_COL] = "; ".join(matched_labels) if matched_labels else "None"

    return result


def main() -> int:
    ap = argparse.ArgumentParser()

    # --- I/O ---
    ap.add_argument("--input",        required=True, help="Step 6 merged output: parquet or csv")
    ap.add_argument("--output_base",  required=True)
    ap.add_argument("--text_col",     default="text")
    ap.add_argument("--n_rows",       type=int, default=0)

    # --- Model ---
    ap.add_argument("--model_path",        required=True,
                    help="Remote model identifier, e.g. 'qwen3.8-flash-next' "
                         "(litellm backend -- the only backend this step supports so far).")
    ap.add_argument("--dtype",             default="bf16", choices=["bf16", "fp16", "auto"],
                    help="Ignored -- kept only for CLI-shape parity with the other step scripts.")
    ap.add_argument("--backend",           default="litellm", choices=["litellm"],
                    help="Only 'litellm' exists for this step so far -- see the module "
                         "docstring's 'REMOTE BACKEND ONLY for now' paragraph.")
    ap.add_argument("--trust_remote_code", action="store_true", help="Ignored (litellm backend).")

    # --- Remote API ---
    ap.add_argument("--api_base",    default="https://litellm.dcsr.unil.ch/v1")
    ap.add_argument("--api_key_env", default="UNIL_LITELLM_API_KEY")
    ap.add_argument("--disable_thinking", action="store_true",
                    help="Send chat_template_kwargs={'enable_thinking': false} with every "
                         "request -- see src/client_remote.py's module docstring.")
    ap.add_argument("--concurrency", type=int, default=4,
                    help="Concurrent HTTP requests. 2026-12-08: default lowered to 4, same "
                         "as every other remote step script -- see sbatch_step7_remote_test.sh.")

    # --- Inference (single pass) ---
    ap.add_argument("--batch_size",        required=True, type=int)
    ap.add_argument("--temperature",       required=True, type=float)
    ap.add_argument("--max_new_tokens",    required=True, type=int)
    ap.add_argument("--max_input_tokens",  required=True, type=int)

    # --- Internal ---
    ap.add_argument("--job_id",    default=None)
    ap.add_argument("--task_id",   type=int, default=None,
                    help="Array task index (0-indexed). If omitted, read from SLURM_ARRAY_TASK_ID.")
    ap.add_argument("--num_tasks", type=int, default=None,
                    help="Total number of array tasks. If omitted, read from SLURM_ARRAY_TASK_COUNT.")

    args = ap.parse_args()

    active_system_prompt = SYSTEM_PROMPT_REMOTE
    active_build_user_prompt = build_user_prompt_remote

    task_id = args.task_id
    if task_id is None and os.environ.get("SLURM_ARRAY_TASK_ID"):
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])

    num_tasks = args.num_tasks
    if num_tasks is None and os.environ.get("SLURM_ARRAY_TASK_COUNT"):
        num_tasks = int(os.environ["SLURM_ARRAY_TASK_COUNT"])

    # --- Load merged output (ALL rows) ---
    df = (pd.read_parquet(args.input)
          if args.input.endswith(".parquet")
          else pd.read_csv(args.input, low_memory=False))

    if args.n_rows > 0:
        df = df.head(args.n_rows).copy()
        print(f"[n_rows] Subsetting to first {args.n_rows} rows")

    if task_id is not None and num_tasks is not None:
        chunk_size = math.ceil(len(df) / num_tasks)
        start = task_id * chunk_size
        end   = min(start + chunk_size, len(df))
        print(
            f"[pipeline] Array task {task_id}/{num_tasks} — "
            f"rows {start}:{end} ({end - start} rows)",
            flush=True,
        )
        df = df.iloc[start:end].copy()

    expected_indices = set(df.index)
    eligible = int(build_mask(df, text_col=args.text_col).sum())
    print(f"[pipeline] {len(df):,} rows in chunk — {eligible:,} confirmed-response "
          f"rows sent to the LLM (rest keep response_strategy_* = NA)", flush=True)

    if task_id is not None:
        checkpoint_path = args.output_base + f"_task{task_id}_checkpoint.parquet"
    else:
        checkpoint_path = args.output_base + "_checkpoint.parquet"

    if Path(checkpoint_path).exists():
        ckpt = pd.read_parquet(checkpoint_path)
        if set(ckpt.index) != expected_indices:
            print(
                f"[resume] Checkpoint index mismatch "
                f"(checkpoint={len(ckpt)} rows, expected={len(expected_indices)}) — ignoring stale checkpoint.",
                flush=True,
            )
            Path(checkpoint_path).unlink()
            df = df.copy()
            for col in ALL_COLS:
                df[col] = pd.Series(pd.NA, index=df.index, dtype="string")
        else:
            print(f"[resume] Loading checkpoint: {checkpoint_path}", flush=True)
            df = ckpt
    else:
        for col in ALL_COLS:
            df[col] = pd.Series(pd.NA, index=df.index, dtype="string")

    # --- LLM client ---
    client = build_client(args)

    # --- Single pass: classify response strategy (multi-label) ---
    cfg = RunConfig(
        id_col="__index__",
        text_col=args.text_col,
        batch_size=args.batch_size,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        max_input_tokens=args.max_input_tokens,
    )
    df = run_llm_dataframe(
        df=df,
        cfg=cfg,
        client=client,
        system_prompt=active_system_prompt,
        select_mask_fn=lambda df_: build_mask(df_, text_col=args.text_col),
        build_prompt_fn=lambda row, col: active_build_user_prompt(row, col),
        parse_fn=parse_response_strategy,
        output_cols=ALL_COLS,
        skip_if_already_filled=LABELS_COL,
        checkpoint_path=checkpoint_path,
        checkpoint_every=50,
    )

    # --- Save ALL rows ---
    job_id = (
        os.environ.get("SLURM_ARRAY_JOB_ID")
        or os.environ.get("SLURM_JOB_ID")
        or args.job_id
        or "nojobid"
    )
    if task_id is not None:
        base = f"{args.output_base}_task{task_id}_job{job_id}"
    else:
        base = f"{args.output_base}_job{job_id}"

    parquet_path = base + ".parquet"
    csv_path     = base + ".csv"

    Path(parquet_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    na_count = int(df[LABELS_COL].isna().sum())
    none_count = int((df[LABELS_COL] == "None").sum())
    classified = int(df[LABELS_COL].notna().sum()) - none_count
    print(
        f"Saved: {parquet_path} | {len(df):,} rows total "
        f"({classified:,} classified with >=1 strategy, {none_count:,} classified as "
        f"'None', {na_count:,} NA/untouched)"
    )
    for cat, col in zip(CATEGORIES, CATEGORY_COLS):
        yes_count = int((df[col] == "YES").sum())
        print(f"  {cat}: {yes_count:,} YES")

    if Path(checkpoint_path).exists():
        Path(checkpoint_path).unlink()
        print(f"[checkpoint] Deleted {checkpoint_path}")

    if hasattr(client, "print_stats"):
        client.print_stats()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
