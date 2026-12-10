"""
scripts/step6_admin_response.py

STEP 6 of the accountability pipeline — admin response detection ("la
réaction").

For every (article, target) row step 3 confirmed as a criticism, asks the
LLM whether the target gives a response to the criticism directed at it in
the article. Runs independently of step 4a/4b/5, on every keyword_answer ==
"YES" row (rows step 3 did not confirm as criticism are left untouched).

Ported from the legacy run7 stage: SYSTEM_PROMPT wording is unchanged. See
src/step6_prompts.py for how the old free-text `critic_answer_final` source
description is now reconstructed from step 4a/4b's structured columns.

Two-pass design (added after the justification-first run showed the label
sometimes contradicting its own justification — see src/verify_utils.py).
This step showed the worst case of the problem: of the rows labelled YES,
40% had a justification that explicitly said no response was given. Pass 2
was added to fix exactly this.

2026-10-13: pass 2 removed anyway. A draft-vs-final comparison on
job65746412 (800-row gold) found pass 2 still net harmful despite the
2026-10-12 fix documented above: on the 133-row evaluable population,
draft recall is 72.1% vs final recall 46.2%, and pass 2 additionally turns
32/133 rows (24%) into an unparseable NA that didn't exist in the draft --
on a fair full-population basis (missing counted as wrong) draft accuracy
is 62.9% vs final's 49.6%. All 15 of the pass-1-correct rows pass 2 touched
were flipped to a WRONG final answer. The pattern: pass 1's justification
almost always opens with the boilerplate "The article does not contain a
direct response from X..." even on rows where its own label is (correctly)
YES, because the actual response it found is implicit/indirect and never
gets stated plainly in that opening sentence. Pass 2, never seeing the
article, reads only that negative-sounding opening and defaults to NO --
i.e. the two-pass design's premise (the justification is more reliable
than the label) does not hold here: the label is usually the more
reliable of the two. Pass 1's own draft label is now written straight to
the final column below, with no second LLM call:

2026-10-20: pass 2 reactivated a second time, on evidence that
job66237092's error profile was different (19 of 25 false positives had
a justification flatly saying no response exists while the recorded
label was still YES -- a pure label/justification contradiction). A
strip-boilerplate preprocessing step (strip_negative_boilerplate() in
src/step6_prompts.py) was added on top so pass 2 only saw the
justification with the reflexive "no direct response" sentence removed.
Abandoned the same day, before ever running on the cluster: reasoning it
through showed the mechanism reduces to a near-deterministic rule with
marginal benefit over just hardcoding it, and leaves 15 of the 19
targeted FP untouched regardless (only rows with surviving text after
the strip ever reach pass 2). Reading the full articles behind the 17
remaining coherent pass-1 errors (11 FN + 6 FP) found only 1 of 17 was a
genuine gold boundary case (fixed directly in GOLD_ACCOUNTABILITY.csv --
Albert Rösti / zones30, NO -> YES); the other 16 were real comprehension
errors, 7 of them sharing one identifiable pattern (confusing which
office/spokesperson organisationally speaks for {keyword}), now addressed
directly in src/step6_prompts.py's USER_TEMPLATE instead (the 2026-10-20
"organisational link" paragraph) -- pass-1-side, no second LLM call
needed. Pass 2 and the strip step are therefore removed again, back to
the 2026-10-13 disabled state, now for this second, independent reason.
strip_negative_boilerplate() is left defined in src/step6_prompts.py,
unused, in case it is useful again later.

  Pass 1 (draft)  — reads the article, writes the justification, then a
    first-guess YES/NO label right after it. Both are kept: the
    justification under `admin_response_justification`, the first-guess
    label under `admin_response_draft`. `admin_response_draft` is then
    copied straight to `admin_response` (see the end of main(), just
    before Save).
  Pass 2 (verify) — no longer called. VERIFY_SYSTEM_PROMPT/build_verify_prompt
    and the --verify_* CLI args below are kept, unused, in case pass 2 is
    revisited later.

Output columns: admin_response              -> "YES" | "NO" | NA  (final = pass-1 draft)
                admin_response_draft         -> "YES" | "NO" | NA  (pass 1)
                admin_response_justification -> free text | NA     (pass 1)

Usage
-----
  python scripts/step6_admin_response.py \\
      --input       data/output/step5/results.parquet \\
      --output_base data/output/step6 \\
      --model_path  /reference/LLM/swiss-ai/Apertus-8B-Instruct-2509 \\
      --dtype bf16 --batch_size 4 --temperature 0.0 \\
      --max_new_tokens 150 --max_input_tokens 16384 \\
      --verify_batch_size 16 --verify_max_new_tokens 8 --verify_max_input_tokens 512
"""
from __future__ import annotations

import math
import os
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import pandas as pd

from src.client import build_client
from src.runner import run_llm_dataframe, RunConfig
from src.step6_prompts import (
    SYSTEM_PROMPT, build_user_prompt,
    VERIFY_SYSTEM_PROMPT, build_verify_prompt,
)
# 2026-11-24: --backend litellm (remote API models via the UNIL/CSCS proxy,
# e.g. the Apertus-70B family) uses its OWN prompt module
# (src/step6_prompts_remote.py), selected right after argparse below -- same
# pattern as scripts/step3_criticism_detection.py, see
# src/step3_prompts_remote.py's module docstring for the full rationale and
# src/step6_prompts_remote.py's own docstring for this file's version of it.
# src/step6_prompts.py (the production vllm/transformers, 8B, local-GPU
# path) is completely unaffected, byte-for-byte, by anything imported here.
from src.step6_prompts_remote import (
    SYSTEM_PROMPT as SYSTEM_PROMPT_REMOTE, build_user_prompt as build_user_prompt_remote,
)
from src.step6_config import build_mask
from src.verify_utils import parse_label_only, parse_draft_labeled

DRAFT_COLS = ["admin_response_draft", "admin_response_justification"]
FINAL_COLS = ["admin_response"]
ALL_COLS = DRAFT_COLS + FINAL_COLS

VERIFY_LABELS = {"YES": "YES", "NO": "NO"}


def parse_draft_output(raw: str) -> dict:
    """A bare label with no real justification is a full failure, not a
    partial success -- see src/verify_utils.py:parse_draft_labeled."""
    empty = {"admin_response_draft": pd.NA, "admin_response_justification": pd.NA}
    label, justification = parse_draft_labeled(raw, VERIFY_LABELS)
    if label is None:
        return empty
    return {"admin_response_draft": label, "admin_response_justification": justification}


def parse_verify_output(raw: str) -> dict:
    return {"admin_response": parse_label_only(raw, VERIFY_LABELS)}


def main() -> int:
    ap = argparse.ArgumentParser()

    # --- I/O ---
    ap.add_argument("--input",        required=True, help="Step 5 merged output: parquet or csv")
    ap.add_argument("--output_base",  required=True)
    ap.add_argument("--text_col",     default="text")
    ap.add_argument("--n_rows",       type=int, default=0)

    # --- Model ---
    # 2026-11-24: --backend "litellm" added alongside "vllm"/"transformers" --
    # sends requests to an OpenAI-compatible gateway (src/client_remote.py)
    # instead of loading a model locally, e.g. swiss-ai/Apertus-v1.5-70B
    # hosted at CSCS via UNIL's litellm proxy on a plain CPU allocation. For
    # this backend, --model_path doubles as the remote model identifier
    # rather than a local filesystem path, and --dtype/--trust_remote_code
    # are simply ignored. See src/client.py's build_client() and
    # src/client_remote.py's module docstring. Same change as
    # scripts/step3_criticism_detection.py.
    ap.add_argument("--model_path",        required=True,
                    help="Local model path (vllm/transformers backends) or remote model "
                         "identifier, e.g. 'swiss-ai/Apertus-v1.5-70B' (litellm backend).")
    ap.add_argument("--dtype",             default="bf16", choices=["bf16", "fp16", "auto"],
                    help="Ignored for --backend litellm.")
    ap.add_argument("--backend",           default="transformers",
                    choices=["vllm", "transformers", "litellm"])
    ap.add_argument("--trust_remote_code", action="store_true",
                    help="Ignored for --backend litellm.")

    # --- Remote API (--backend litellm only) ---
    ap.add_argument("--api_base",    default="https://litellm.dcsr.unil.ch/v1",
                    help="Base URL for the OpenAI-compatible gateway (--backend litellm only).")
    ap.add_argument("--api_key_env", default="UNIL_LITELLM_API_KEY",
                    help="Name of the env var holding the API key (--backend litellm only). "
                         "Never hardcode the key itself -- export it before launching.")
    ap.add_argument("--disable_thinking", action="store_true",
                    help="--backend litellm only: send chat_template_kwargs="
                         "{'enable_thinking': false} with every request, to turn off a "
                         "model's internal reasoning/\"thinking\" block (the standard "
                         "vLLM/Qwen3 switch). Needed for qwen3.8-flash-next -- without it, "
                         "both plain generation and logit-probing read that model's "
                         "reasoning instead of its real answer. See "
                         "src/client_remote.py's module docstring CAVEAT #3 and its "
                         "2026-12-07 changelog entry.")
    ap.add_argument("--concurrency", type=int, default=6,
                    help="Concurrent HTTP requests (--backend litellm only) -- replaces "
                         "--batch_size's role as the parallelism knob for this backend, since "
                         "there is no local GPU batch to size.")
    ap.add_argument("--ablate_source", action="store_true",
                    help="2026-12-10, experimental/ablation only -- force the \"{source}\" "
                         "phrase at the top of every prompt (built from step 4a's "
                         "source_attribution + step 4b's source_category) to always read "
                         "\"an unspecified source\", regardless of what those columns actually "
                         "hold. Simulates running step6 BEFORE step4a/4b exist (as in the "
                         "step3 -> step6 -> step7 -> step4a -> step4b -> step5 reordering "
                         "being evaluated to get admin_response==YES rows through step7 sooner "
                         "on the 25-year run), so its degradation can be measured against the "
                         "Gold set before committing to reordering anything for real. Never set "
                         "this for a production run -- see src/step6_prompts_remote.py's "
                         "_source_phrase docstring comment.")

    # --- Inference: pass 1 (draft, reads the full article) ---
    ap.add_argument("--batch_size",        required=True, type=int)
    ap.add_argument("--temperature",       required=True, type=float)
    ap.add_argument("--max_new_tokens",    required=True, type=int)
    ap.add_argument("--max_input_tokens",  required=True, type=int)

    # --- Inference: pass 2 (verify, reads only the justification) ---
    ap.add_argument("--verify_batch_size",       type=int,   default=16)
    ap.add_argument("--verify_temperature",      type=float, default=0.0)
    ap.add_argument("--verify_max_new_tokens",   type=int,   default=8)
    ap.add_argument("--verify_max_input_tokens", type=int,   default=512)

    # --- Internal ---
    ap.add_argument("--job_id",    default=None)
    ap.add_argument("--task_id",   type=int, default=None,
                    help="Array task index (0-indexed). If omitted, read from SLURM_ARRAY_TASK_ID.")
    ap.add_argument("--num_tasks", type=int, default=None,
                    help="Total number of array tasks. If omitted, read from SLURM_ARRAY_TASK_COUNT.")

    args = ap.parse_args()

    # 2026-11-24: pick the prompt module for pass 1 based on --backend --
    # see the src/step6_prompts_remote import above. vllm/transformers (the
    # production 8B/local-GPU path) keep using src/step6_prompts.py exactly
    # as before, byte-for-byte unaffected. Same pattern as
    # scripts/step3_criticism_detection.py.
    if args.backend == "litellm":
        active_system_prompt = SYSTEM_PROMPT_REMOTE
        active_build_user_prompt = build_user_prompt_remote
    else:
        active_system_prompt = SYSTEM_PROMPT
        active_build_user_prompt = build_user_prompt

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
    print(f"[pipeline] {len(df):,} rows in chunk — {eligible:,} confirmed criticism "
          f"rows sent to the LLM (rest keep admin_response = NA)", flush=True)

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

    # --- Pass 1: draft (justification + first-guess label, from the article) ---
    draft_cfg = RunConfig(
        id_col="__index__",
        text_col=args.text_col,
        batch_size=args.batch_size,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        max_input_tokens=args.max_input_tokens,
    )
    df = run_llm_dataframe(
        df=df,
        cfg=draft_cfg,
        client=client,
        system_prompt=active_system_prompt,
        select_mask_fn=lambda df_: build_mask(df_, text_col=args.text_col),
        build_prompt_fn=lambda row, col: active_build_user_prompt(
            row, col, force_unspecified_source=args.ablate_source
        ),
        parse_fn=parse_draft_output,
        output_cols=DRAFT_COLS,
        skip_if_already_filled="admin_response_draft",
        checkpoint_path=checkpoint_path,
        checkpoint_every=50,
    )

    # --- Pass 2 removed (2026-10-13): see the docstring above for the full
    # evidence (job65746412: draft recall 72.1% vs final recall 46.2%, plus
    # 32/133 rows turned into an unparseable NA by pass 2 that had a draft
    # answer; 15/15 pass-1-correct flips turned wrong, 0 corrected).
    # Pass 1's own draft label is now the final answer: no further LLM call.
    df["admin_response"] = df["admin_response"].where(
        df["admin_response"].notna(), df["admin_response_draft"]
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

    yes_count  = int((df["admin_response"] == "YES").sum())
    no_count   = int((df["admin_response"] == "NO").sum())
    na_count   = int(df["admin_response"].isna().sum())
    just_count = int(df["admin_response_justification"].notna().sum())
    both = df["admin_response_draft"].notna() & df["admin_response"].notna()
    disagree = int((df.loc[both, "admin_response_draft"] != df.loc[both, "admin_response"]).sum())
    print(
        f"Saved: {parquet_path} | {len(df):,} rows total "
        f"(admin_response: {yes_count:,} YES / {no_count:,} NO / {na_count:,} NA | "
        f"admin_response_justification: {just_count:,} filled | "
        f"draft/final disagreement: {disagree:,}/{int(both.sum()):,})"
    )

    if Path(checkpoint_path).exists():
        Path(checkpoint_path).unlink()
        print(f"[checkpoint] Deleted {checkpoint_path}")

    # 2026-11-24: usage telemetry for the remote (--backend litellm) client --
    # pure observability, unrelated to this run's actual results. The local
    # TransformersClient has no print_stats(), so this is a no-op for the
    # GPU path -- see src/client_remote.py's module docstring. Same addition
    # as scripts/step3_criticism_detection.py.
    if hasattr(client, "print_stats"):
        client.print_stats()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
