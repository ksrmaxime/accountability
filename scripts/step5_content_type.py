"""
scripts/step5_content_type.py

STEP 5 of the accountability pipeline — content type classification.

For every (article, target) row step 3 confirmed as a criticism, asks the
LLM whether the criticism is about a specific PUBLIC POLICY choice made by
the target, or about the target as an ENTITY (its behaviour, competence,
integrity, efficiency, or a personal/institutional scandal).

This runs independently of step 4a/4b: every row with keyword_answer ==
"YES" is classified here regardless of what was found (or not) about who
is making the criticism. Rows step 3 did not confirm as criticism are left
untouched — `content_type` stays NA for those.

Two-pass design (added after the justification-first run showed the label
sometimes contradicting its own justification — see src/verify_utils.py).

2026-10-13: pass 2 removed. A draft-vs-final comparison on job65746412
(800-row gold) found pass 2 severely harmful for this step: 55/132 rows
flipped (31 hurt vs only 24 helped), draft accuracy 65.2% vs final 59.8%,
draft F1 73.3% vs final F1 55.5% (recall collapses from 87.5% to 45.8%),
almost entirely via a one-directional ENTITY->POLICY bias. Reading the
flipped justifications shows pass 1 routinely echoes the SYSTEM_PROMPT's
own counterfactual-test wording ("the content and wisdom of the choice
itself", "would not disappear even if executed flawlessly") as boilerplate
filler in its justification even on rows where its own label is (correctly)
ENTITY -- exactly the "justifications that literally echo 'policy choice'"
failure already named in the 2026-10-12 entry above, now shown to still be
reproduced by pass 2 despite that entry's fix attempt. Since pass 2 never
sees the article, it has no way to recover from this and defaults to
POLICY whenever that vocabulary is present. Pass 1's own draft label is
now written straight to the final column below, with no second LLM call
(this held from 2026-10-13 to 2026-10-16, then again as of 2026-10-20 --
see the next two entries):

  Pass 1 (draft)  — reads the article, writes the justification, then a
    first-guess POLICY/ENTITY label right after it. Both are kept: the
    justification under `content_type_justification`, the first-guess
    label under `content_type_draft`. `content_type_draft` is then copied
    straight to `content_type` (see the end of main(), just before Save).
  Pass 2 (verify) — no longer called. VERIFY_SYSTEM_PROMPT/build_verify_prompt
    and the --verify_* CLI args below are kept, unused, in case pass 2 is
    revisited later.

2026-10-16: pass 2 reactivated, then (2026-10-20) removed again -- see
below for both.

2026-10-20: pass 2 removed a second time. The 2026-10-16 reactivation
(VERIFY_SYSTEM_PROMPT rewritten to match the WHAT/HOW SYSTEM_PROMPT that
was live then) was itself superseded on 2026-10-19 when SYSTEM_PROMPT /
USER_TEMPLATE in src/step5_prompts.py were reverted to the original,
higher-recall counterfactual-test wording (the one that scored 78.1% on
job65774182), while VERIFY_SYSTEM_PROMPT was left as the WHAT/HOW version
-- an explicit hybrid experiment. job66237092 (run under that hybrid)
reproduced the exact same one-directional bias as the original 2026-10-13
removal, worse: 63/130 rows flipped, ALL ENTITY(draft)->POLICY(final),
40 of them hurting a correct draft and only 23 helping, vs 0 flips in
the other direction. Root cause confirmed by reading the flipped
justifications: pass 1's reverted counterfactual-style prompt makes it
write justifications saturated with "policy choice" / "the decision
itself" vocabulary even on rows whose own final draft label is (correctly)
ENTITY, and pass 2 -- seeing only that text, never the article -- reads
the vocabulary density rather than the actual logic and defaults to
POLICY. This is the same failure mode as the 2026-10-13 removal, just
triggered by a different (reverted) pass-1 prompt; it is not obviously
fixable by further tweaking VERIFY_SYSTEM_PROMPT's wording alone, since
the problem is upstream, in what pass 1 writes. Pass 1's own draft
(bug-fixed _find_label + MAX_NEW_TOKENS=140) reaches 76.2% accuracy /
95.3% recall on its own (N=130, job66237092 draft-only), which is what is
now kept as the final answer again, with no second LLM call. If pass 2 is
revisited again, it should probably start from fixing pass 1's
justification-writing instructions (e.g. asking it to state topic-vs-target
explicitly and early, before using any "policy" vocabulary) rather than
rewording pass 2 again. Revert using this file's
.bak_20261020_pre_pass2_second_removal copy if pass 2 is reactivated.

Output columns: content_type              -> "Policy" | "Entity" | NA  (final = pass-1 draft)
                content_type_draft         -> "Policy" | "Entity" | NA  (pass 1)
                content_type_justification -> free text | NA            (pass 1)

Usage
-----
  python scripts/step5_content_type.py \\
      --input       data/output/step4b_merged/results.parquet \\
      --output_base data/output/step5 \\
      --model_path  /reference/LLM/swiss-ai/Apertus-8B-Instruct-2509 \\
      --dtype bf16 --batch_size 4 --temperature 0.0 \\
      --max_new_tokens 80 --max_input_tokens 16384 \\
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
from src.step5_prompts import (
    SYSTEM_PROMPT, build_user_prompt,
    VERIFY_SYSTEM_PROMPT, build_verify_prompt,
)
# 2026-11-24: --backend litellm (remote API models via the UNIL/CSCS proxy,
# e.g. the Apertus-70B family) uses its OWN prompt module
# (src/step5_prompts_remote.py), selected right after argparse below -- same
# pattern as scripts/step3_criticism_detection.py, see
# src/step3_prompts_remote.py's module docstring for the full rationale and
# src/step5_prompts_remote.py's own docstring for this file's version of it.
# src/step5_prompts.py (the production vllm/transformers, 8B, local-GPU
# path) is completely unaffected, byte-for-byte, by anything imported here.
from src.step5_prompts_remote import (
    SYSTEM_PROMPT as SYSTEM_PROMPT_REMOTE, build_user_prompt as build_user_prompt_remote,
)
from src.step5_config import build_mask
from src.verify_utils import parse_label_only, parse_draft_labeled

DRAFT_COLS = ["content_type_draft", "content_type_justification"]
FINAL_COLS = ["content_type"]
ALL_COLS = DRAFT_COLS + FINAL_COLS

VERIFY_LABELS = {"POLICY": "Policy", "ENTITY": "Entity"}


def parse_draft_output(raw: str) -> dict:
    """A bare label with no real justification is a full failure, not a
    partial success -- see src/verify_utils.py:parse_draft_labeled."""
    empty = {"content_type_draft": pd.NA, "content_type_justification": pd.NA}
    label, justification = parse_draft_labeled(raw, VERIFY_LABELS)
    if label is None:
        return empty
    return {"content_type_draft": label, "content_type_justification": justification}


def parse_verify_output(raw: str) -> dict:
    return {"content_type": parse_label_only(raw, VERIFY_LABELS)}


def main() -> int:
    ap = argparse.ArgumentParser()

    # --- I/O ---
    ap.add_argument("--input",        required=True, help="Step 3/4 merged output: parquet or csv")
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
    # see the src/step5_prompts_remote import above. vllm/transformers (the
    # production 8B/local-GPU path) keep using src/step5_prompts.py exactly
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
          f"rows sent to the LLM (rest keep content_type = NA)")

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
        build_prompt_fn=lambda row, col: active_build_user_prompt(row, col),
        parse_fn=parse_draft_output,
        output_cols=DRAFT_COLS,
        skip_if_already_filled="content_type_draft",
        checkpoint_path=checkpoint_path,
        checkpoint_every=50,
    )

    # --- Pass 2 removed (2026-10-13): see the docstring above for the full
    # evidence (job65746412: draft F1 73.3% vs final F1 55.5%, recall
    # 87.5% -> 45.8%, 55/132 flips with only 24 of them corrections).
    # Pass 1's own draft label is now the final answer: no further LLM call.
    df["content_type"] = df["content_type"].where(
        df["content_type"].notna(), df["content_type_draft"]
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

    policy = int((df["content_type"] == "Policy").sum())
    entity = int((df["content_type"] == "Entity").sum())
    na_count = int(df["content_type"].isna().sum())
    both = df["content_type_draft"].notna() & df["content_type"].notna()
    disagree = int((df.loc[both, "content_type_draft"] != df.loc[both, "content_type"]).sum())
    print(
        f"Saved: {parquet_path} | {len(df):,} rows total "
        f"(content_type: {policy:,} Policy / {entity:,} Entity / {na_count:,} NA | "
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
