# scripts/check_remote_api_models.py
"""
Multi-model compatibility smoke test for src/client_remote.py (RemoteAPIClient),
built on top of scripts/check_remote_api.py's own checks (run that one first
for any single model if you just want the original report).

Context: UNIL asked Maxime to test this pipeline against three more models
behind the same litellm proxy -- qwen3.8-flash-next, qwen4-35b-a3b,
gemma-4-26b-a4b -- in addition to the already-validated Apertus-v1.5-70B.
qwen3.8-flash-next already failed BOTH of this pipeline's two LLM-calling
mechanisms (see scripts/check_remote_api.py's own run against it,
2026-12-xx): chat_many crashed on a None `content` because the model
reasons before answering and burns its token budget doing so, and
logprob_many returns NaN for both candidate letters because the very
first generated token is the start of that reasoning, never a direct
answer letter -- confirmed via the full-generation probe, which showed a
populated `reasoning_content` field and a `content` that only appears
once a large enough token budget lets the model finish reasoning.

This script answers the practical question that failure raises: is a
"thinking" model simply incompatible with this pipeline's remote path, or
can `chat_template_kwargs: {"enable_thinking": false}` (the usual vLLM/
Qwen3 switch for this, passed straight through litellm as an extra JSON
field -- NOT an OpenAI-spec parameter, so untested here before now) turn
it back into a plain, non-reasoning model this pipeline already knows how
to use? It is NOT assumed to work -- it is tested, per model, exactly
like every other claim this project makes about remote models (see
scripts/check_remote_api.py's own module docstring for the same
discipline applied to logprobs support).

For EACH model, this runs four raw requests (via RemoteAPIClient.raw_request,
never chat_many/logprob_many themselves, so nothing here depends on those
functions already working):

  (1) chat, AS-IS, at this pipeline's actual production token budget
      (--prod_max_tokens, default 150 -- matches sbatch_step*_remote_test.sh's
      MAX_NEW_TOKENS/VERIFY_MAX_NEW_TOKENS range) -- does a real pipeline
      step's chat_many call survive unmodified, right now, with no code
      change at all?
  (2) chat, WITH chat_template_kwargs.enable_thinking=false, at the SAME
      production budget -- does the override alone fix (1) without
      needing a bigger token budget?
  (3) logprob-shape request (max_tokens=1, logprobs=True), AS-IS -- is the
      very first generated token already a direct answer letter?
  (4) logprob-shape request, WITH the same override -- does disabling
      thinking make the first token a direct answer letter?

A fifth, generous-budget probe (--diag_max_tokens, default 1500, same
spirit as check_remote_api.py's check #4) runs only AS-IS, purely to
characterise how this model reasons when given room to -- not a
pass/fail check, just context for interpreting (1).

Usage (no sbatch needed -- cheap, ~5 API calls per model):
    python scripts/check_remote_api_models.py
    python scripts/check_remote_api_models.py --models qwen3.8-flash-next,qwen4-35b-a3b,gemma-4-26b-a4b
    python scripts/check_remote_api_models.py --models my-model --prod_max_tokens 140

Needs .env at the repo root with UNIL_LITELLM_API_KEY=... (see .env.example),
same as scripts/check_remote_api.py.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `python scripts/check_remote_api_models.py` finds src/

from src.client_remote import RemoteAPIClient, RemoteAPIConfig  # noqa: E402

DEFAULT_MODELS = ["qwen3.8-flash-next", "qwen4-35b-a3b", "gemma-4-26b-a4b"]

# Deliberately the SAME trivial prompts as scripts/check_remote_api.py, so
# results are directly comparable -- this script isolates "does the
# plumbing/override work", not "is this a good prompt".
CHAT_SYSTEM = "You are a helpful assistant. Answer in one short sentence."
CHAT_USER = "What is the capital of Switzerland?"

LOGPROB_SYSTEM = "You are a careful assistant that answers multiple-choice questions."
LOGPROB_USER = """\
Is the sky blue on a clear day?
Answer with exactly one letter and nothing else:
A = Yes
B = No\
"""

NOTHINK_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


def _inspect_chat_response(resp: dict) -> dict:
    """Pulls apart one chat-completion response the same way
    scripts/check_remote_api.py's thinking-mode probe does: content,
    whatever extra message-level fields exist beyond role/content (e.g.
    reasoning_content), and whether content itself looks like it embeds a
    visible reasoning block."""
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    extra_keys = [k for k in msg if k not in ("role", "content")]
    reasoning_text = ""
    for k in extra_keys:
        v = msg.get(k)
        if isinstance(v, str) and v.strip():
            reasoning_text = v
            break
        if isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, str) and vv.strip():
                    reasoning_text = vv
                    break
    return {
        "ok": True,
        "content": content,
        "content_len": len(content),
        "extra_keys": extra_keys,
        "reasoning_text": reasoning_text,
        "has_visible_think_tag": "<think" in content.lower(),
        "usage": resp.get("usage") or {},
    }


def _inspect_logprob_response(resp: dict) -> dict:
    msg = resp["choices"][0]["message"]
    token0_text = (msg.get("content") or "").strip()
    lp = resp["choices"][0].get("logprobs") or {}
    lp_content = lp.get("content") or []
    top = lp_content[0].get("top_logprobs") if lp_content else []
    by_token = {e.get("token"): e.get("logprob") for e in (top or [])}
    candidate_logprobs = {}
    for letter in ("A", "B"):
        if letter in by_token:
            candidate_logprobs[letter] = by_token[letter]
        elif f" {letter}" in by_token:
            candidate_logprobs[letter] = by_token[f" {letter}"]
        else:
            candidate_logprobs[letter] = float("nan")
    return {
        "ok": True,
        "first_token": token0_text,
        "is_direct_letter": token0_text in ("A", "B"),
        "candidate_logprobs": candidate_logprobs,
        "top_logprobs_preview": [(t.get("token"), round(t.get("logprob", 0.0), 3)) for t in (top or [])[:8]],
        "usage": resp.get("usage") or {},
    }


def try_request(client: RemoteAPIClient, payload: dict, kind: str, inspect_fn):
    try:
        resp = client.raw_request(payload, kind=kind)
        return inspect_fn(resp)
    except Exception as exc:  # noqa: BLE001 -- smoke test, surface any failure clearly
        return {"ok": False, "error": repr(exc)}


def run_one_model(model: str, api_base: str, api_key_env: str, concurrency: int,
                   prod_max_tokens: int, diag_max_tokens: int) -> dict:
    print(f"\n{'='*100}\nMODEL: {model}\n{'='*100}")
    client = RemoteAPIClient(RemoteAPIConfig(
        api_base=api_base, model=model, api_key_env=api_key_env, concurrency=concurrency,
    ))

    base_chat_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM},
            {"role": "user", "content": CHAT_USER},
        ],
        "temperature": 0.0,
    }
    base_logprob_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": LOGPROB_SYSTEM},
            {"role": "user", "content": LOGPROB_USER},
        ],
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 20,
    }

    results = {}

    print(f"\n--- (1) chat AS-IS, max_tokens={prod_max_tokens} (this pipeline's real production budget) ---")
    r1 = try_request(client, dict(base_chat_payload, max_tokens=prod_max_tokens), "chat_asis",
                      _inspect_chat_response)
    results["chat_asis"] = r1
    _print_chat_result(r1)

    print(f"\n--- (2) chat WITH chat_template_kwargs.enable_thinking=false, max_tokens={prod_max_tokens} ---")
    r2 = try_request(client, dict(base_chat_payload, max_tokens=prod_max_tokens, **NOTHINK_EXTRA),
                      "chat_nothink", _inspect_chat_response)
    results["chat_nothink"] = r2
    _print_chat_result(r2)

    print(f"\n--- (3) logprob-shape AS-IS (max_tokens=1) ---")
    r3 = try_request(client, dict(base_logprob_payload, max_tokens=1), "logprob_asis",
                      _inspect_logprob_response)
    results["logprob_asis"] = r3
    _print_logprob_result(r3)

    print(f"\n--- (4) logprob-shape WITH enable_thinking=false (max_tokens=1) ---")
    r4 = try_request(client, dict(base_logprob_payload, max_tokens=1, **NOTHINK_EXTRA),
                      "logprob_nothink", _inspect_logprob_response)
    results["logprob_nothink"] = r4
    _print_logprob_result(r4)

    print(f"\n--- (5) context only: chat AS-IS with a generous budget ({diag_max_tokens} tokens) ---")
    r5 = try_request(client, dict(base_chat_payload, max_tokens=diag_max_tokens), "chat_diag_generous",
                      _inspect_chat_response)
    results["chat_generous"] = r5
    _print_chat_result(r5)

    client.print_stats()
    return results


def _print_chat_result(r: dict) -> None:
    if not r["ok"]:
        print(f"  FAIL -- {r['error']}")
        return
    print(f"  content ({r['content_len']} chars): {r['content'][:200]!r}")
    if r["extra_keys"]:
        print(f"  extra message field(s): {r['extra_keys']}")
        if r["reasoning_text"]:
            preview = r["reasoning_text"][:200] + ("..." if len(r["reasoning_text"]) > 200 else "")
            print(f"  reasoning text preview: {preview!r}")
    if r["has_visible_think_tag"]:
        print("  (content itself contains a visible <think> tag)")
    u = r["usage"]
    if u:
        print(f"  usage: prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')}")


def _print_logprob_result(r: dict) -> None:
    if not r["ok"]:
        print(f"  FAIL -- {r['error']}")
        return
    print(f"  first generated token: {r['first_token']!r} | is a direct A/B letter: {r['is_direct_letter']}")
    print(f"  candidate logprobs: {r['candidate_logprobs']}")
    print(f"  top_logprobs preview: {r['top_logprobs_preview']}")


def verdict_for(results: dict) -> dict:
    def ok_nonempty(key):
        r = results.get(key, {})
        return bool(r.get("ok")) and bool(r.get("content", "").strip())

    def ok_letter(key):
        r = results.get(key, {})
        return bool(r.get("ok")) and bool(r.get("is_direct_letter"))

    chat_asis_ok = ok_nonempty("chat_asis")
    chat_nothink_ok = ok_nonempty("chat_nothink")
    logprob_asis_ok = ok_letter("logprob_asis")
    logprob_nothink_ok = ok_letter("logprob_nothink")
    nothink_supported = results.get("chat_nothink", {}).get("ok", False)

    if chat_asis_ok and logprob_asis_ok:
        verdict = "READY AS-IS -- reuse the Apertus remote sbatch scripts unchanged (just --model)."
    elif logprob_nothink_ok and chat_nothink_ok:
        verdict = ("WORKS WITH enable_thinking=false -- needs one small change to "
                   "src/client_remote.py (pass chat_template_kwargs through), everything else "
                   "(prompts, MAX_NEW_TOKENS, sbatch scripts) can stay the Apertus ones.")
    elif chat_nothink_ok and not logprob_nothink_ok:
        verdict = ("PARTIAL even with enable_thinking=false -- plain generation passes "
                   "(step3 pass1, step4a pass1/pass2, step5, step6) could work with the override, "
                   "but step4b (and any logit-probing pass) still cannot. Would need step4b's "
                   "design changed (e.g. generation+parse instead of logit-probing) for this model "
                   "specifically, or be skipped for it.")
    elif chat_asis_ok and not logprob_asis_ok:
        verdict = ("PARTIAL without any change -- chat-based steps already work at this budget, "
                   "step4b does not. Same remediation options as above for step4b specifically.")
    elif not nothink_supported:
        verdict = ("enable_thinking PARAMETER NOT HONORED (or request failed) -- this proxy/model "
                   "combination doesn't appear to support that override; see raw errors/output above.")
    else:
        verdict = ("NOT COMPATIBLE even with enable_thinking=false -- would need its own, separately "
                   "tuned pipeline path (prompts/token budgets), not a drop-in --model swap on the "
                   "Apertus remote scripts.")
    return dict(
        chat_asis_ok=chat_asis_ok, chat_nothink_ok=chat_nothink_ok,
        logprob_asis_ok=logprob_asis_ok, logprob_nothink_ok=logprob_nothink_ok,
        verdict=verdict,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api_base", default="https://litellm.dcsr.unil.ch/v1")
    ap.add_argument("--api_key_env", default="UNIL_LITELLM_API_KEY")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                     help="comma-separated model names to test")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--prod_max_tokens", type=int, default=150,
                     help="token budget matching this pipeline's real sbatch configs "
                          "(140-150 across step3/4a/5/6) -- the realistic 'does it work as-is' test")
    ap.add_argument("--diag_max_tokens", type=int, default=1500,
                     help="generous budget for the context-only reasoning-length probe")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]

    all_results = {}
    for model in models:
        all_results[model] = run_one_model(
            model, args.api_base, args.api_key_env, args.concurrency,
            args.prod_max_tokens, args.diag_max_tokens,
        )

    print(f"\n\n{'='*100}\nSUMMARY -- compatibility with this pipeline's remote (litellm) path\n{'='*100}")
    verdicts = {}
    for model, results in all_results.items():
        v = verdict_for(results)
        verdicts[model] = v
        print(f"\n{model}")
        print(f"  chat as-is (budget={args.prod_max_tokens}): {'OK' if v['chat_asis_ok'] else 'FAIL'}")
        print(f"  chat with enable_thinking=false:            {'OK' if v['chat_nothink_ok'] else 'FAIL'}")
        print(f"  logprob (single-token) as-is:                {'OK' if v['logprob_asis_ok'] else 'FAIL'}")
        print(f"  logprob (single-token) with enable_thinking=false: {'OK' if v['logprob_nothink_ok'] else 'FAIL'}")
        print(f"  -> {v['verdict']}")

    n_ready = sum(1 for v in verdicts.values() if v["verdict"].startswith("READY"))
    n_fixable = sum(1 for v in verdicts.values() if "enable_thinking=false --" in v["verdict"] and v["verdict"].startswith("WORKS"))
    print(f"\n{n_ready}/{len(models)} ready to use the Apertus remote scripts completely unchanged.")
    print(f"{n_fixable}/{len(models)} would work the same way after one small, shared code change "
          f"(passing chat_template_kwargs through) -- NOT a parallel pipeline.")
    n_other = len(models) - n_ready - n_fixable
    if n_other:
        print(f"{n_other}/{len(models)} need per-model attention beyond that (see each model's verdict above) "
              f"-- a parallel/alternate path may be worth it for those specifically, not necessarily for all three.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
