# src/client.py
from __future__ import annotations

import os

# 2026-10-27 determinism fix -- MUST be set before the first CUDA context is
# created (i.e. before torch is imported anywhere in the process), which is
# why this sits at module level rather than inside _init_transformers: this
# module is imported first by every step4b entry point. Required by
# torch.use_deterministic_algorithms(True) below for cuBLAS matmul kernels
# to use a deterministic (if slightly slower) algorithm instead of whichever
# is fastest for the given shapes -- see
# https://docs.pytorch.org/docs/stable/notes/randomness.html. setdefault()
# so an operator-set value in the sbatch environment is never overridden.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class LLMConfig:
    model_path: str
    dtype: str = "bf16"            # "bf16" | "fp16" | "auto"
    trust_remote_code: bool = True
    max_model_len: int = 8192      # context window (vLLM only)
    backend: str = "vllm"          # "vllm" | "transformers"


class TransformersClient:
    def __init__(self, cfg: LLMConfig):
        if cfg.backend == "vllm":
            self._init_vllm(cfg)
        elif cfg.backend == "transformers":
            self._init_transformers(cfg)
        else:
            raise ValueError(f"Unknown backend: '{cfg.backend}'. Choose 'vllm' or 'transformers'.")

    # ------------------------------------------------------------------
    # vLLM backend (AWQ, GPTQ, BF16 — recommandé sur cluster)
    # ------------------------------------------------------------------
    def _init_vllm(self, cfg: LLMConfig):
        from vllm import LLM, SamplingParams

        self._backend = "vllm"
        self._SamplingParams = SamplingParams

        self.llm = LLM(
            model=cfg.model_path,
            dtype=cfg.dtype,
            trust_remote_code=cfg.trust_remote_code,
            max_model_len=cfg.max_model_len,
        )
        self.tok = self.llm.get_tokenizer()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    # ------------------------------------------------------------------
    # HuggingFace Transformers backend (BF16 natif — pour Apertus etc.)
    # ------------------------------------------------------------------
    def _init_transformers(self, cfg: LLMConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._backend = "transformers"
        self.torch = torch

        # 2026-10-27 determinism fix -- diagnosing why two runs over the
        # EXACT SAME input parquet (confirmed byte-identical) produced
        # different source_summary text for 61/70 rows between job66608678
        # and job66620028, despite temperature=0.0 (do_sample=False,
        # confirmed correct below) on both. Root cause candidate: nothing
        # here forced deterministic GPU kernels, so the default attention
        # backend (SDPA, which can itself dispatch to flash-attention /
        # memory-efficient kernels) and cuBLAS matmuls are only
        # deterministic UP TO FLOATING-POINT REDUCTION ORDER, which is not
        # fixed run-to-run on GPU. In bf16 (narrow mantissa -> more frequent
        # near-ties between candidate next-tokens) over a 220-token
        # autoregressive generation, a single such tie flipping early is
        # enough to send the rest of the generated text in a different
        # direction entirely -- this is a documented limitation of GPU
        # inference, not something specific to Apertus or to this pipeline.
        # warn_only=True rather than strict: some ops genuinely have no
        # deterministic GPU implementation (e.g. certain KV-cache index ops
        # used inside generate()'s decode loop) and would otherwise raise
        # and kill the whole SLURM array task; eager attention (below) and
        # the CUBLAS_WORKSPACE_CONFIG env var (top of this file) are what
        # actually remove the two most relevant sources of nondeterminism
        # for a plain causal-LM forward pass under inference_mode -- this
        # call catches anything else and logs a warning instead of crashing.
        torch.use_deterministic_algorithms(True, warn_only=True)

        self.tok = AutoTokenizer.from_pretrained(
            cfg.model_path,
            trust_remote_code=cfg.trust_remote_code,
        )
        self.tok.padding_side = "left"
        # Truncate from the LEFT (drop the start of the prompt, not the
        # end) when a prompt exceeds max_input_tokens. Every prompt in
        # this pipeline puts the article first and the actual instruction
        # ("answer with exactly one word...") last -- the default
        # right-truncation would silently cut off that instruction for
        # any article long enough to overflow the budget, which the
        # model would then have no way to comply with. Left-truncation
        # instead sacrifices the beginning of the article, which is far
        # less damaging. See the step3 NA investigation (job65125145
        # report) for the evidence this was actually happening.
        self.tok.truncation_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        dtype = torch.bfloat16 if cfg.dtype == "bf16" else torch.float16

        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_path,
            trust_remote_code=cfg.trust_remote_code,
            dtype=dtype,
            device_map="auto",
            # 2026-10-27 determinism fix -- without this, transformers picks
            # SDPA by default, which itself dispatches to flash-attention or
            # memory-efficient CUDA kernels depending on the input shapes;
            # both are fast but explicitly NOT guaranteed bit-reproducible
            # run-to-run (documented upstream). "eager" computes attention
            # with plain, deterministic matmul/softmax ops instead -- slower,
            # but removes the single most likely source of the run-to-run
            # summary drift this is meant to fix.
            attn_implementation="eager",
        ).eval()

    # ------------------------------------------------------------------
    # Interface commune — identique peu importe le backend
    # ------------------------------------------------------------------
    def chat_many(
        self,
        system_prompt: str,
        user_prompts: List[str],
        temperature: float = 0.0,
        max_new_tokens: int = 200,
        max_input_tokens: int = 7168,
    ) -> List[str]:
        if not user_prompts:
            return []

        prompts = []
        for up in user_prompts:
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": up})
            prompts.append(
                self.tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        if self._backend == "vllm":
            return self._generate_vllm(prompts, temperature, max_new_tokens, max_input_tokens)
        else:
            return self._generate_transformers(prompts, temperature, max_new_tokens, max_input_tokens)

    def _generate_vllm(self, prompts, temperature, max_new_tokens, max_input_tokens):
        truncated = []
        for p in prompts:
            ids = self.tok.encode(p)
            if len(ids) > max_input_tokens:
                # Keep the TAIL, not the head: the instruction asking for
                # the final one-word answer sits at the end of every
                # prompt in this pipeline, right after the article. See
                # the matching truncation_side="left" fix in
                # _init_transformers above for the full rationale.
                ids = ids[-max_input_tokens:]
                p = self.tok.decode(ids, skip_special_tokens=False)
            truncated.append(p)

        sampling = self._SamplingParams(
            temperature=float(temperature),
            max_tokens=int(max_new_tokens),
        )
        outputs = self.llm.generate(truncated, sampling)
        return [out.outputs[0].text.strip() for out in outputs]

    def _generate_transformers(self, prompts, temperature, max_new_tokens, max_input_tokens):
        do_sample = float(temperature) > 0.0

        # Sort by token length to minimise padding waste within each batch
        pairs = sorted(enumerate(prompts), key=lambda x: len(self.tok.encode(x[1])))
        sorted_indices = [p[0] for p in pairs]
        sorted_prompts = [p[1] for p in pairs]

        sorted_results = self._generate_with_fallback(
            sorted_prompts, do_sample, temperature, max_new_tokens, max_input_tokens
        )

        # Restore original order
        results = [None] * len(prompts)
        for orig_idx, result in zip(sorted_indices, sorted_results):
            results[orig_idx] = result
        return results

    def _generate_with_fallback(self, prompts, do_sample, temperature, max_new_tokens, max_input_tokens):
        """Try to generate for all prompts at once; on OOM, split in half and retry."""
        if not prompts:
            return []

        try:
            enc = self.tok(
                prompts,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
                padding=True,
            )
            enc = {k: v.to(self.model.device) for k, v in enc.items()}

            with self.torch.inference_mode():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=do_sample,
                    temperature=float(temperature) if do_sample else None,
                    pad_token_id=self.tok.pad_token_id,
                    use_cache=True,
                )

            input_len = enc["input_ids"].shape[1]
            results = [
                self.tok.decode(out[i, input_len:], skip_special_tokens=True).strip()
                for i in range(len(prompts))
            ]
            del enc, out
            self.torch.cuda.empty_cache()
            return results

        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(prompts) == 1:
                # Single prompt is too long even alone — skip it
                print(f"[OOM] Single prompt exceeds GPU memory even alone, skipping.", flush=True)
                return [""]
            mid = len(prompts) // 2
            print(f"[OOM] Batch of {len(prompts)} → retrying as {mid} + {len(prompts) - mid}", flush=True)
            left  = self._generate_with_fallback(prompts[:mid],  do_sample, temperature, max_new_tokens, max_input_tokens)
            right = self._generate_with_fallback(prompts[mid:], do_sample, temperature, max_new_tokens, max_input_tokens)
            return left + right

    # ------------------------------------------------------------------
    # Logit-probing (NO generation) — 2026-10-26+ step4b redesign.
    # Reads the model's raw next-token logits for a small set of
    # candidate single-token answers (e.g. "A"/"B") instead of generating
    # text. See src/step4b_logit_prompts.py and src/step4b_logit_utils.py
    # for how this is turned into calibrated, order-debiased probabilities,
    # and scripts/check_step4b_logit_tokens.py to verify candidate letters
    # tokenize as expected before relying on this.
    # ------------------------------------------------------------------
    def logprob_many(
        self,
        system_prompt: str,
        user_prompts: List[str],
        candidate_letters: List[str],
        max_input_tokens: int = 7168,
    ) -> List[dict]:
        """One forward pass per prompt (never a generation loop): returns,
        for each prompt, a dict {letter: raw_logit} for exactly the given
        candidate letters' next-token logits -- NOT yet probabilities (the
        restricted softmax lives in src/step4b_logit_utils.softmax_restricted,
        kept separate from this backend-specific I/O code).

        Each candidate letter must tokenize to a SINGLE token for this
        tokenizer -- checked eagerly on first use (and cached): a mismatch
        raises immediately rather than silently reading the wrong token's
        logit.
        """
        if not user_prompts:
            return []

        if self._backend != "transformers":
            raise NotImplementedError(
                "logprob_many is only implemented for backend='transformers' (direct "
                "access to raw model logits via model(**enc).logits). The 'vllm' backend "
                "would need its own implementation, e.g. via "
                "SamplingParams(prompt_logprobs=0) -- not done here since this cluster "
                "currently runs step4b with backend='transformers'."
            )

        candidate_ids = [self._single_token_id(letter) for letter in candidate_letters]

        prompts = []
        for up in user_prompts:
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": up})
            prompts.append(
                self.tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        # Sort by length to minimise padding waste -- same convention as
        # _generate_transformers.
        pairs = sorted(enumerate(prompts), key=lambda x: len(self.tok.encode(x[1])))
        sorted_indices = [p[0] for p in pairs]
        sorted_prompts = [p[1] for p in pairs]

        sorted_results = self._logprob_with_fallback(
            sorted_prompts, candidate_letters, candidate_ids, max_input_tokens
        )

        results = [None] * len(prompts)
        for orig_idx, result in zip(sorted_indices, sorted_results):
            results[orig_idx] = result
        return results

    def _single_token_id(self, letter: str) -> int:
        cache = getattr(self, "_single_token_cache", None)
        if cache is None:
            cache = {}
            self._single_token_cache = cache
        if letter in cache:
            return cache[letter]
        ids = self.tok.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"Candidate letter {letter!r} does not encode to a single token for this "
                f"tokenizer (got {len(ids)} token ids: {ids}). logprob_many requires every "
                f"candidate letter to be exactly one token -- run "
                f"scripts/check_step4b_logit_tokens.py first to find letters that work."
            )
        cache[letter] = ids[0]
        return ids[0]

    def _logprob_with_fallback(self, prompts, candidate_letters, candidate_ids, max_input_tokens):
        """Mirrors _generate_with_fallback's OOM-split-and-retry pattern,
        but for a single forward pass (no generation loop, so no
        max_new_tokens/do_sample/temperature to pass)."""
        if not prompts:
            return []

        try:
            enc = self.tok(
                prompts,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
                padding=True,
            )
            enc = {k: v.to(self.model.device) for k, v in enc.items()}

            with self.torch.inference_mode():
                out = self.model(**enc)
                # padding_side="left" (set in _init_transformers) means
                # column -1 is the next-token-to-predict position for
                # EVERY row in the batch, regardless of each prompt's
                # real (unpadded) length.
                next_token_logits = out.logits[:, -1, :]
                candidate_logits = next_token_logits[:, candidate_ids]

            results = [dict(zip(candidate_letters, row)) for row in candidate_logits.tolist()]

            del enc, out, next_token_logits, candidate_logits
            self.torch.cuda.empty_cache()
            return results

        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(prompts) == 1:
                print("[OOM] Single prompt exceeds GPU memory even alone, skipping (logprob_many).", flush=True)
                return [{letter: float("nan") for letter in candidate_letters}]
            mid = len(prompts) // 2
            print(f"[OOM] Batch of {len(prompts)} -> retrying as {mid} + {len(prompts) - mid} (logprob_many)", flush=True)
            left = self._logprob_with_fallback(prompts[:mid], candidate_letters, candidate_ids, max_input_tokens)
            right = self._logprob_with_fallback(prompts[mid:], candidate_letters, candidate_ids, max_input_tokens)
            return left + right


# ----------------------------------------------------------------------------
# Factory -- 2026-11-18, added alongside the new remote-API backend
# (src/client_remote.py). Every script that builds its LLM client now goes
# through build_client(args) instead of constructing TransformersClient
# directly, so --backend litellm works with zero other changes to that
# script's own logic/prompts/parsing. See scripts/step3_criticism_detection.py
# for the reference CLI wiring (--api_base/--api_key_env/--concurrency).
# ----------------------------------------------------------------------------
def build_client(args):
    """Returns the right client for args.backend:
      - 'vllm' / 'transformers' -> TransformersClient (local GPU, unchanged).
      - 'litellm' -> RemoteAPIClient (src/client_remote.py), sending requests
        to an OpenAI-compatible gateway (UNIL's litellm proxy fronting
        UNIL-CI and CSCS-hosted models, e.g. swiss-ai/Apertus-v1.5-70B)
        instead of loading a model locally. args.model_path doubles as the
        remote model identifier for this backend -- no separate CLI flag,
        to keep every script's existing --model_path argument meaningful
        for both backends.
    """
    if args.backend in ("vllm", "transformers"):
        return TransformersClient(
            LLMConfig(
                model_path=args.model_path,
                dtype=args.dtype,
                trust_remote_code=args.trust_remote_code,
                backend=args.backend,
            )
        )
    elif args.backend == "litellm":
        from src.client_remote import RemoteAPIClient, RemoteAPIConfig

        # 2026-12-07: --disable_thinking (see each step script's own argparse
        # help) turns into chat_template_kwargs={"enable_thinking": False} --
        # the standard vLLM/Qwen3 switch some remote models (e.g.
        # qwen3.8-flash-next) need to stop emitting an internal reasoning
        # block before their answer, which otherwise breaks both chat_many
        # (content=None once the token budget runs out mid-reasoning) and
        # logprob_many (the single read token is the start of that reasoning,
        # never the real answer) -- see src/client_remote.py's module
        # docstring CAVEAT #3 and its 2026-12-07 changelog entry. getattr()
        # with a False default so any caller that hasn't been given this new
        # flag still behaves exactly as before.
        chat_template_kwargs = (
            {"enable_thinking": False} if getattr(args, "disable_thinking", False) else None
        )
        return RemoteAPIClient(
            RemoteAPIConfig(
                api_base=args.api_base,
                model=args.model_path,
                api_key_env=args.api_key_env,
                concurrency=args.concurrency,
                chat_template_kwargs=chat_template_kwargs,
            )
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend!r}")
