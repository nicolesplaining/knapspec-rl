# run_diagnostic.py
# Collect the reranking diagnostic: for a set of prompts, run real KnapSpec
# decoding and at each re-plan measure real tok/s of every top-k candidate.
# Writes one JSON line per re-plan window to --out.
#
# Example (GPU box):
#   python -m knapspec_rerank.run_diagnostic \
#       --model Qwen/Qwen3-8B --dataset aime24 --num-prompts 10 \
#       --optimize-interval 64 --gamma 8 --horizon 48 --repeats 3 \
#       --out knapspec_rerank/out/diag_qwen3_8b_aime24.jsonl
#
# For a CPU smoke test you must pass --coeffs (profiling needs CUDA events):
#   python -m knapspec_rerank.run_diagnostic --model <qwen-arch> --dataset aime24 \
#       --num-prompts 1 --max-new-tokens 40 --optimize-interval 8 \
#       --coeffs 0.02 1e-5 0.01 --out /tmp/diag.jsonl

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from knapspec_rerank.diagnostic import RerankDiagnosticGenerator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--dataset", type=str, default=None, choices=get_valid_dataset_formats(),
                    help="local/HF dataset via data.get_dataset; ignored if --longctx is set")
    ap.add_argument("--longctx", type=str, default=None, choices=["govreport", "pg19"],
                    help="pull long-context prompts straight from HF (no local data/ files)")
    ap.add_argument("--longctx-tokens", type=int, default=8000,
                    help="target tokenized prompt length for --longctx")
    ap.add_argument("--data-path", type=str, default=None)
    ap.add_argument("--num-prompts", type=int, default=10)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)

    # KnapSpec knobs (mirror benchmark.py defaults).
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--skip-budget", type=int, default=8)
    ap.add_argument("--optimize-interval", type=int, default=64)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--enable-thinking", action="store_true")

    # Diagnostic knobs.
    ap.add_argument("--horizon", type=int, default=48, help="committed tokens per measured rollout")
    ap.add_argument("--repeats", type=int, default=3, help="rollouts per candidate (for noise estimate)")
    ap.add_argument("--max-windows-per-prompt", type=int, default=None)
    ap.add_argument("--max-candidates", type=int, default=None,
                    help="measure only a representative subset of this many candidates per window "
                         "(keeps proxy top-1 + highest pred_tpt + budget spread); for long context")
    ap.add_argument("--coeffs", type=float, nargs=3, default=None,
                    help="c1 c2 c3 to skip profiling (required on CPU)")
    ap.add_argument("--out", type=str, required=True)

    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[ENV] device={device}, dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
    ).eval()

    env = Env(model=model, tok=tok, device=device,
              eos_id=tok.eos_token_id, pad_id=tok.pad_token_id)

    if args.coeffs is not None:
        coefficients = tuple(args.coeffs)
        print(f"[PROFILE] using provided coefficients {coefficients}")
    else:
        print("[PROFILE] profiling attention/MLP latency...")
        coefficients = profile_model(env.model)

    if args.longctx is not None:
        from knapspec_rerank.longctx import build_longctx_prompts
        prompts = build_longctx_prompts(tok, args.longctx,
                                        args.start_idx + args.num_prompts, args.longctx_tokens)
        prompts = prompts[args.start_idx:]  # honor start-idx to collect distinct docs
        print(f"[DATA] {len(prompts)} {args.longctx} prompts (~{args.longctx_tokens} tok each, "
              f"docs {args.start_idx}..{args.start_idx + len(prompts) - 1})")
    else:
        if args.dataset is None:
            ap.error("either --dataset or --longctx is required")
        examples = get_dataset(dataset_format=args.dataset, num_samples=None,
                               random_shuffle=False, seed=args.seed, data_path=args.data_path)
        examples = examples[args.start_idx:args.start_idx + args.num_prompts]
        prompts = [ex.input for ex in examples]
        print(f"[DATA] {len(prompts)} prompts from {args.dataset}")

    gen = RerankDiagnosticGenerator(
        env, gamma=args.gamma, skip_budget_M=args.skip_budget,
        optimize_interval=args.optimize_interval, coefficients=coefficients,
        sim_threshold=args.sim_threshold,
        horizon=args.horizon, repeats=args.repeats,
        max_windows=args.max_windows_per_prompt,
        max_candidates=args.max_candidates,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_windows = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, prompt in enumerate(prompts):
            if device == "cuda":
                torch.cuda.empty_cache()
            if args.enable_thinking:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=True,
                )
            print(f"[{i + 1}/{len(prompts)}] generating (max {args.max_new_tokens} tok)...")
            t0 = time.perf_counter()

            def _write(rec, _i=i):
                rec["prompt_idx"] = args.start_idx + _i
                fh.write(json.dumps(rec) + "\n")
                fh.flush()

            records = gen.generate(prompt=prompt, max_new_tokens=args.max_new_tokens,
                                   on_window=_write)
            dt = time.perf_counter() - t0
            n_windows += len(records)
            print(f"    {len(records)} windows measured in {dt:.1f}s", flush=True)

    print(f"[DONE] {n_windows} windows -> {out_path}")


if __name__ == "__main__":
    main()
