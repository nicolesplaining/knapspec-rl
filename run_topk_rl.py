# run_topk_rl.py
"""Train + eval RL on KnapSpec's top-k DP frontier.

TRAIN (online REINFORCE): generate on train prompts with the policy attached as
candidate_selector; each replan picks a candidate, each window's realized tok/s is
the reward, policy updates online.

EVAL (frozen, argmax): on held-out prompts, compare end-to-end tok/s of
  - proxy_top1 : stock KnapSpec selection (no selector attached)  <- baseline
  - rl_topk    : the trained policy picks among top-k each replan
Paired bootstrap 95% CI. Same gamma / optimize_interval for both.
"""
import argparse, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.knapspec_generator import KnapspecGenerator
from knapspec_r1.topk_rl import TopKRLController


def boot_ci(deltas, n=5000, seed=0):
    if not deltas:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed); m = len(deltas); means = []
    for _ in range(n):
        means.append(sum(deltas[rng.randrange(m)] for _ in range(m)) / m)
    means.sort()
    return (sum(deltas) / m, means[int(0.025 * n)], means[int(0.975 * n)])


def make_gen(env, coeff, args):
    g = KnapspecGenerator(env, gamma=args.gamma, optimize_interval=args.interval,
                          coefficients=coeff, sim_threshold=args.sim_threshold)
    g.threshold = args.threshold
    return g


def run(env, coeff, args, prompt, selector=None):
    gen = make_gen(env, coeff, args)
    if selector is not None:
        gen.candidate_selector = selector.select
        gen.on_round = selector.on_round
    res = gen.generate(prompt=prompt, max_new_tokens=args.max_length, temperature=0.0, sample=False)
    if selector is not None:
        selector.finalize_last()
        if selector.train:
            selector.apply_updates()   # gradient step(s), outside inference mode
    tps = res.num_output_tokens / res.total_time if res.total_time else 0.0
    return tps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=get_valid_dataset_formats())
    ap.add_argument("--train-start", type=int, default=0)
    ap.add_argument("--train-n", type=int, default=15)
    ap.add_argument("--eval-start", type=int, default=15)
    ap.add_argument("--eval-n", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--gamma", type=int, default=10)
    ap.add_argument("--interval", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--policy-out", default="bench_out/topk_policy.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16,
        device_map="auto" if device == "cuda" else None, low_cpu_mem_usage=True).eval()
    env = Env(model=model, tok=tok, device=device, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id)
    torch.set_grad_enabled(False)  # model under no_grad; policy uses enable_grad locally
    coeff = profile_model(env.model)
    print(f"[PROFILE] {coeff}")

    examples = get_dataset(dataset_format=args.dataset, num_samples=None, random_shuffle=False, seed=42)

    def prep(ex):
        p = ex.input
        if args.enable_thinking:
            p = tok.apply_chat_template([{"role": "user", "content": p}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return p

    train_ex = examples[args.train_start:args.train_start + args.train_n]
    eval_ex = examples[args.eval_start:args.eval_start + args.eval_n]

    ctrl = TopKRLController(k=args.k, lr=args.lr, train=True, device="cpu")

    # ---- TRAIN ----
    print(f"[TRAIN] {len(train_ex)} prompts x {args.epochs} epoch(s), gamma={args.gamma}, interval={args.interval}")
    for ep in range(args.epochs):
        for pid, ex in enumerate(train_ex):
            tps = run(env, coeff, args, prep(ex), selector=ctrl)
            print(f"[TRAIN ep{ep} P{pid}] tps={tps:.1f} updates={ctrl.n_updates} "
                  f"baseline={ctrl.baseline:.1f} dev={ctrl.deviation_rate():.2f} "
                  f"w={[round(x,3) for x in ctrl.w.tolist()]}")
    torch.save(ctrl.state_dict(), args.policy_out)
    print(f"[SAVE] {args.policy_out}")

    # ---- EVAL (frozen, argmax) ----
    ctrl.train = False
    ctrl.choices = []
    base_tps, rl_tps = [], []
    print(f"[EVAL] {len(eval_ex)} held-out prompts (start={args.eval_start})")
    for pid, ex in enumerate(eval_ex):
        p = prep(ex)
        b = run(env, coeff, args, p, selector=None)          # proxy top-1
        r = run(env, coeff, args, p, selector=ctrl)          # RL top-k (argmax)
        base_tps.append(b); rl_tps.append(r)
        print(f"[EVAL P{pid}] proxy_top1={b:.1f}  rl_topk={r:.1f}  ({100*(r-b)/b:+.1f}%)")

    bm = sum(base_tps) / len(base_tps)
    rm = sum(rl_tps) / len(rl_tps)
    deltas = [(r - b) / b for r, b in zip(rl_tps, base_tps)]
    sp, lo, hi = boot_ci(deltas)
    print("\n=== RL on top-k frontier (end-to-end tok/s) ===")
    print(f"proxy_top1  {bm:6.2f}  1.000x")
    print(f"rl_topk     {rm:6.2f}  {1+sp:.3f}x  95%CI[{1+lo:.3f}, {1+hi:.3f}]")
    print(f"eval deviation from proxy-top1: {ctrl.deviation_rate():.1%}")


if __name__ == "__main__":
    main()
