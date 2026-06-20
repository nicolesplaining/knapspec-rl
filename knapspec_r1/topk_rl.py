# knapspec_r1/topk_rl.py
"""RL on KnapSpec's top-k DP-frontier candidates.

At each replan, KnapSpec's DP emits a frontier of candidate skip-sets with proxy
features. Instead of taking the proxy-TPT top-1, a learned policy scores the top-k
and picks one, to maximize the *realized* throughput of the following window.

Policy gradient (REINFORCE + EMA baseline). Because selection happens inside
knapspec.optimize() (which runs under torch.inference_mode), we cannot build an
autograd graph there. So we SELECT under inference mode (no grad, store the window
record as plain data) and APPLY the gradient updates after generate() returns, via
apply_updates() — outside inference mode.

Wiring:
  gen.candidate_selector = ctrl.select   # picks a candidate each replan
  gen.on_round           = ctrl.on_round # per-round accepted-token count
  ... gen.generate(...) ...
  ctrl.finalize_last()                   # close the final window
  ctrl.apply_updates()                   # REINFORCE step(s) for this generation
"""
import time
import torch
import torch.nn.functional as F


def _features(c, top1):
    return [
        c["pred_tpt"] - top1["pred_tpt"],
        (c["skip_count"] - top1["skip_count"]) / 72.0,
        c["n_attn_skip"] / 36.0,
        c["n_mlp_skip"] / 36.0,
        c["alpha"] - top1["alpha"],
        c["cos_avg"] - top1["cos_avg"],
        c["pred_draft_len"] / 18.0,
        1.0 if c["is_proxy_top1"] else 0.0,
    ]


FEAT_DIM = 8


class TopKRLController:
    def __init__(self, k=5, lr=0.05, train=True, device="cpu", seed=0):
        self.k = k
        self.train = train
        self.device = device
        self.w = torch.zeros(FEAT_DIM, device=device, requires_grad=True)
        self.b = torch.zeros(1, device=device, requires_grad=True)
        self.opt = torch.optim.Adam([self.w, self.b], lr=lr)
        self.baseline = None
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self._cur = None          # (feats_list, chosen_idx) of in-flight window
        self._win_accepted = 0
        self._last_t = None
        self.pending = []         # [(feats_list, idx, reward)] awaiting an update
        self.choices = []
        self.n_updates = 0

    # ---- wiring callbacks ----
    def on_round(self, accepted):
        self._win_accepted += int(accepted)

    def _now(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _finalize(self):
        """Close the current window: compute its reward, queue an update."""
        if self._cur is None or self._last_t is None:
            return
        dt = self._now() - self._last_t
        reward = (self._win_accepted / dt) if dt > 0 else 0.0
        feats, idx = self._cur
        self.pending.append((feats, idx, reward))
        self._cur = None

    def select(self, candidates, ctx_len):
        # runs UNDER inference_mode: pick only, no autograd
        self._finalize()
        cands = sorted(candidates, key=lambda c: c["pred_tpt"], reverse=True)[: self.k]
        top1 = cands[0]
        feats = [_features(c, top1) for c in cands]
        ft = torch.tensor(feats, dtype=torch.float32, device=self.device)
        scores = ft @ self.w.detach() + self.b.detach()
        probs = F.softmax(scores - scores.max(), dim=0)
        if self.train:
            idx = int(torch.multinomial(probs, 1, generator=self.gen).item())
        else:
            idx = int(torch.argmax(probs).item())
        self._cur = (feats, idx)
        self.choices.append(idx)
        self._win_accepted = 0
        self._last_t = self._now()
        return cands[idx]["skip_set"]

    def finalize_last(self):
        self._finalize()
        self._last_t = None

    def apply_updates(self):
        """REINFORCE step(s) for the queued windows. Call OUTSIDE inference mode."""
        for feats, idx, reward in self.pending:
            if self.baseline is None:
                self.baseline = reward
            adv = reward - self.baseline
            with torch.enable_grad():
                ft = torch.tensor(feats, dtype=torch.float32, device=self.device)
                scores = ft @ self.w + self.b
                logp = F.log_softmax(scores - scores.max().detach(), dim=0)[idx]
                loss = -adv * logp
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            self.baseline = 0.9 * self.baseline + 0.1 * reward
            self.n_updates += 1
        self.pending = []

    def deviation_rate(self):
        if not self.choices:
            return 0.0
        return 1.0 - sum(1 for c in self.choices if c == 0) / len(self.choices)

    def state_dict(self):
        return {"w": self.w.detach().cpu(), "b": self.b.detach().cpu()}

    def load_state_dict(self, sd):
        with torch.no_grad():
            self.w.copy_(sd["w"].to(self.device))
            self.b.copy_(sd["b"].to(self.device))
