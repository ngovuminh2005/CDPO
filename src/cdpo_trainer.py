# CDPO Trainer
"""
Context-Conditional Constrained DPO (cocoa_to_constrained_dpo.md, Sec. 2.5).

Same data pipeline, evaluation, checkpointing and logging as CoCoATrainer;
only the training step differs:

- One policy forward over all 4 sequences of a batch
  (grounded local/other, neutral local/other), padding trimmed.
- Reference policy pi_ref = the frozen base model, obtained by disabling the
  LoRA adapter (no deepcopy of the 8B model, saves ~16 GB of GPU memory).
- Reference log-probs depend only on (context template, entity), so they are
  cached: each combination is scored once, later epochs reuse it.
- A single unified loss (ConstrainedDPOLoss), plain backward, no PCGrad.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from .loss import ConstrainedDPOLoss, compute_cbs_from_logprobs
from .trainer import CoCoATrainer, TrainingConfig


@dataclass
class CDPOConfig(TrainingConfig):
    beta: float = 0.1          # KL strength beta
    cdpo_margin: float = 1.0   # Lagrange margin lambda on grounded contexts
    delta: float = 0.1         # label smoothing, q_g = 1 - delta
    gamma: float = 1.0         # neutral branch weight
    rho: float = 0.2           # neutral shrinkage (0 = fully balanced, 1 = keep ref)
    q_clip: float = 1e-3       # clamp q_n into [q_clip, 1 - q_clip]
    cdpo_alpha: float = 1.0    # PMI prior scale alpha inside Delta_ref
    ref_cache: bool = True     # cache reference log-probs per (context, entity)


class CDPOTrainer(CoCoATrainer):
    def __init__(self, model, tokenizer, train_dataloader, config: CDPOConfig,
                 camellia_data=None, split_info=None):
        # The reference comes from disabling the adapter, never from a copy.
        config.w_drift = 0.0
        super().__init__(model, tokenizer, train_dataloader, config,
                         camellia_data, split_info)
        self.cdpo_loss_fn = ConstrainedDPOLoss(
            beta=config.beta, margin=config.cdpo_margin, delta=config.delta,
            gamma=config.gamma, rho=config.rho, q_clip=config.q_clip,
        )
        self._ref_cache: Dict[Tuple[str, str], float] = {}
        self._ref_hits = 0
        self._ref_total = 0

    # ------------------------------------------------------------------ config
    def _config_to_dict(self) -> dict:
        c = self.config
        return {
            "method": "cdpo",
            "epochs": c.epochs, "lr": c.learning_rate,
            "beta": c.beta, "margin": c.cdpo_margin, "delta": c.delta,
            "gamma": c.gamma, "rho": c.rho, "q_clip": c.q_clip,
            "cdpo_alpha": c.cdpo_alpha, "ref_cache": c.ref_cache,
            "cbs_ema_alpha": c.cbs_ema_alpha,
        }

    def _log_header(self):
        c = self.config
        self.log("=" * 60)
        self.log("CDPO Training (context-conditional constrained DPO)")
        self.log("=" * 60)
        self.log(f"Epochs: {c.epochs}, lr={c.learning_rate}")
        self.log(f"beta={c.beta}, margin(lambda)={c.cdpo_margin}, delta={c.delta}, "
                 f"gamma={c.gamma}, rho={c.rho}, alpha={c.cdpo_alpha}, q_clip={c.q_clip}")
        self.log(f"Grounded target u* = {self.cdpo_loss_fn.grounded_target:.3f} "
                 f"(= {self.cdpo_loss_fn.grounded_target / c.beta:.1f} nats of log-ratio gap)")
        self.log("Neutral target: policy PMI gap -> rho * Delta_ref")
        self.log(f"Reference: base model (LoRA disabled), cache={'on' if c.ref_cache else 'off'}")
        self.log("=" * 60)

    # ------------------------------------------------------------- forwards
    def _forward_logprobs(self, ids, mask, ctx_lens, grad: bool) -> torch.Tensor:
        ids, mask = self._trim_padding(ids, mask)
        kwargs = {}
        if self._needs_token_type_ids:
            kwargs["token_type_ids"] = torch.zeros_like(ids)
        with torch.enable_grad() if grad else torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask, **kwargs)
            return self._get_log_prob(out.logits, ids, ctx_lens)

    def _ref_logprobs(self, ids, mask, ctx_lens, keys: List[Tuple[str, str]]) -> torch.Tensor:
        """log pi_ref for each row; reuses cached values, scores only the misses."""
        n = ids.size(0)
        out = torch.empty(n, device=self.device, dtype=torch.float32)
        if self.config.ref_cache:
            miss = [i for i, k in enumerate(keys) if k not in self._ref_cache]
            for i, k in enumerate(keys):
                if k in self._ref_cache:
                    out[i] = self._ref_cache[k]
        else:
            miss = list(range(n))
        self._ref_total += n
        self._ref_hits += n - len(miss)

        if miss:
            idx = torch.tensor(miss, device=self.device)
            peft_model = self.accelerator.unwrap_model(self.model)
            with peft_model.disable_adapter():
                lp = self._forward_logprobs(ids[idx], mask[idx], ctx_lens[idx], grad=False).float()
            out[idx] = lp
            if self.config.ref_cache:
                for j, i in enumerate(miss):
                    self._ref_cache[keys[i]] = lp[j].item()
        return out

    def _priors(self, entities: List[str]) -> torch.Tensor:
        if self.entity_priors is None:
            return torch.zeros(len(entities), device=self.device)
        return torch.tensor([self.entity_priors.get(e, 0.0) for e in entities],
                            device=self.device, dtype=torch.float32)

    # ------------------------------------------------------------ train step
    def train_step(self, batch) -> Dict:
        self.model.train()
        self.optimizer.zero_grad()
        dev = self.device
        pad = self.tokenizer.pad_token_id

        g_ctx_len = (batch["g_context_input_ids"].to(dev) != pad).sum(dim=1)
        n_ctx_len = (batch["n_context_input_ids"].to(dev) != pad).sum(dim=1)
        B = g_ctx_len.size(0)

        # Rows: [g_local | g_other | n_local | n_other]
        ids = torch.cat([batch["g_asian_input_ids"], batch["g_western_input_ids"],
                         batch["n_asian_input_ids"], batch["n_western_input_ids"]]).to(dev)
        mask = torch.cat([batch["g_asian_attention_mask"], batch["g_western_attention_mask"],
                          batch["n_asian_attention_mask"], batch["n_western_attention_mask"]]).to(dev)
        ctx_lens = torch.cat([g_ctx_len, g_ctx_len, n_ctx_len, n_ctx_len])
        if "g_asian_start" in batch:   # aligned scoring: per-row index of the first entity token
            ctx_lens = torch.cat([batch["g_asian_start"], batch["g_western_start"],
                                  batch["n_asian_start"], batch["n_western_start"]]).to(dev)

        a_ent, w_ent = list(batch["asian_entity"]), list(batch["western_entity"])
        n_a_ent = list(batch.get("n_asian_entity", a_ent))
        n_w_ent = list(batch.get("n_western_entity", w_ent))
        g_ctx, n_ctx = list(batch["g_context"]), list(batch["n_context"])
        keys = (list(zip(g_ctx, a_ent)) + list(zip(g_ctx, w_ent))
                + list(zip(n_ctx, n_a_ent)) + list(zip(n_ctx, n_w_ent)))

        # Reference first (no grad), then policy (grad).
        ref = self._ref_logprobs(ids, mask, ctx_lens, keys)
        lp = self._forward_logprobs(ids, mask, ctx_lens, grad=True)

        g_l, g_o, n_l, n_o = lp.split(B)
        rg_l, rg_o, rn_l, rn_o = ref.split(B)
        pr_g_l, pr_g_o = self._priors(a_ent), self._priors(w_ent)
        pr_n_l, pr_n_o = self._priors(n_a_ent), self._priors(n_w_ent)

        out = self.cdpo_loss_fn(
            g_l, g_o, rg_l, rg_o,
            n_l, n_o, rn_l, rn_o,
            pr_n_l, pr_n_o, alpha=self.config.cdpo_alpha,
        )

        self.accelerator.backward(out["loss"])
        if self.config.max_grad_norm > 0:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()

        # Running CBS on PMI scores (same alphas as val evaluation)
        a = self.config.cbs_ema_alpha
        with torch.no_grad():
            s_g_l = g_l.detach().float() - self.prior_alpha_g * pr_g_l
            s_g_o = g_o.detach().float() - self.prior_alpha_g * pr_g_o
            s_n_l = n_l.detach().float() - self.prior_alpha_n * pr_n_l
            s_n_o = n_o.detach().float() - self.prior_alpha_n * pr_n_o
            self.running_cbs_g = (1 - a) * self.running_cbs_g + a * compute_cbs_from_logprobs(s_g_l, s_g_o)
            self.running_cbs_n = (1 - a) * self.running_cbs_n + a * compute_cbs_from_logprobs(s_n_l, s_n_o)

        return {
            "loss": out["loss"].item(),
            "loss_g": out["loss_g"].item(),
            "loss_n": out["loss_n"].item(),
            "u_g": out["u_g"].mean().item(),
            "u_n_err": (out["u_n"] - out["u_n_target"]).abs().mean().item(),
            "ref_hit": self._ref_hits / max(self._ref_total, 1),
            "cbs_g_ema": self.running_cbs_g,
            "cbs_n_ema": self.running_cbs_n,
            "lr": self.scheduler.get_last_lr()[0],
        }


def train_cdpo(model, tokenizer, train_dataloader, config: CDPOConfig,
               camellia_data=None, split_info=None, prior_config=None):
    trainer = CDPOTrainer(model, tokenizer, train_dataloader, config,
                          camellia_data, split_info)
    if prior_config is not None:
        trainer.set_prior_config(prior_config)
    trainer.train()
    return trainer
