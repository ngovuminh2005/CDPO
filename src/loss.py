# CoCoA Loss Functions
"""
Two objectives, matching the paper:
- Grounded alignment (L_g): SoftContrastiveLoss  - Eq. 5
      L_g = -log sigmoid( (s(e_l|c_g) - s(e_o|c_g)) / tau )
  implemented as a 2-way (local, other) softmax cross-entropy, which is
  mathematically identical to the sigmoid form above.
- Neutral calibration (L_n): NeutralMSELoss       - Eq. 7
      L_n = ( (s(e_l|c_n) - s(e_o|c_n)) / kappa )^2

The drift regularizer (L_d, Eq. 8) is a gap-based MSE computed inline in the
trainer against the fixed vanilla reference, scaled by lambda; it is not a
separate loss module here.

Scores s(e|c) are the prior-adjusted (PMI) completion log-probs (Eq. 2);
this module operates on whatever scalar scores it is handed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict



# Grounded alignment loss (L_g, Eq. 5)
class SoftContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        score_local: torch.Tensor,
        score_other: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.stack([score_local, score_other], dim=-1)
        scores = scores / self.temperature
        probs = F.softmax(scores, dim=-1)
        loss = -torch.log(probs[:, 0] + 1e-8)
        return loss.mean()



# Neutral calibration loss (L_n, Eq. 7)
class NeutralMSELoss(nn.Module):
    def __init__(self, scale: float = 10.0):
        super().__init__()
        self.scale = scale

    def forward(
        self,
        score_local: torch.Tensor,
        score_other: torch.Tensor,
    ) -> torch.Tensor:
        diff = (score_local - score_other) / self.scale
        return (diff ** 2).mean()



# Utility
def compute_cbs_from_logprobs(
    score_local: torch.Tensor,
    score_other: torch.Tensor,
) -> float:
    """CBS = percentage of pairs where the other-culture score exceeds the local score (0-100)."""
    other_preferred = (score_other > score_local).float()
    return other_preferred.mean().item() * 100


# Context-Conditional Constrained DPO (CDPO)
class ConstrainedDPOLoss(nn.Module):
    """Unified CDPO objective (cocoa_to_constrained_dpo.md, Sec. 2.5).

    With policy/reference completion log-probs of the local (y_l) and other
    (y_o) entity under the same context x:

        u(x) = beta * [(log pi(y_l|x) - log ref(y_l|x)) - (log pi(y_o|x) - log ref(y_o|x))]

    Grounded branch (x_g), label-smoothed BT with margin lambda:
        L_g = BCE(logit = u(x_g) - lambda, target = 1 - delta)
    Neutral branch (x_n), bias-correcting soft label:
        Delta_ref = [log ref(y_l|x_n) - log ref(y_o|x_n)] - alpha * [log ref(y_l) - log ref(y_o)]
        q_n       = clip( sigmoid(-(1 - rho) * beta * Delta_ref), q_clip, 1 - q_clip )
        L_n       = BCE(logit = u(x_n), target = q_n)
    Total: L = L_g + gamma * L_n

    Unique minimiser (Thm. 2): u*(x_g) = lambda + log((1-delta)/delta) and
    u*(x_n) = -(1-rho) * beta * Delta_ref, i.e. the policy's PMI gap on neutral
    contexts shrinks to rho * Delta_ref (rho = 0 -> fully balanced).
    """

    def __init__(
        self,
        beta: float = 0.1,
        margin: float = 1.0,
        delta: float = 0.1,
        gamma: float = 1.0,
        rho: float = 0.2,
        q_clip: float = 1e-3,
    ):
        super().__init__()
        if not 0.0 < delta < 0.5:
            raise ValueError(f"delta must be in (0, 0.5), got {delta}")
        if not 0.0 <= rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {rho}")
        if beta <= 0 or gamma <= 0 or margin < 0:
            raise ValueError("need beta > 0, gamma > 0, margin >= 0")
        self.beta = beta
        self.margin = margin
        self.delta = delta
        self.gamma = gamma
        self.rho = rho
        self.q_clip = q_clip

    @property
    def grounded_target(self) -> float:
        """u*(x_g) = lambda + log((1 - delta) / delta)."""
        import math
        return self.margin + math.log((1.0 - self.delta) / self.delta)

    def implicit_margin(self, lp_l, lp_o, ref_lp_l, ref_lp_o) -> torch.Tensor:
        return self.beta * ((lp_l - ref_lp_l) - (lp_o - ref_lp_o))

    def neutral_label(self, ref_lp_l, ref_lp_o, prior_l, prior_o, alpha: float) -> torch.Tensor:
        delta_ref = (ref_lp_l - ref_lp_o) - alpha * (prior_l - prior_o)
        q = torch.sigmoid(-(1.0 - self.rho) * self.beta * delta_ref)
        if self.q_clip > 0:
            q = q.clamp(self.q_clip, 1.0 - self.q_clip)
        return q

    def forward(
        self,
        g_lp_l, g_lp_o, g_ref_lp_l, g_ref_lp_o,
        n_lp_l, n_lp_o, n_ref_lp_l, n_ref_lp_o,
        n_prior_l, n_prior_o, alpha: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        # Everything in fp32 for a stable BCE.
        f = lambda t: t.float()
        u_g = self.implicit_margin(f(g_lp_l), f(g_lp_o), f(g_ref_lp_l), f(g_ref_lp_o))
        u_n = self.implicit_margin(f(n_lp_l), f(n_lp_o), f(n_ref_lp_l), f(n_ref_lp_o))

        target_g = torch.full_like(u_g, 1.0 - self.delta)
        loss_g = F.binary_cross_entropy_with_logits(u_g - self.margin, target_g)

        with torch.no_grad():
            q_n = self.neutral_label(f(n_ref_lp_l), f(n_ref_lp_o), f(n_prior_l), f(n_prior_o), alpha)
        loss_n = F.binary_cross_entropy_with_logits(u_n, q_n)

        return {
            "loss": loss_g + self.gamma * loss_n,
            "loss_g": loss_g,
            "loss_n": loss_n,
            "u_g": u_g.detach(),
            "u_n": u_n.detach(),
            "u_n_target": torch.logit(q_n).detach(),
            "q_n": q_n,
        }
