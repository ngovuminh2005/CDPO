"""Self-coordination: propose the next configurations of one cell from its own history.

Search space (delta and lr stay fixed at the paper's Table 4 values):
    beta in BETAS, lambda (margin) in MARGINS, gamma in GAMMAS, rho in RHOS (rho must stay in [0, 1]).

Per round and unsatisfied cell, `propose` returns up to `k` new configurations:
  * cell without any run  -> transfer: best configs of the same setting on the other backbones, then the
    backbone's own best configs on the other settings of the table, then generic defaults;
  * otherwise             -> surrogate-guided local search:
      1. candidates = grid neighbours (1-2 steps along one axis, 1 step along two axes) of the cell's top runs,
         minus every config already run / failed twice;
      2. a local-linear kernel regression on the cell's runs (inputs: log beta, log lambda, log gamma, rho, scaled
         to [0, 1]) predicts test CBS_g and CBS_n of each candidate, and its uncertainty (little nearby data);
      3. value = sum of the three margins to the paper thresholds in paper-SE units, each capped at +1 (no reward
         for overshooting a condition that is already met), so the search spends its tries on the missing ones;
      4. acquisition = predicted value + KAPPA * uncertainty; the k picks are greedy with a distance penalty, so
         one round explores several directions instead of four copies of the same move; at most one pick per
         round changes beta (never on cells with < BETA_MIN_RUNS runs).
"""
import math

import numpy as np

from . import core as C

BETAS = [0.02, 0.05, 0.1, 0.2]
MARGINS = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10]
GAMMAS = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]
RHOS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
AXES = [("beta", BETAS, True), ("margin", MARGINS, True), ("gamma", GAMMAS, True), ("rho", RHOS, False)]
DEFAULTS = [dict(beta=0.1, margin=3, gamma=2, rho=0.0), dict(beta=0.1, margin=1, gamma=1, rho=0.0),
            dict(beta=0.1, margin=3, gamma=6, rho=0.0), dict(beta=0.1, margin=5, gamma=4, rho=0.3)]
BANDWIDTH, RIDGE, KAPPA, DIVERSITY, TOP = 0.18, 0.5, 0.5, 0.12, 4
BETA_MIN_RUNS = 8          # beta was never a useful lever (Mistral/Qwen rounds): only move it on well-explored cells


def prior_slopes(n_ref):
    """Heuristic d(CBS_g, CBS_n)/dz per axis (z in [0, 1]), learned from the 2026-12 rounds; the regression shrinks
    its slopes towards these instead of towards 0, so cells with few runs still move in sensible directions:
      lambda up -> g down a little, n up;  gamma up -> g up, n towards 50 (neutral weight);
      rho up    -> n down (keeps more of the reference gap);  beta -> no known effect."""
    toward50 = 4.0 if n_ref < 50 else -4.0
    return np.array([[0.0, 0.0], [-2.0, 3.0], [3.0, toward50], [1.0, -8.0]])


def _z(p):
    """Config -> point in [0, 1]^4 (log scale for beta / lambda / gamma)."""
    out = []
    for name, grid, log in AXES:
        lo, hi, v = grid[0], grid[-1], float(p[name])
        v = max(v, lo / 2) if log else v                     # old runs may have lambda = 0
        out.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo))
    return np.array(out)


def _key(p):
    return tuple(round(float(p[a]), 6) for a, _, _ in AXES)


def _snap(p):
    """Nearest grid value on every axis (runs from earlier campaigns may sit between grid points)."""
    return {a: min(grid, key=lambda g: abs(g - float(p[a]))) for a, grid, _ in AXES}


def _neighbours(p, move_beta=True):
    base = _snap(p)
    idx = {a: grid.index(base[a]) for a, grid, _ in AXES}
    out = []
    for a, grid, _ in AXES:                                    # one axis, 1 or 2 steps
        if a == "beta" and not move_beta:
            continue
        for d in (-2, -1, 1, 2):
            j = idx[a] + d
            if 0 <= j < len(grid):
                out.append({**base, a: grid[j]})
    for i, (a, ga, _) in enumerate(AXES):                      # two axes, 1 step each
        for b, gb, _ in AXES[i + 1:]:
            if "beta" in (a, b) and not move_beta:
                continue
            for da in (-1, 1):
                for db in (-1, 1):
                    ja, jb = idx[a] + da, idx[b] + db
                    if 0 <= ja < len(ga) and 0 <= jb < len(gb):
                        out.append({**base, a: ga[ja], b: gb[jb]})
    return out


def _predict(X, Y, x, S):
    """Local-linear kernel regression, slopes shrunk towards the prior S (4 x 2).
    Returns (prediction, uncertainty in [0, 1])."""
    d2 = ((X - x) ** 2).sum(1)
    w = np.exp(-d2 / (2 * BANDWIDTH ** 2))
    sw = w.sum()
    unc = 1.0 / (1.0 + sw)
    if sw < 1e-6:
        return Y.mean(0), 1.0
    D = np.hstack([np.ones((len(X), 1)), X - x])
    W = np.diag(w)
    reg = RIDGE * np.eye(D.shape[1])
    reg[0, 0] = 0.0
    try:
        prior = np.vstack([np.zeros((1, 2)), S])
        beta = np.linalg.solve(D.T @ W @ D + reg, D.T @ W @ Y + reg @ prior)
        pred = beta[0]
    except np.linalg.LinAlgError:
        pred = (w[:, None] * Y).sum(0) / sw
    return np.clip(pred, 0.0, 100.0), unc


def _value(model, c, g, n):
    s = C.score(model, c, g, n)
    return sum(min(m, 1.0) for m in s["margins"])


def propose(model, c, k=4, exclude=()):
    """Up to k new configs for (model, culture). `exclude` = keys of configs that must not be proposed."""
    runs = C.cell_runs(model, c)
    tried = {_key(r) for r in runs} | set(exclude)
    if not runs:
        return _transfer(model, c, k, tried)
    X = np.array([_z(r) for r in runs])
    Y = np.array([[r["g"], r["n"]] for r in runs])
    top = sorted(runs, key=lambda r: (r["nok"], r["slack"]), reverse=True)[:TOP]
    S = prior_slopes(top[0]["n"])
    cands, seen = [], set(tried)
    for r in top:
        for p in _neighbours(r, move_beta=len(runs) >= BETA_MIN_RUNS):
            if _key(p) not in seen:
                seen.add(_key(p))
                cands.append(p)
    scored = []
    for p in cands:
        z = _z(p)
        (g, n), unc = _predict(X, Y, z, S)
        scored.append({"p": p, "z": z, "acq": _value(model, c, g, n) + KAPPA * unc,
                       "note": f"pred g/n {g:.1f}/{n:.1f} unc {unc:.2f}"})
    picks, b0 = [], float(top[0]["beta"])
    while scored and len(picks) < k:
        if any(q["p"]["beta"] != b0 for q in picks):          # at most one beta move per cell and round
            scored = [s for s in scored if s["p"]["beta"] == b0]
            if not scored:
                break
        for s in scored:
            pen = sum(math.exp(-((s["z"] - q["z"]) ** 2).sum() / (2 * DIVERSITY ** 2)) for q in picks)
            s["adj"] = s["acq"] - 1.5 * pen
        s = max(scored, key=lambda s: s["adj"])
        scored.remove(s)
        picks.append(s)
    return [(s["p"], s["note"]) for s in picks]


def _transfer(model, c, k, tried):
    pool = []
    for other in C.MODELS:                                   # same setting, other backbones
        if other != model:
            pool += [(r, f"from {other} {c}") for r in sorted(C.cell_runs(other, c),
                                                              key=lambda r: (r["nok"], r["slack"]), reverse=True)[:2]]
    table = next(t for t, cs in C.TABLES.items() if c in cs)
    for c2 in C.TABLES[table]:                               # same backbone, other settings of the table
        if c2 != c:
            b = C.best(C.cell_runs(model, c2))
            if b:
                pool.append((b, f"from {model} {c2}"))
    pool += [(p, "default") for p in DEFAULTS]
    out, seen = [], set(tried)
    for r, why in pool:
        p = {a: float(r[a]) for a, _, _ in AXES}
        if _key(p) not in seen:
            seen.add(_key(p))
            out.append((p, why))
        if len(out) == k:
            break
    return out
