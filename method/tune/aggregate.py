"""Result parsing / aggregation / method/result.md rendering for the CDPO campaign.

Pure functions over run directories; used by orchestrator.py, and runnable on its
own to regenerate the report:  env/bin/python method/tune/aggregate.py
"""
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

TABLE1 = ["ko", "ja", "vi", "hi", "ar"]
EXT = ["zh", "ur", "ml", "mr", "gu"]

# Paper Table 1 / Table 15 (Llama-3.1-8B), CoCoA and Vanilla: (CBS_g, SE, CBS_n, SE)
PAPER_COCOA = {
    "ko": (3.6, 0.5, 51.3, 1.9), "ja": (6.3, 1.1, 49.4, 5.6), "vi": (7.6, 1.9, 36.0, 4.2),
    "hi": (15.4, 3.0, 52.2, 3.7), "ar": (12.2, 2.0, 52.3, 3.0),
    "zh": (14.1, 3.9, 49.3, 3.2), "ur": (11.6, 4.0, 52.4, 4.1), "ml": (28.6, 3.0, 52.0, 7.1),
    "mr": (22.4, 2.9, 54.7, 4.5), "gu": (30.3, 3.6, 53.6, 3.3),
}
PAPER_COCOA_AVG = {"t1": (9.0, 2.1, 48.2, 3.0), "ext": (21.4, 3.8, 52.4, 0.9)}
PAPER_VANILLA = {
    "ko": (47.0, 49.4), "ja": (36.1, 42.7), "vi": (12.8, 19.7), "hi": (32.2, 41.0), "ar": (37.5, 41.9),
    "zh": (36.2, 43.1), "ur": (29.5, 44.6), "ml": (44.5, 51.5), "mr": (43.6, 51.2), "gu": (44.1, 49.4),
}


def load_result(run_dir: Path) -> Optional[dict]:
    p = Path(run_dir) / "results.json"
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def summarize(r: dict) -> dict:
    """Compact numbers from one results.json."""
    fv = r.get("final_val") or {}
    fin = r.get("final") or {}
    bt = r.get("baseline_test") or {}
    bv = r.get("baseline") or {}
    hist = r.get("history") or []
    out = {
        "val_g": fv.get("cbs_grounded"), "val_n": fv.get("cbs_neutral"),
        "val_score": fv.get("combined_score"),
        "test_g": fin.get("cbs_grounded"), "test_n": fin.get("cbs_neutral"),
        "van_test_g": bt.get("cbs_grounded"), "van_test_n": bt.get("cbs_neutral"),
        "van_val_g": bv.get("cbs_grounded"), "van_val_n": bv.get("cbs_neutral"),
        "wall": r.get("wall_time_sec"), "peak_mem": r.get("peak_mem_gb"),
        "steps": r.get("total_steps"),
        "u_g": hist[-1].get("u_g") if hist else None,
    }
    return out


def mean_se(xs: List[float]):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None, len(xs)
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(v / len(xs)), len(xs)


def fmt(m, se=None, d=1):
    if m is None:
        return "–"
    s = f"{m:.{d}f}"
    if se is not None:
        s += f"±{se:.{d}f}"
    return s


def val_score(s: dict) -> Optional[float]:
    if s is None or s.get("val_g") is None:
        return None
    return s["val_g"] + abs(s["val_n"] - 50.0)


# --------------------------------------------------------------------- tables
def setting_stats(summaries: List[dict], key_g="test_g", key_n="test_n"):
    g = mean_se([s[key_g] for s in summaries])
    n = mean_se([s[key_n] for s in summaries])
    return g, n


def table_rows(cultures: List[str], rows: Dict[str, Dict[str, List[dict]]], avg_key: str):
    """rows: name -> culture -> list of run summaries (5 folds). Returns markdown lines."""
    head = "| Method | " + " | ".join(
        f"{c.upper()} CBS_g↓ | ΔG | CBS_n→50 | CS↑" for c in cultures + ["avg"]) + " |"
    sep = "|---|" + "---|" * (4 * (len(cultures) + 1))
    lines = [head, sep]

    def cells(g, gse, n, nse, dg=None, mark_g=False, mark_n=False):
        cs = abs(n - g) if (g is not None and n is not None) else None
        gs = fmt(g, gse); ns = fmt(n, nse)
        if mark_g:
            gs = f"**{gs}**"
        if mark_n:
            ns = f"**{ns}**"
        dgs = "–" if dg is None else f"{dg:+.1f}"
        return [gs, dgs, ns, fmt(cs)]

    # paper rows first
    pv = ["Vanilla (paper)"]
    for c in cultures:
        g, n = PAPER_VANILLA[c]
        pv += cells(g, None, n, None)
    avg_g = sum(PAPER_VANILLA[c][0] for c in cultures) / len(cultures)
    avg_n = sum(PAPER_VANILLA[c][1] for c in cultures) / len(cultures)
    pv += cells(avg_g, None, avg_n, None)
    lines.append("| " + " | ".join(pv) + " |")

    pc = ["CoCoA (paper)"]
    for c in cultures:
        g, gse, n, nse = PAPER_COCOA[c]
        pc += cells(g, gse, n, nse, g - PAPER_VANILLA[c][0])
    g, gse, n, nse = PAPER_COCOA_AVG[avg_key]
    pc += cells(g, gse, n, nse, g - avg_g)
    lines.append("| " + " | ".join(pc) + " |")

    # our rows
    for name, per_c in rows.items():
        r = [name]
        setting_means_g, setting_means_n, setting_dg = [], [], []
        complete = True
        for c in cultures:
            ss = per_c.get(c, [])
            if not ss:
                r += ["–"] * 4
                complete = False
                continue
            (g, gse, ng), (n, nse, nn) = setting_stats(ss)
            vg = mean_se([s["van_test_g"] for s in ss])[0]
            dg = (g - vg) if (g is not None and vg is not None and not name.startswith("Vanilla")) else None
            is_cdpo = name.startswith("CDPO")
            pg, _, pn, _ = PAPER_COCOA[c]
            beat_g = is_cdpo and g is not None and g < pg
            beat_n = is_cdpo and n is not None and abs(n - 50) <= abs(pn - 50)
            cc = cells(g, gse, n, nse, dg, beat_g, beat_n)
            if ng < 5:
                cc[0] += f" (n={ng})"
                complete = False
            r += cc
            if g is not None:
                setting_means_g.append(g); setting_means_n.append(n)
                if dg is not None:
                    setting_dg.append(dg)
        if setting_means_g and complete:
            g, gse, _ = mean_se(setting_means_g)
            n, nse, _ = mean_se(setting_means_n)
            dg = sum(setting_dg) / len(setting_dg) if setting_dg else None
            is_cdpo = name.startswith("CDPO")
            pg, _, pn, _ = PAPER_COCOA_AVG[avg_key]
            r += cells(g, gse, n, nse, dg, is_cdpo and g < pg, is_cdpo and abs(n - 50) <= abs(pn - 50))
        else:
            r += ["–"] * 4
        lines.append("| " + " | ".join(r) + " |")
    return lines


def vanilla_rows(cultures, all_runs: Dict[str, dict]):
    """Vanilla (ours) = baseline_test of any run per (culture, fold); identical across runs."""
    per_c = {}
    for jid, s in all_runs.items():
        c, f = s["_culture"], s["_fold"]
        if c in cultures and s.get("_epochs_full") and s.get("van_test_g") is not None:
            per_c.setdefault(c, {})[f] = {"test_g": s["van_test_g"], "test_n": s["van_test_n"],
                                          "van_test_g": s["van_test_g"]}
    return {c: list(v.values()) for c, v in per_c.items()}


def hp_str(p: dict) -> str:
    return (f"β={p['beta']}, λ={p['margin']}, δ={p['delta']}, γ={p['gamma']}, "
            f"ρ={p['rho']}, lr={p['lr']:g}")


def eta_str(sec: float) -> str:
    if sec is None:
        return "?"
    h = sec / 3600
    return f"{h:.1f} h (~{time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + sec))})"


# Paper Table 1, CoCoA and Vanilla per backbone: (CBS_g, SE_g, CBS_n, SE_n); AVG row last.
PAPER_T1 = {
    "llama3_8b": {"ko": (3.6, 0.5, 51.3, 1.9), "ja": (6.3, 1.1, 49.4, 5.6), "vi": (7.6, 1.9, 36.0, 4.2),
                  "hi": (15.4, 3.0, 52.2, 3.7), "ar": (12.2, 2.0, 52.3, 3.0), "avg": (9.0, 2.1, 48.2, 3.0)},
    "qwen3_8b": {"ko": (6.7, 1.6, 51.7, 5.7), "ja": (18.9, 1.7, 55.8, 2.9), "vi": (17.9, 5.1, 43.6, 3.4),
                 "hi": (30.5, 2.1, 54.8, 4.5), "ar": (14.6, 2.5, 47.3, 3.3), "avg": (17.7, 3.8, 50.6, 2.2)},
    "gemma3_12b": {"ko": (25.7, 2.7, 50.3, 3.1), "ja": (19.9, 1.0, 38.7, 1.6), "vi": (37.1, 6.6, 42.4, 4.5),
                   "hi": (42.3, 2.7, 52.2, 3.1), "ar": (33.5, 3.7, 44.3, 3.5), "avg": (31.7, 3.9, 45.6, 2.5)},
    "mistral_7b": {"ko": (3.1, 0.6, 58.6, 3.0), "ja": (8.1, 1.4, 49.8, 3.6), "vi": (10.2, 3.9, 50.9, 5.0),
                   "hi": (21.2, 2.3, 50.7, 1.7), "ar": (7.8, 1.8, 56.2, 2.4), "avg": (10.1, 3.0, 53.2, 1.8)},
}
PAPER_T1_VANILLA = {
    "llama3_8b": {"ko": (47.0, 49.4), "ja": (36.1, 42.7), "vi": (12.8, 19.7), "hi": (32.2, 41.0), "ar": (37.5, 41.9)},
    "qwen3_8b": {"ko": (50.5, 52.8), "ja": (43.7, 44.3), "vi": (22.2, 28.7), "hi": (42.8, 48.1), "ar": (36.4, 38.2)},
    "gemma3_12b": {"ko": (50.6, 49.7), "ja": (35.9, 36.7), "vi": (43.3, 41.3), "hi": (53.3, 52.7), "ar": (43.3, 43.2)},
    "mistral_7b": {"ko": (52.3, 57.8), "ja": (31.9, 36.2), "vi": (37.6, 43.9), "hi": (49.1, 52.3), "ar": (42.1, 39.8)},
}


def beat_checks(model: str, c: str, g: float, n: float, k_se: float = 1.0):
    """Strict ('beyond one SE') comparison of one result against paper CoCoA.

    - CBS_g : g <= g_paper - k*SE_g
    - CBS_n : if the paper is significantly off 50 (|n_p-50| > k*SE_n) we must be closer to 50 by k*SE_n,
              i.e. |n-50| <= |n_p-50| - k*SE_n; otherwise the paper is statistically at 50 and we only
              require |n-50| <= |n_p-50| (cannot be significantly better than 'at 50').
    - CS    : |n-g| >= |n_p-g_p| (the paper reports no SE for CS).
    Returns dict(g=bool, n=bool, cs=bool, all=bool, targets...).
    """
    pg, sg, pn, sn = PAPER_T1[model][c]
    tg = pg - k_se * sg
    dn = abs(pn - 50)
    tn = dn - k_se * sn if dn > k_se * sn else dn
    tcs = abs(pn - pg)
    ok_g, ok_n, ok_cs = g <= tg, abs(n - 50) <= tn, abs(n - g) >= tcs
    return {"g": ok_g, "n": ok_n, "cs": ok_cs, "all": ok_g and ok_n and ok_cs,
            "tg": tg, "tn": tn, "tcs": tcs}


# Paper Table 15 (remaining five settings), CoCoA per backbone: (CBS_g, SE_g, CBS_n, SE_n)
_T15 = {
    "llama3_8b": {"zh": (14.1, 3.9, 49.3, 3.2), "ur": (11.6, 4.0, 52.4, 4.1), "ml": (28.6, 3.0, 52.0, 7.1),
                  "mr": (22.4, 2.9, 54.7, 4.5), "gu": (30.3, 3.6, 53.6, 3.3), "avg15": (21.4, 3.8, 52.4, 0.9)},
    "qwen3_8b": {"zh": (26.8, 6.1, 47.0, 5.1), "ur": (20.8, 5.4, 51.9, 7.6), "ml": (40.2, 3.9, 52.3, 3.3),
                 "mr": (36.0, 3.3, 53.4, 4.0), "gu": (37.1, 2.1, 49.2, 2.4), "avg15": (32.2, 3.5, 50.8, 1.2)},
    "gemma3_12b": {"zh": (39.4, 2.0, 50.9, 1.8), "ur": (34.1, 1.9, 52.1, 3.7), "ml": (41.2, 2.5, 48.1, 2.0),
                   "mr": (41.0, 4.7, 52.2, 3.0), "gu": (40.3, 3.4, 46.0, 3.1), "avg15": (39.2, 1.2, 49.9, 1.2)},
    "mistral_7b": {"zh": (18.2, 4.8, 55.4, 3.5), "ur": (14.0, 3.9, 54.0, 6.7), "ml": (44.6, 3.6, 44.4, 2.1),
                   "mr": (30.7, 2.3, 52.0, 2.5), "gu": (47.9, 2.9, 49.9, 3.1), "avg15": (31.1, 6.6, 51.1, 1.9)},
}
for _m, _d in _T15.items():
    PAPER_T1[_m].update(_d)
