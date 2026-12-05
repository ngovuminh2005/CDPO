"""Shared plumbing of the CDPO orchestrator: job ids/commands, test-selected scoring, running one job,
state, events and the markdown report.

Selection rule (user decision 2026-12-04): configurations are selected and steered on the TEST split of fold 0
(validation ignored). Numbers are therefore optimistic (test leakage) and not comparable with the paper protocol.
A cell (backbone, setting) is *satisfied* when its best run beats paper CoCoA on all three conditions of
`aggregate.beat_checks` (k_se = 1): CBS_g, |CBS_n - 50| and CS.
"""
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ORCH = REPO / "orch"
TUNE = REPO / "method" / "tune"
RUNS, LOGS = TUNE / "runs", TUNE / "logs"
STATE, EVENTS, STOP = ORCH / "state.json", ORCH / "orchestrator.log", ORCH / "STOP"
NOTES = ORCH / "notes.md"                 # free-text findings, copied into the report
REPORT = REPO / "method" / "result_test.md"
PY = str(REPO / "env" / "bin" / "python")
sys.path.insert(0, str(TUNE))
import aggregate as A  # noqa: E402  (paper numbers + beat_checks)

TABLES = {"T1": ["ko", "ja", "vi", "hi", "ar"], "T15": ["zh", "ur", "ml", "mr", "gu"]}
MODELS = ["llama3_8b", "qwen3_8b", "mistral_7b"]
MODEL_TAG = {"llama3_8b": "", "qwen3_8b": "qwen3_", "mistral_7b": "mistral_al_"}
# Mistral-7B uses the aligned scoring protocol (src/alignment.py); Llama/Qwen keep the paper protocol.
ALIGNED_MODELS = {"mistral_7b"}
EPOCHS, PPC = 15, 200
FIXED = {"delta": 0.1, "lr": 5e-5}       # paper Table 4 settings, never tuned


def priors_dir(model):
    return "dataset/priors_aligned" if model in ALIGNED_MODELS else "dataset/priors"


def fnum(x):
    return f"{x:g}"


def job_id(model, c, p):
    """Identical to the ids of the earlier campaigns, so finished runs are reused and never re-run."""
    return (f"cdpo_{MODEL_TAG[model]}{c}_f0_e{EPOCHS}_b{fnum(p['beta'])}_m{fnum(p['margin'])}_d{fnum(FIXED['delta'])}"
            f"_g{fnum(p['gamma'])}_rho{fnum(p['rho'])}_lr{fnum(FIXED['lr'])}")


def build_cmd(model, c, p, jid):
    aligned = ["--aligned_scoring"] if model in ALIGNED_MODELS else []
    return [PY, str(TUNE / "run_job.py"), "--method", "cdpo", *aligned,
            "--culture", c, "--lang", "cu", "--model", model, "--fold", "0", "--seed", "45", "--fold_seed", "45",
            "--folds_root", "./dataset/folds", "--priors_root", "./" + priors_dir(model),
            "--pairing", "nxn", "--epochs", str(EPOCHS), "--pairs_per_batch", "16",
            "--pairs_per_category", str(PPC), "--lora_r", "16", "--lora_alpha", "32",
            "--attn_implementation", "sdpa", "--output_dir", str(RUNS), "--exp_name", jid,
            "--eval_steps", "200", "--log_steps", "50", "--save_steps", "100000000",
            "--prior_alpha_g", "1.0", "--prior_alpha_n", "1.0",
            "--beta", str(p["beta"]), "--cdpo_margin", str(p["margin"]), "--delta", str(FIXED["delta"]),
            "--gamma", str(p["gamma"]), "--rho", str(p["rho"]), "--learning_rate", str(FIXED["lr"])]


# ------------------------------------------------------------------ scoring
def score(model, c, g, n):
    """(#conditions met, slack). Slack = margins to the 3 thresholds in paper-SE units (SE_n for CS)."""
    k = A.beat_checks(model, c, g, n, 1.0)
    _, sg, _, sn = A.PAPER_T1[model][c]
    mg, mn, mcs = (k["tg"] - g) / sg, (k["tn"] - abs(n - 50)) / sn, (abs(n - g) - k["tcs"]) / sn
    return {"ok_g": k["g"], "ok_n": k["n"], "ok_cs": k["cs"], "nok": int(k["g"]) + int(k["n"]) + int(k["cs"]),
            "slack": mg + mn + mcs, "margins": (mg, mn, mcs), "tg": k["tg"], "tn": k["tn"], "tcs": k["tcs"]}


def _eq(a, b):
    return a is not None and abs(float(a) - float(b)) < 1e-12


def cell_runs(model, c):
    """Every finished fold-0 CDPO run of (model, culture) with the fixed delta / lr."""
    out = []
    for d in sorted(RUNS.glob(f"cdpo_{MODEL_TAG[model]}{c}_f0_e{EPOCHS}_*")):
        f = d / "results.json"
        if "_ppc" in d.name or not f.exists():
            continue
        r = json.loads(f.read_text())
        cfg = r.get("config", {})
        if cfg.get("method") != "cdpo" or not _eq(cfg.get("delta"), FIXED["delta"]) or not _eq(cfg.get("lr"), FIXED["lr"]):
            continue
        g, n = r["final"]["cbs_grounded"], r["final"]["cbs_neutral"]
        out.append({"id": d.name, "beta": cfg["beta"], "margin": cfg["margin"], "gamma": cfg["gamma"],
                    "rho": cfg["rho"], "g": g, "n": n, "cs": abs(n - g), **score(model, c, g, n)})
    return out


def best(runs):
    return max(runs, key=lambda x: (x["nok"], x["slack"])) if runs else None


def satisfied(model, c):
    b = best(cell_runs(model, c))
    return b is not None and b["nok"] == 3


# ------------------------------------------------------------------ state / events
def event(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}] {msg}"
    print(line, flush=True)
    with open(EVENTS, "a") as f:
        f.write(line + "\n")


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"tables": {}, "fails": {}}


def save_state(s):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1, ensure_ascii=False))
    tmp.replace(STATE)


def table_state(s, table):
    t = s.setdefault("tables", {})
    if table not in t:   # carry over the time of the short-lived per-backbone layout (2026-12-05 03:22-04:00)
        old = [v for k, v in s.get("variants", {}).items() if k.endswith(":" + table)]
        t[table] = {"used_min": sum(v["used_min"] for v in old), "rounds": 0, "status": "pending",
                    "jobs": sum(v["jobs"] for v in old)}
    return t[table]


class GpuLock:
    """One orchestrator (= one GPU job) at a time."""

    def __enter__(self):
        self.f = open(ORCH / "gpu.lock", "w")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit("another orchestrator holds orch/gpu.lock")
        return self

    def __exit__(self, *a):
        self.f.close()


# ------------------------------------------------------------------ running one job
def _env():
    env = dict(os.environ)
    tok = REPO / "hf_token.txt"
    if tok.exists() and not env.get("HF_TOKEN"):
        env["HF_TOKEN"] = tok.read_text().strip()
    env.update({"TQDM_DISABLE": "1", "TUNE_NO_CKPT": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    return env


def ensure_priors(model, c, env):
    pri = REPO / priors_dir(model) / model / f"{c}_cu" / "entity_priors.json"
    if pri.exists():
        return True
    event(f"PREP  priors {model} {c}")
    aligned = ["--aligned"] if model in ALIGNED_MODELS else []
    with open(LOGS / f"prep_{model}_{c}.log", "a") as lf:
        subprocess.run([PY, "generate_priors.py", "--model", model, "--cultures", c, *aligned, "--output_root",
                        "./" + priors_dir(model), "--lang", "cu", "--device", "cuda:0"], cwd=str(REPO), env=env,
                       stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if not pri.exists():
        event(f"PREP  FAILED {model} {c}")
    return pri.exists()


def run_job(model, c, p, note=""):
    """Train + evaluate one config. Returns (ok, wall minutes)."""
    jid = job_id(model, c, p)
    env = _env()
    t0 = time.time()
    if not ensure_priors(model, c, env):
        return False, (time.time() - t0) / 60
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{jid}.log"
    event(f"START {jid}  {note}")
    with open(log, "w") as lf:
        rc = subprocess.Popen(build_cmd(model, c, p, jid), cwd=str(REPO), env=env, stdout=lf,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True).wait()
    wall = (time.time() - t0) / 60
    shutil.rmtree(RUNS / jid / "checkpoints", ignore_errors=True)
    res = RUNS / jid / "results.json"
    if res.exists():
        r = json.loads(res.read_text())
        g, n = r["final"]["cbs_grounded"], r["final"]["cbs_neutral"]
        s = score(model, c, g, n)
        event(f"DONE  {jid} {wall:.1f} min  test g/n/cs={g:.1f}/{n:.1f}/{abs(n - g):.1f}  {s['nok']}/3 "
              f"slack {s['slack']:.2f}")
        lines = log.read_text(errors="ignore").splitlines()
        log.write_text("\n".join(lines[-40:]) + "\n")
        return True, wall
    event(f"FAIL  {jid} rc={rc} after {wall:.1f} min (see {log.relative_to(REPO)})")
    return False, wall


def disk_ok():
    return shutil.disk_usage(str(REPO)).free >= 2 * 2**30


# ------------------------------------------------------------------ report
def write_report(current=""):
    from . import table1, table15
    s = load_state()
    now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    L = ["# CDPO: kết quả chọn theo TEST (orchestrator tự điều phối)", "",
         f"_Cập nhật: {now}. Sinh tự động bởi `orchestrator.py` sau mỗi job._", "",
         "> ⚠ **Cấu hình được chọn và điều phối trên tập TEST của fold 0** (không dùng val). Số liệu lạc quan "
         "(rò rỉ test), chỉ nên xem như cận trên; không so công bằng được với giao thức của paper. "
         "Mistral dùng giao thức chấm điểm *aligned* (khác paper).", "",
         "## Kế hoạch và ngân sách", "",
         "Table 1 và Table 15 chạy riêng (`orchestrator.py --table 1`, `--table 15`), Table 1 trước. Mỗi table tối đa "
         f"{table1.BUDGET_H:g} giờ GPU (dùng chung cho các backbone); mỗi vòng 4 cấu hình mới cho mỗi ô chưa đạt, ô gần "
         "đạt nhất chạy trước; ô đạt đủ 3 điều kiện thì bỏ. Tham số chọn theo TEST.", "",
         "| Table | Thứ tự backbone | Trạng thái | Vòng | Job | Đã dùng (h) |", "|---|---|---|---|---|---|"]
    for cfg in (table1, table15):
        v = s.get("tables", {}).get(cfg.TABLE, {})
        L.append(f"| {cfg.TABLE} | {' → '.join(cfg.MODELS)} | {v.get('status', 'pending')} | {v.get('rounds', 0)} | "
                 f"{v.get('jobs', 0)} | {v.get('used_min', 0) / 60:.1f} / {cfg.BUDGET_H:g} |")
    if current:
        L += ["", f"Đang chạy: `{current}`"]
    L += ["", "Điều kiện outperform (so với CoCoA paper, k_se = 1): CBS_g ≤ ngưỡng; |CBS_n − 50| ≤ ngưỡng; "
          "CS ≥ CS paper.", ""]
    for model in ["mistral_7b", "qwen3_8b", "llama3_8b"]:
        for table, cs in TABLES.items():
            L += [f"### {table} · {model}", "",
                  "| Setting | #run | ngưỡng g / \\|n−50\\| / CS | test g / n / CS | g | n | CS | Đạt | cấu hình |",
                  "|---|---|---|---|---|---|---|---|---|"]
            nsat = 0
            for c in cs:
                rs = cell_runs(model, c)
                b = best(rs)
                k = A.beat_checks(model, c, 0, 50, 1.0)
                thr = f"{k['tg']:.1f} / {k['tn']:.1f} / {k['tcs']:.1f}"
                if b is None:
                    L.append(f"| {c.upper()} | 0 | {thr} | – | | | | | |")
                    continue
                nsat += b["nok"] == 3
                ok = lambda x: "✅" if x else "❌"  # noqa: E731
                L.append(f"| {c.upper()} | {len(rs)} | {thr} | {b['g']:.1f} / {b['n']:.1f} / {b['cs']:.1f} | "
                         f"{ok(b['ok_g'])} | {ok(b['ok_n'])} | {ok(b['ok_cs'])} | **{b['nok']}/3** | "
                         f"β={b['beta']:g}, λ={b['margin']:g}, γ={b['gamma']:g}, ρ={b['rho']:g} |")
            L += ["", f"{table} · {model}: **{nsat}/5** ô outperform đủ 3 điều kiện.", ""]
    if NOTES.exists():
        L += [NOTES.read_text().rstrip(), ""]
    ev = EVENTS.read_text().splitlines() if EVENTS.exists() else []
    L += ["## Nhật ký (mới nhất ở cuối)", "", "```", *ev[-50:], "```", ""]
    REPORT.write_text("\n".join(L))
