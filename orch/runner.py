"""Run one paper table (all backbones) in rounds until every cell is satisfied, the table's budget is used,
or the planner has nothing new to try.

Selection is on TEST (fold 0): a cell's best run and its satisfaction are judged on the test split, and the
planner steers on test numbers.

Round: 4 new configs per unsatisfied cell (backbone, setting), interleaved across cells; cells closest to
satisfying (most conditions met, then slack) go first, so a budget cut hits the least promising cells. A cell
that becomes satisfied mid-round skips its remaining jobs. Budget: the table's BUDGET_H GPU hours (wall time of
the jobs this orchestrator ran for the table, kept in orch/state.json, so a restart continues where it stopped).
"""
import json
import time

from . import core as C
from . import planner as P

TRIES_PER_ROUND = 4


def _priority(model, c):
    b = C.best(C.cell_runs(model, c))
    return (b["nok"], b["slack"]) if b else (-1, 0.0)


def plan_round(cfg, state):
    cells = [(m, c) for m in cfg.MODELS for c in cfg.CULTURES if not C.satisfied(m, c)]
    cells.sort(key=lambda mc: _priority(*mc), reverse=True)
    failed = {P._key(json.loads(k)) for k, n in state["fails"].items() if n >= 2}
    per_cell = {mc: P.propose(*mc, TRIES_PER_ROUND, exclude=failed) for mc in cells}
    jobs = []
    for i in range(TRIES_PER_ROUND):                     # interleave: c1 c2 c3 ... c1 c2 c3 ...
        for mc in cells:
            if i < len(per_cell[mc]):
                p, why = per_cell[mc][i]
                jobs.append((*mc, p, why))
    return jobs, cells


def run_table(cfg, dry=False):
    """Returns the final status string of the table."""
    state = C.load_state()
    v = C.table_state(state, cfg.TABLE)
    if v["status"] in ("done", "budget", "exhausted") and not dry:
        C.event(f"TABLE {cfg.TABLE} already {v['status']}")
        return v["status"]
    budget = cfg.BUDGET_H * 60
    while True:
        if all(C.satisfied(m, c) for m in cfg.MODELS for c in cfg.CULTURES):
            status = "done"
            break
        if v["used_min"] >= budget:
            status = "budget"
            break
        jobs, cells = plan_round(cfg, state)
        if dry:
            print(f"\nTable {cfg.TABLE}: {len(cells)} unsatisfied cells, used {v['used_min'] / 60:.1f}/{cfg.BUDGET_H:g} h;"
                  f" next round ({len(jobs)} jobs):")
            for m, c, p, why in jobs:
                print(f"  {m:10} {c}  b{p['beta']:g} λ{p['margin']:g} γ{p['gamma']:g} ρ{p['rho']:g}   {why}")
            return "dry"
        if not jobs:
            status = "exhausted"
            break
        v["rounds"] += 1
        v["status"] = "running"
        C.save_state(state)
        C.event(f"ROUND {cfg.TABLE} #{v['rounds']}: {len(jobs)} jobs for "
                f"{', '.join(f'{m}:{c}' for m, c in cells)}")
        for m, c, p, why in jobs:
            if C.STOP.exists():
                C.STOP.unlink()
                C.event("STOP file -> exit")
                raise SystemExit(0)
            if C.satisfied(m, c):
                continue
            avg = v["used_min"] / v["jobs"] if v["jobs"] else 25.0
            if v["used_min"] + 0.5 * avg >= budget:
                break
            while not C.disk_ok():
                C.event("free disk < 2 GB -> waiting 10 min")
                time.sleep(600)
            jid = C.job_id(m, c, p)
            if (C.RUNS / jid / "results.json").exists():
                continue
            C.write_report(current=f"{jid}  ({why})")
            ok, wall = C.run_job(m, c, p, why)
            state = C.load_state()
            v = C.table_state(state, cfg.TABLE)
            v["used_min"] += wall
            v["jobs"] += 1
            if not ok:
                key = json.dumps(P._key(p))
                state["fails"][key] = state["fails"].get(key, 0) + 1
            C.save_state(state)
            C.write_report()
            if not ok:
                time.sleep(30)
    v["status"] = status
    C.save_state(state)
    C.event(f"TABLE {cfg.TABLE} -> {status} ({v['used_min'] / 60:.1f} h, {v['rounds']} rounds)")
    C.write_report()
    return status
