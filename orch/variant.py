"""Run one variant (backbone x table) in rounds until every cell is satisfied, the budget is used, or the
planner has nothing new to try.

Round: 4 new configs per unsatisfied cell (planner.propose), interleaved across cells; a cell that becomes
satisfied mid-round skips its remaining jobs. Budget: BUDGET_H GPU hours per variant (wall time of the jobs this
orchestrator ran for the variant, kept in orch/state.json, so a restart continues where it stopped).
"""
import json
import time

from . import core as C
from . import planner as P

TRIES_PER_ROUND = 4
def plan_round(model, table, state):
    cells = [c for c in C.TABLES[table] if not C.satisfied(model, c)]
    failed = {P._key(json.loads(k)) for k, n in state["fails"].items() if n >= 2}
    per_cell = {c: P.propose(model, c, TRIES_PER_ROUND, exclude=failed) for c in cells}
    jobs = []
    for i in range(TRIES_PER_ROUND):                     # interleave: c1 c2 c3 ... c1 c2 c3 ...
        for c in cells:
            if i < len(per_cell[c]):
                p, why = per_cell[c][i]
                jobs.append((c, p, why))
    return jobs, cells


def run_variant(model, table, plan, dry=False):
    """Returns the final status string of the variant."""
    state = C.load_state()
    v = C.variant_state(state, model, table)
    if v["status"] in ("done", "budget", "exhausted"):
        return v["status"]
    budget = C.BUDGET_H * 60
    while True:
        if all(C.satisfied(model, c) for c in C.TABLES[table]):
            status = "done"
            break
        if v["used_min"] >= budget:
            status = "budget"
            break
        jobs, cells = plan_round(model, table, state)
        if dry:
            print(f"\n{model} {table}: unsatisfied {cells}; next round ({len(jobs)} jobs):")
            for c, p, why in jobs:
                print(f"  {c}  b{p['beta']:g} λ{p['margin']:g} γ{p['gamma']:g} ρ{p['rho']:g}   {why}")
            return "dry"
        if not jobs:
            status = "exhausted"
            break
        v["rounds"] += 1
        v["status"] = "running"
        C.save_state(state)
        C.event(f"ROUND {model} {table} #{v['rounds']}: {len(jobs)} jobs for {cells}")
        for c, p, why in jobs:
            if C.STOP.exists():
                C.event("STOP file -> exit")
                raise SystemExit(0)
            if C.satisfied(model, c):
                continue
            avg = v["used_min"] / v["jobs"] if v["jobs"] else 25.0
            if v["used_min"] + 0.5 * avg >= budget:
                break
            while not C.disk_ok():
                C.event("free disk < 2 GB -> waiting 10 min")
                time.sleep(600)
            jid = C.job_id(model, c, p)
            if (C.RUNS / jid / "results.json").exists():
                continue
            C.write_report(plan, current=f"{jid}  ({why})")
            ok, wall = C.run_job(model, c, p, why)
            state = C.load_state()
            v = C.variant_state(state, model, table)
            v["used_min"] += wall
            v["jobs"] += 1
            if not ok:
                key = json.dumps(P._key(p))
                state["fails"][key] = state["fails"].get(key, 0) + 1
            C.save_state(state)
            C.write_report(plan)
            if not ok:
                time.sleep(30)
    v["status"] = status
    C.save_state(state)
    C.event(f"VARIANT {model} {table} -> {status} ({v['used_min'] / 60:.1f} h, {v['rounds']} rounds)")
    C.write_report(plan)
    return status


def main(model, table):
    """Entry point of the per-variant scripts in orch/settings/."""
    import argparse
    ap = argparse.ArgumentParser(description=f"CDPO orchestrator for {model} {table}")
    ap.add_argument("--dry", action="store_true", help="print the next round and exit")
    a = ap.parse_args()
    plan = [(model, table)]
    if a.dry:
        run_variant(model, table, plan, dry=True)
        return
    with C.GpuLock():
        run_variant(model, table, plan)
