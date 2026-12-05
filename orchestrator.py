#!/usr/bin/env python
"""CDPO orchestrator: the single entry point of the tuning campaign.

Plan (decided from the state on 2026-12-05): Table 1 first, then Table 15.
  Table 1 : Qwen3-8B (JA/VI/HI only miss CBS_n) -> Mistral-7B -> Llama-3.1-8B (already 5/5, skipped)
  Table 15: Llama-3.1-8B (has runs) -> Qwen3-8B -> Mistral-7B (no runs yet; configs transferred)
Each variant (backbone x table) gets at most orch.core.BUDGET_H GPU hours; it stops earlier when all five
settings beat paper CoCoA or when the planner has nothing new to try. Selection is on the TEST split of fold 0.

    env/bin/python orchestrator.py            # run the whole plan (restartable: state in orch/state.json)
    env/bin/python orchestrator.py --dry      # print the next round of every unfinished variant
    env/bin/python orchestrator.py --report   # rewrite method/result_test.md only
Stop after the current job: touch orch/STOP. A single variant: env/bin/python orch/settings/<model>_<table>.py
"""
import argparse

from orch import core as C
from orch.variant import run_variant

PLAN = [("qwen3_8b", "T1"), ("mistral_7b", "T1"), ("llama3_8b", "T1"),
        ("llama3_8b", "T15"), ("qwen3_8b", "T15"), ("mistral_7b", "T15")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        C.write_report(PLAN)
        return
    if a.dry:
        for model, table in PLAN:
            run_variant(model, table, PLAN, dry=True)
        return
    C.STOP.unlink(missing_ok=True)
    with C.GpuLock():
        C.event(f"orchestrator start, plan {PLAN}, budget {C.BUDGET_H:g} h per variant")
        for model, table in PLAN:
            run_variant(model, table, PLAN)
        C.event("plan finished")
        C.write_report(PLAN)


if __name__ == "__main__":
    main()
