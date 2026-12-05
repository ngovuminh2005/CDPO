#!/usr/bin/env python
"""CDPO orchestrator: the single entry point of the tuning campaign. Table 1 and Table 15 run separately.

    env/bin/python orchestrator.py --table 1          # paper Table 1 (KO JA VI HI AR), config: orch/table1.py
    env/bin/python orchestrator.py --table 15         # paper Table 15 (ZH UR ML MR GU), config: orch/table15.py
    env/bin/python orchestrator.py --table 1 --dry    # print the next round only
    env/bin/python orchestrator.py --report           # rewrite method/result_test.md only

Each table gets at most BUDGET_H GPU hours (orch/table*.py), shared by its backbones, and stops earlier when every
(backbone, setting) cell beats paper CoCoA or the planner has nothing new to try. Parameters are selected and
steered on the TEST split of fold 0. Restartable (state in orch/state.json). Stop after the current job:
touch orch/STOP.
"""
import argparse

from orch import core as C
from orch import table1, table15
from orch.runner import run_table

TABLES = {"1": table1, "15": table15}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=TABLES)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        C.write_report()
        return
    if not a.table:
        ap.error("--table 1 or --table 15 is required")
    cfg = TABLES[a.table]
    if a.dry:
        run_table(cfg, dry=True)
        return
    C.STOP.unlink(missing_ok=True)
    with C.GpuLock():
        C.event(f"orchestrator start: table {cfg.TABLE}, backbones {cfg.MODELS}, budget {cfg.BUDGET_H:g} h")
        run_table(cfg)


if __name__ == "__main__":
    main()
