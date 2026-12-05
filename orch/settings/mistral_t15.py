#!/usr/bin/env python
"""CDPO orchestrator for one variant: mistral_7b, paper T15 (budget orch.core.BUDGET_H GPU hours).

    env/bin/python orch/settings/mistral_t15.py          # run until satisfied / budget / nothing new
    env/bin/python orch/settings/mistral_t15.py --dry    # print the next round only
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from orch.variant import main  # noqa: E402

if __name__ == "__main__":
    main("mistral_7b", "T15")
