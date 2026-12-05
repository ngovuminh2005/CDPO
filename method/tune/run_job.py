"""Thin wrapper around main.py used by the tuning orchestrator.

It does NOT change the method. It only monkeypatches bookkeeping on CoCoATrainer
(CDPOTrainer inherits it):

* every val evaluation is appended to results["val_history"] (step, CBS_g, CBS_n, score);
* right before results.json is written, the FINAL model is evaluated on the val
  split (results["final_val"]). Model selection uses this, because the reported test
  number ("final") is also the final model (not the best-val checkpoint);
* checkpoint saving is disabled when TUNE_NO_CKPT=1 (disk is tight; results.json is
  what matters);
* wall-clock time and peak GPU memory are recorded.

Usage: python method/tune/run_job.py <main.py args...>
"""
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)

import torch  # noqa: E402
import src.trainer as T  # noqa: E402

_T0 = time.time()
_orig_eval = T.CoCoATrainer.evaluate
_orig_save_results = T.CoCoATrainer._save_results


def _evaluate(self, split="val", show_progress=False):
    ev = _orig_eval(self, split=split, show_progress=False)
    if ev and split == "val":
        self.results.setdefault("val_history", []).append({
            "step": self.global_step,
            "cbs_grounded": ev["cbs_grounded"],
            "cbs_neutral": ev["cbs_neutral"],
            "combined_score": ev["combined_score"],
        })
    return ev


def _save_results(self):
    if "final_val" not in self.results:
        ev = _evaluate(self, split="val")
        if ev:
            self.results["final_val"] = {"step": self.global_step, **ev}
            self.log(f"  [FinalVal@{self.global_step}] CBS_g={ev['cbs_grounded']:.1f}%, "
                     f"CBS_n={ev['cbs_neutral']:.1f}%, score={ev['combined_score']:.1f}")
    self.results["wall_time_sec"] = time.time() - _T0
    self.results["total_steps"] = self.global_step
    if torch.cuda.is_available():
        self.results["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    _orig_save_results(self)


T.CoCoATrainer.evaluate = _evaluate
T.CoCoATrainer._save_results = _save_results
if os.environ.get("TUNE_NO_CKPT", "0") == "1":
    T.CoCoATrainer.save_checkpoint = lambda self, name: None

import main as M  # noqa: E402

if __name__ == "__main__":
    sys.argv = ["main.py"] + sys.argv[1:]
    M.main()
