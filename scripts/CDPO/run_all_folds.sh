#!/bin/bash
# Auto-generated: runs folds 1-4 for every cell that beat the paper on fold 0.
cd "$(dirname "$0")"
bash folds_llama3_8b_ar.sh
bash folds_llama3_8b_hi.sh
bash folds_llama3_8b_ko.sh
bash folds_qwen3_8b_ar.sh
bash folds_qwen3_8b_ko.sh
