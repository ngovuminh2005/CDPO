#!/bin/bash
# CDPO (context-conditional constrained DPO) main-table sweep.
# Same layout/skip logic as cocoa_main_l1.sh. SMOKE=1 for a quick ko/fold0 run.
cd "$(dirname "$0")/.."
source ~/.bashrc && conda activate "$(pwd)/env"
[ -f hf_token.txt ] && export HF_TOKEN=$(tr -d '[:space:]' < hf_token.txt)

GPU=${GPU:-0}
MODEL="llama3_8b"; MODEL_SHORT="llama3-8b"
CULTURES=("ko" "ja" "zh" "vi" "ur" "hi" "ml" "mr" "gu" "ar")
LANG="cu"; K=5; SEED=${SEED:-45}
FOLD_SEED=${FOLD_SEED:-$SEED}; DETERMINISTIC=${DETERMINISTIC:-0}

# CDPO hyperparameters (cocoa_to_constrained_dpo.md, Sec. 2.5 / 3.2)
BETA=${BETA:-0.1}; MARGIN=${MARGIN:-1.0}; DELTA=${DELTA:-0.1}
GAMMA=${GAMMA:-1.0}; RHO=${RHO:-0.2}
AG=1.0; AN=1.0                       # PMI alpha (grounded: val/EMA only; neutral: Delta_ref)
LORA_R=16; EPOCHS=15; PAIRS_PER_BATCH=16; LR=${LR:-1e-5}
ATTN=${ATTN:-sdpa}

SMOKE=${SMOKE:-0}
if [ "$SMOKE" = "1" ]; then CULTURES=("ko"); K=1; EPOCHS=2; echo "[SMOKE] ko / fold0 / ${EPOCHS} epochs"; fi

export CUDA_VISIBLE_DEVICES=$GPU
OUTPUT="./experiments"; FOLDS_ROOT="./dataset/folds"; PRIORS_ROOT="./dataset/priors"
EXP_SUBDIR="cdpo_main"
mkdir -p "$OUTPUT/$EXP_SUBDIR"
SWEEP_LOG="$OUTPUT/$EXP_SUBDIR/_run_${MODEL_SHORT}.log"
echo "[$(date)] START cdpo b=$BETA m=$MARGIN d=$DELTA g=$GAMMA rho=$RHO lr=$LR" >> "$SWEEP_LOG"

FAIL=0
for CULTURE in "${CULTURES[@]}"; do
for FOLD in $(seq 0 $((K-1))); do
    EXP_NAME="${CULTURE}_${LANG}_${MODEL_SHORT}_cdpo_b${BETA}_m${MARGIN}_d${DELTA}_g${GAMMA}_rho${RHO}_r${LORA_R}_lr${LR}_fold${FOLD}$( [ "$FOLD_SEED" != "$SEED" ] && echo _fseed${FOLD_SEED} )_seed${SEED}"
    [ -f "$OUTPUT/$EXP_SUBDIR/$EXP_NAME/results.json" ] && { echo "SKIP $EXP_NAME"; continue; }
    echo "[$(date)] RUN $EXP_NAME" | tee -a "$SWEEP_LOG"
    python main.py --method cdpo \
        --culture "$CULTURE" --lang "$LANG" --model "$MODEL" \
        --seed $SEED --fold_seed $FOLD_SEED --fold $FOLD $( [ "$DETERMINISTIC" = "1" ] && echo --deterministic ) --folds_root "$FOLDS_ROOT" --priors_root "$PRIORS_ROOT" \
        --prior_alpha_g $AG --prior_alpha_n $AN --pairing nxn \
        --beta $BETA --cdpo_margin $MARGIN --delta $DELTA --gamma $GAMMA --rho $RHO \
        --learning_rate $LR --epochs $EPOCHS --pairs_per_batch $PAIRS_PER_BATCH --pairs_per_category 200 \
        --lora_r $LORA_R --lora_alpha $((LORA_R * 2)) --attn_implementation $ATTN \
        --output_dir "$OUTPUT" --exp_subdir "$EXP_SUBDIR" --exp_name "$EXP_NAME" \
        --eval_steps 200 --log_steps 50 \
        2>&1 | tee "$OUTPUT/$EXP_SUBDIR/${EXP_NAME}.log"
    CODE=${PIPESTATUS[0]}
    [ $CODE -ne 0 ] && { FAIL=$((FAIL+1)); echo "[$(date)] FAILED ($CODE) $EXP_NAME" | tee -a "$SWEEP_LOG"; }
done; done
echo "[$(date)] DONE fail=$FAIL" | tee -a "$SWEEP_LOG"
