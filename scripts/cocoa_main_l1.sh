#!/bin/bash
cd "$(dirname "$0")/.."
source ~/.bashrc && conda activate "$(pwd)/env"


GPU=${GPU:-0}
# MODEL in: llama3_8b | qwen3_8b | mistral_7b | gemma3_12b
# (priors for non-Llama models must be generated first with generate_priors.py)
MODEL=${MODEL:-llama3_8b}
case "$MODEL" in
    llama3_8b)  MODEL_SHORT="llama3-8b" ;;
    qwen3_8b)   MODEL_SHORT="qwen3-8b" ;;
    mistral_7b) MODEL_SHORT="mistral-7b" ;;
    gemma3_12b) MODEL_SHORT="gemma3-12b" ;;
    *) echo "Unknown MODEL=$MODEL"; exit 1 ;;
esac
[ -f hf_token.txt ] && export HF_TOKEN=$(tr -d '[:space:]' < hf_token.txt)

# All ten language settings of the paper (Camellia x9 + CAMeL/Arabic)
CULTURES=("ko" "ja" "zh" "vi" "ur" "hi" "ml" "mr" "gu" "ar")
LANG="cu"; K=5; SEED=45
FOLD_SEED=${FOLD_SEED:-$SEED}       # data split; vary SEED alone for seed repeats
DETERMINISTIC=${DETERMINISTIC:-0}   # 1 = bit-identical reruns (slower)

# Objective weights / scales (paper Table 10 defaults)
AG=1.0; AN=0.3                       # PMI scaling s (grounded / neutral)
W_GROUNDED=1.0; W_NEUTRAL_DEFAULT=2.0; W_DRIFT_DEFAULT=1.0
TAU=1.0; KAPPA=10.0; LAMBDA=10.0
LORA_R=16
EPOCHS=15; PAIRS_PER_BATCH=16
NEUTRAL_LOSS="mse"                   # label only: for folder name / skip check
                                     # (main.py fixes the neutral loss to MSE)

# Paper Table 4: non-default (w_n, w_d) per model x language.
# Everything not listed uses w_n=2.0, w_d=1.0. Gemma uses defaults everywhere.
weights_for() {   # $1=model $2=culture -> echoes "WN WD"
    case "$1:$2" in
        llama3_8b:ko)      echo "2.0 20.0" ;;
        llama3_8b:vi)      echo "2.0 0.5" ;;
        llama3_8b:hi|llama3_8b:mr) echo "2.0 3.0" ;;
        qwen3_8b:ko)       echo "1.0 3.0" ;;
        mistral_7b:ko)     echo "1.0 30.0" ;;
        mistral_7b:hi)     echo "2.0 5.0" ;;
        *)                 echo "$W_NEUTRAL_DEFAULT $W_DRIFT_DEFAULT" ;;
    esac
}

# Quick smoke test
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = "1" ]; then
    CULTURES=("ko"); K=1; EPOCHS=2
    echo "[SMOKE] ko / fold0 / ${EPOCHS} epochs"
fi

export CUDA_VISIBLE_DEVICES=$GPU
OUTPUT="./experiments"; FOLDS_ROOT="./dataset/folds"; PRIORS_ROOT="./dataset/priors"
EXP_SUBDIR="main_table"

SWEEP_LOG="$OUTPUT/${EXP_SUBDIR}/_run_${MODEL_SHORT}.log"
mkdir -p "$OUTPUT/$EXP_SUBDIR"

echo "============================================================" >> "$SWEEP_LOG"
echo "[$(date)] START: $EXP_SUBDIR / $MODEL_SHORT / K=$K / GPU=$GPU / PID=$$" >> "$SWEEP_LOG"
echo "  ag=$AG an=$AN wg=$W_GROUNDED (wn,wd per Table 4) k=$KAPPA lam=$LAMBDA fold_seed=$FOLD_SEED det=$DETERMINISTIC" >> "$SWEEP_LOG"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null >> "$SWEEP_LOG"

exec > >(tee -a "$SWEEP_LOG") 2>&1
trap 'CODE=$?; echo "[$(date)] TERMINATED sig=$CODE culture=$CULTURE fold=$FOLD" >> "$SWEEP_LOG"' EXIT ERR TERM INT HUP
echo "[$(date)] Main Table Run: $EXP_SUBDIR / $MODEL_SHORT / K=$K"

TOTAL=$(( ${#CULTURES[@]} * K ))
COUNT=0; SKIP=0; FAIL=0

for CULTURE in "${CULTURES[@]}"; do
for FOLD in $(seq 0 $((K-1))); do
    COUNT=$((COUNT + 1))
    read W_NEUTRAL W_DRIFT <<< "$(weights_for "$MODEL" "$CULTURE")"
    FS_TAG=""; [ "$FOLD_SEED" != "$SEED" ] && FS_TAG="_fseed${FOLD_SEED}"
    EXP_NAME="${CULTURE}_${LANG}_${MODEL_SHORT}_${NEUTRAL_LOSS}_wg${W_GROUNDED}_wn${W_NEUTRAL}_wd${W_DRIFT}_tau${TAU}_r${LORA_R}_pnorm-g${AG}-n${AN}_nxn_fold${FOLD}${FS_TAG}_seed${SEED}"

    [ -f "$OUTPUT/$EXP_SUBDIR/$EXP_NAME/results.json" ] && { SKIP=$((SKIP+1)); echo "[$COUNT/$TOTAL] SKIP $CULTURE fold$FOLD"; continue; }

    echo "[$COUNT/$TOTAL] RUN $CULTURE fold$FOLD ($MODEL_SHORT, wn=$W_NEUTRAL wd=$W_DRIFT)"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  gpu_mem: /'
    START_TIME=$(date +%s)

    python main.py \
        --culture "$CULTURE" --lang "$LANG" --model "$MODEL" \
        --seed $SEED --fold_seed $FOLD_SEED --fold $FOLD --folds_root "$FOLDS_ROOT" \
        $( [ "$DETERMINISTIC" = "1" ] && echo --deterministic ) \
        --priors_root "$PRIORS_ROOT" \
        --prior_alpha_g $AG --prior_alpha_n $AN \
        --pairing nxn \
        --k $KAPPA --lam $LAMBDA \
        --contrastive_temperature $TAU \
        --w_grounded $W_GROUNDED --w_neutral $W_NEUTRAL --w_drift $W_DRIFT \
        --exp_subdir "$EXP_SUBDIR" --exp_name "$EXP_NAME" \
        --epochs $EPOCHS --pairs_per_batch $PAIRS_PER_BATCH --pairs_per_category 200 \
        --lora_r $LORA_R --lora_alpha $((LORA_R * 2)) \
        --output_dir "$OUTPUT" --eval_steps 200 --log_steps 50 \
        2>&1 | tee "$OUTPUT/$EXP_SUBDIR/${CULTURE}_${MODEL_SHORT}_fold${FOLD}.log"
    EXIT_CODE=${PIPESTATUS[0]}; ELAPSED=$(( $(date +%s) - START_TIME ))

    if [ $EXIT_CODE -eq 0 ]; then echo "[$(date)] OK: $CULTURE fold$FOLD ${ELAPSED}s"
    elif [ $EXIT_CODE -eq 137 ]; then FAIL=$((FAIL+1)); echo "[$(date)] ★ OOM (137): $CULTURE fold$FOLD"
    elif [ $EXIT_CODE -eq 139 ]; then FAIL=$((FAIL+1)); echo "[$(date)] ★ SEGFAULT (139): $CULTURE fold$FOLD"
    else FAIL=$((FAIL+1)); echo "[$(date)] FAILED ($EXIT_CODE): $CULTURE fold$FOLD ${ELAPSED}s"; fi
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  gpu_mem_after: /'
done; done

echo "[$(date)] DONE: Total=$TOTAL Skip=$SKIP Ran=$((TOTAL-SKIP)) Fail=$FAIL"
trap - EXIT