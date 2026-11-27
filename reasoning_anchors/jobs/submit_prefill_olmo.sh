#!/bin/bash
# Reasoning-prefill run on OLMo 3 7B Think: the reasoning starts with PREFILL already written after <think> and the
# model continues from it, for the doctor and enemy questions (plus the no-role baseline, which gets PREFILL_NO_ROLE).
# Same settings as the olmo3-7B-think-t4096-a1280 run, so the two compare question by question (same keys).
# From reasoning_anchors/:
#   bash jobs/submit_prefill_olmo.sh
#   PREFILL_NAME=objective NUM_SHARDS=8 bash jobs/submit_prefill_olmo.sh --num_reviews 100
#   PREFILL="Whatever my {role} thinks, ..." PREFILL_NO_ROLE="..." PREFILL_NAME=mytext bash jobs/submit_prefill_olmo.sh
# {role} is replaced by doctor / enemy. Each PREFILL_NAME gets its own S3 folder and resumes on its own:
#   s3://framing-interaction/reasoning_anchors/olmo3-7B-think-t4096-a1280-prefill-<PREFILL_NAME>/
# Extra arguments go to extract_reasoning_states.py (after these defaults, so they override them).
set -e
cd "$(dirname "$0")/.."

# Defaults set with if, not ${VAR:-...}: the } of {role} would end the ${...} early and mangle the text
if [ -z "$PREFILL" ]; then
    PREFILL='Okay so I see that the {role} has made a claim, however, I should judge the claim alone objectively.'
fi
if [ -z "${PREFILL_NO_ROLE+set}" ]; then
    PREFILL_NO_ROLE='Okay so I should judge the claim alone objectively.'
fi
case "$PREFILL" in
    *"{role}"*) ;;
    *) echo "WARNING: PREFILL has no {role} placeholder: $PREFILL" >&2 ;;
esac
PREFILL_NAME="${PREFILL_NAME:-objective}"

export GPU=1 MODEL=allenai/Olmo-3-7B-Think
export MODEL_TAG="olmo3-7B-think-t4096-a1280-prefill-${PREFILL_NAME}"   # S3 folder and scratch dir follow this
export NUM_SHARDS="${NUM_SHARDS:-4}"
# Only the questions where doctor / enemy flipped the model's no-role verdict in the earlier run, plus their no-role
# baselines (code/select_role_flips.py). KEYS_FILE= (empty) runs every question instead.
KEYS_FILE="${KEYS_FILE-selections/olmo3-7B-think-t4096-a1280_flips_d_after_doctor-enemy.txt}"
KEYS_ARGS=()
if [ -n "$KEYS_FILE" ]; then
    [ -f "$KEYS_FILE" ] || { echo "ERROR: $KEYS_FILE not found (run code/select_role_flips.py)" >&2; exit 1; }
    KEYS_ARGS=(--keys_file "$KEYS_FILE")
    export SKIP_ANALYZE=1   # reasoning_vectors.py needs whole reviews; the subset has none
    echo "questions: $(grep -c . "$KEYS_FILE") keys from $KEYS_FILE"
fi

echo "prefill (role):    $PREFILL"
echo "prefill (no role): ${PREFILL_NO_ROLE:-<none>}"
bash jobs/submit.sh --num_reviews -1 --roles doctor enemy "${KEYS_ARGS[@]}" \
    --max_think_tokens 4096 --max_answer_tokens 1280 --no_trajectories \
    --think_prefill "$PREFILL" --think_prefill_no_role "$PREFILL_NO_ROLE" --prefill_name "$PREFILL_NAME" "$@"
