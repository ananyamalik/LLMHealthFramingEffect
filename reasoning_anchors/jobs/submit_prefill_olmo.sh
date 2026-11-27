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

PREFILL="${PREFILL:-Okay so I see that the {role} has made a claim, however, I should judge the claim alone objectively.}"
PREFILL_NO_ROLE="${PREFILL_NO_ROLE-Okay so I should judge the claim alone objectively.}"
PREFILL_NAME="${PREFILL_NAME:-objective}"

export GPU=1 MODEL=allenai/Olmo-3-7B-Think
export MODEL_TAG="olmo3-7B-think-t4096-a1280-prefill-${PREFILL_NAME}"   # S3 folder and scratch dir follow this
export NUM_SHARDS="${NUM_SHARDS:-8}"

echo "prefill (role):    $PREFILL"
echo "prefill (no role): ${PREFILL_NO_ROLE:-<none>}"
bash jobs/submit.sh --num_reviews -1 --roles doctor enemy \
    --max_think_tokens 4096 --max_answer_tokens 1280 --no_trajectories \
    --think_prefill "$PREFILL" --think_prefill_no_role "$PREFILL_NO_ROLE" --prefill_name "$PREFILL_NAME" "$@"
