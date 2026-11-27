#!/bin/bash
# Submits NUM_SHARDS extraction jobs (default 6) that run simultaneously, each on its own share of the reviews, then the
# analysis, which starts only after all of them succeed. Extraction runs on CPU nodes by default (jobs/extract_cpu.sh):
# for a 0.6B model a GPU sits idle (one-token steps, activation copies) and gets the job cancelled. GPU=1 uses
# jobs/extract.sh instead (worth it for bigger models). From reasoning_anchors/:
#   bash jobs/submit.sh --num_reviews 100
#   NUM_SHARDS=10 bash jobs/submit.sh --num_reviews 100
#   GPU=1 MODEL=Qwen/Qwen3-4B MODEL_TAG=qwen3-4B bash jobs/submit.sh --num_reviews 60
#   MODEL=Qwen/Qwen3-1.7B MODEL_TAG=qwen3-1.7B bash jobs/submit.sh --num_reviews 60
# Arguments go to every extraction job. Shard i runs reviews i, i + n, i + 2n, ... of the sample and skips questions
# already in S3 (from any shard or earlier run), so rerunning the same command after a timeout only does what is missing.
# Outputs: s3://framing-interaction/reasoning_anchors/<model_tag>/ (S3_URI=... elsewhere, S3_URI= to stay in outputs/).
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
NUM_SHARDS="${NUM_SHARDS:-6}"
EXTRACT_JOB=jobs/extract_cpu.sh
[ -n "$GPU" ] && EXTRACT_JOB=jobs/extract.sh
# GPU_TYPE=a100 asks for that card (sinfo -p gpu -o "%G" lists them), GPU_TYPE="a100|h200" for whichever is free
# first: any GPU, with every gpu-partition node whose GPU type is not listed excluded (Explorer's node features do not
# name the GPU, so a --constraint cannot pick it). Otherwise any GPU.
# TIME=12:00:00 overrides the job's time limit (up to the partition's maximum: sinfo -p gpu -o "%l").
SBATCH_EXTRA=()
if [ -n "$GPU" ] && [ -n "$GPU_TYPE" ]; then
    if [[ "$GPU_TYPE" == *"|"* ]]; then
        keep="^gpu:(${GPU_TYPE}):"
        exclude=$(sinfo -p gpu -h -N -o "%N %G" | awk -v keep="$keep" '$2 !~ keep {print $1}' | sort -u | paste -sd, -)
        [ -n "$(sinfo -p gpu -h -N -o "%N %G" | awk -v keep="$keep" '$2 ~ keep')" ] \
            || { echo "ERROR: no gpu node has a GPU matching $GPU_TYPE" >&2; exit 1; }
        SBATCH_EXTRA+=(--gres=gpu:1)
        [ -n "$exclude" ] && SBATCH_EXTRA+=(--exclude="$exclude")
        echo "GPU_TYPE=$GPU_TYPE: any GPU, excluding $(echo "$exclude" | tr ',' '\n' | grep -c .) nodes of other types"
    else
        SBATCH_EXTRA+=(--gres="gpu:${GPU_TYPE}:1")
    fi
fi
[ -n "$TIME" ] && SBATCH_EXTRA+=(--time="$TIME")

TAG="${MODEL_TAG:-qwen3-0.6B}"
ids=()
for ((i = 0; i < NUM_SHARDS; i++)); do
    # With S3 each job gets its own working folder (scratch is shared between nodes): a job's resume download must not
    # overwrite the record file another job is appending to. Without S3 they share outputs/<tag>/ on purpose.
    if [ -n "${S3_URI-default}" ]; then
        export WORK_DIR="/scratch/${USER}/reasoning_anchors/${TAG}/shard_${i}"
    fi
    id=$(sbatch --parsable --export=ALL --job-name="ra_extract_${i}" "${SBATCH_EXTRA[@]}" "$EXTRACT_JOB" \
        --shard "$i" --num_shards "$NUM_SHARDS" "$@")
    ids+=("$id")
    echo "extract shard $i/$NUM_SHARDS: job $id   (log: logs/$(basename "$EXTRACT_JOB" .sh | sed 's/extract/ra_extract/')_${id}.err)"
done
unset WORK_DIR   # the analysis uses its own default folder
if [ -n "$SKIP_ANALYZE" ]; then   # e.g. a --keys_file subset, where no review has every question
    echo "analysis skipped (SKIP_ANALYZE)"
    exit 0
fi
deps=$(IFS=:; echo "${ids[*]}")
analyze_id=$(sbatch --parsable --export=ALL --dependency=afterok:"$deps" jobs/analyze.sh)
echo "analyze: job $analyze_id, starts after jobs ${deps//:/, } all succeed   (log logs/ra_analyze_${analyze_id}.txt)"
echo "outputs: ${S3_URI-s3://framing-interaction/reasoning_anchors/${MODEL_TAG:-qwen3-0.6B}}"
