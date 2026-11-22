#!/bin/bash
# v8 teacher labels rescored with a new verifier on one VM (no extractor passes): P processes over the
# student windows' S shards, then the stage 4 and news sets; each shard uploads when done and is skipped if the
# hub has it, so a second VM picks up where the first stopped.
#   bash v6/train/teacher_labels_rescore.sh RUN VER P S MEM_FRACTION
RUN=$1; VER=$2; P=$3; S=$4; F=${5:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}
one() {   # set shard shards
  $PY -m v6.train.teacher_labels rescore --run $RUN --ver $VER --route "" --set $1 --shard $2/$3 --upload --skip-done \
    --mem-fraction $F > /content/tlr-$1-$2.log 2>&1 || echo "tlr $1 $2/$3 failed: $(tail -n 1 /content/tlr-$1-$2.log)"
  grep -E "^  [0-9]|skipped|wrote|uploaded|Error" /content/tlr-$1-$2.log | tail -n 2
}
worker() {   # first step
  for k in $(seq $1 $2 $((S - 1))); do one student $k $S; done
  for k in $(seq $1 $2 7); do one s4 $k 8; done
  for k in $(seq $1 $2 1); do one news $k 2; done
}
# one window first, in one process: it downloads the teacher, the verifier and a stored shard
$PY -m v6.train.teacher_labels rescore --run $RUN --ver $VER --route "" --set student --shard 0/$S --limit 1 \
  --name tlr-warm > /content/tlr-warm.log 2>&1 || echo "warm-up failed: $(tail -n 3 /content/tlr-warm.log)"
for t in 1 2; do       # a second pass reruns what failed (resuming from its saved records)
  for j in $(seq 0 $((P - 1))); do worker $j $P & done; wait
done
echo "teacher labels rescored: $RUN with $VER"
