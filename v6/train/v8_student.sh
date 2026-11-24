#!/bin/bash
# The v8 knowledge stage for a v7.1 student (the v8 tiny's -v8f3 recipe): encoder frozen, the relation layer
# trained on the v8 teachers' knowledge mix and labels (V3g, with the stage 4 and news windows relabelled by the
# teachers as released), the span head and its layer mix frozen.
#   bash v6/train/v8_student.sh prepare RUN ENCODER     # locally: feature caches, then hubdata push
#   bash v6/train/v8_student.sh train RUN ENCODER       # on a VM (vast post job v8stu): pull the caches, train
# The arguments are the same in both modes, so the caches the VM pulls are the ones training asks for.
set -o pipefail
MODE=$1; RUN=$2; ENC=$3
PY=${PYTHON:-uv run python}
case $ENC in
  ettin-17m-s) INIT=ettin-17m-s-s30-coref ;;
  ettin-32m) INIT=ettin-32m-s30-coref ;;
  ettin-68m) INIT=ettin-68m-s30-coref ;;
  modernbert-base) INIT=modernbert-base-nerkd ;;
  *) echo "no v7.1 student for $ENC"; exit 2 ;;
esac
BATCH=${BATCH:-64}; ACCUM=${ACCUM:-8}
FREEZE=${FREEZE:-span.,mix.ent_span.}   # the label encoder trains by default (the tiny's -v8f3)
MANIFEST=${MANIFEST:-$RUN}            # another run's caches (a variant with the same featurisation)
ARGS=(--encoder $ENC --run-name $RUN --init $INIT --init-relation keep
  --phase2 --rel-markers --rel-adapter 64 --rel-head zs --label-adapter 16 --span-head --attr-head --kg-holdout
  --p2-context 1 --attn-implementation eager --grad-checkpointing off --srl-pred-hidden 512 --srl-ctx 384 --ner-lstm 256
  --redocred-train 2
  --kg-data pretrain=0.1,trex=0.08,docred_distant=0.05,teacher=0.2,fewnerd=0.08,short_d1=0.15,short_pairs=0.15,synth=0.12,concepts=1,forms=0.4
  --kg-no-spans short_d1,short_pairs,synth,concepts,forms --label-para 0.2
  --student-targets data/v6-eval/student-targets --student-v8 teacher-labels-v8g
  --student-v8-fix teacher-labels-v8g-fix --student-v8-fix-runs deberta-v3-large-v8p3-d123=deberta-v3-large-v8p3-d123t-span
  --kd-rank --kd-attr-neg 4 --head-weight relation_evidence=1.0 --head-weight ent_span=1.5 --head-weight relation_rank=0.5
  --head-weight ent_span_rank=0.5 --batch-size $BATCH --grad-accum $ACCUM --max-batch-tokens 2048 --max-steps 2500 --eval-every 500
  --train-scope relation --assert-frozen --head-lr 1e-4 --new-head-lr 1e-4 --freeze $FREEZE)
if [ "$MODE" = prepare ]; then
  $PY -m v6.train.loop "${ARGS[@]}" --prepare-only && $PY -m v6.train.hubdata push --manifest manifest-$RUN.json
elif [ "$MODE" = train ]; then
  $PY -m v6.train.hubdata pull --manifest manifest-$MANIFEST.json && \
    $PY -m v6.train.loop "${ARGS[@]}" --out /content/runs/$RUN --hf-repo dragonscale-ai/kniv-v6-runs
else
  echo "mode: prepare or train"; exit 2
fi
