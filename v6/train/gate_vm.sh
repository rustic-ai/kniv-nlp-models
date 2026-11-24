#!/bin/bash
# A v8 student's release-gate predictions on one GPU (post job gate): everything that needs the model, nothing that
# needs judged labels (those reads run locally on the downloaded files).
#   bash v6/train/gate_vm.sh V8RUN VERIFIER V71RUN
# 1. the verifier threshold sample: end to end on the judged short-dev texts 500-999, verified facts down to p 0.05
#    (tiny_ver_threshold.run_preds)
# 2. M1 (500 short texts): the v8 run with its verifier (p >= 0.05, so the threshold can be chosen after), and the
#    v7.1 run as it shipped (its margins), the baseline M1 reads against
# The v8 run reads with the article trim (as released); the v7.1 run without it (as it shipped).
# 3. CoNLL04 end to end, both runs; 4. M3 hand set and M4, the v8 run with its verifier at 0.6 (no route: students)
# Outputs: every file written under v6/runs, as <V8RUN>/gate-outputs.tar.gz on the runs repo.
R=$1; V=$2; B=$3
PY=${PYTHON:-python}
cd "$(dirname "$0")/../.."
touch /content/gate.start
mkdir -p v6/runs/m1-precision/logs
# every checkpoint and the verifier fetched once, before the parallel steps (two processes racing on one download
# read a file still being written)
$PY - "$R" "$V" "$B" <<'PYW'
import sys
from huggingface_hub import hf_hub_download
from v6.train.gold_eval import CKPT_DIR, HF_REPO
r, v, b = sys.argv[1:]
for run, fs in ((r, ["best.pt", "best.metric", "calibration.json"]), (v, ["verifier.pt"]), (b, ["best.pt", "best.metric", "calibration.json"])):
    for f in fs:
        hf_hub_download(HF_REPO, f"{run}/{f}", local_dir=str(CKPT_DIR))
print("checkpoints fetched")
PYW
if [ "${GATE_ONLY:-}" = thr ]; then STEPS=thr; else STEPS=all; fi
( KNIV_TRIM_DET=1 KNIV_VERIFIER=$V $PY - "$R" "$V" <<'PYS'
import sys
from pathlib import Path
from v6.eval.tiny_ver_threshold import run_preds
from v6.eval.m1_precision import OUT
r, v = sys.argv[1:]
run_preds(r, 500, OUT / f"thr-{v}-dev-500.pkl")
print("threshold sample written")
PYS
) &
if [ $STEPS = all ]; then
( KNIV_TRIM_DET=1 KNIV_VERIFIER=$V KNIV_VER_THRESHOLD=0.05 $PY -m v6.eval.m1_precision predict --run $R --short 500 --configs ver --tag=-gate ) &
( $PY -m v6.eval.m1_precision predict --run $B --short 500 --configs base --tag=-gate71 ) &
fi
wait
if [ $STEPS = all ]; then
( KNIV_TRIM_DET=1 KNIV_VERIFIER=$V KNIV_VER_THRESHOLD=0.05 $PY -m v6.eval.m1_precision predict --run $R --set conll04 --configs ver --tag=-c4gate ) &
( $PY -m v6.eval.m1_precision predict --run $B --set conll04 --configs base --tag=-c4gate71 ) &
( KNIV_TRIM_DET=1 KNIV_VERIFIER=$V KNIV_VER_THRESHOLD=0.6 $PY -m v6.eval.m3_negation predict --run $R --set hand --device cuda ) &
wait
KNIV_TRIM_DET=1 KNIV_VERIFIER=$V KNIV_VER_THRESHOLD=0.6 $PY -m v6.eval.m4_business score --run $R --device cuda
fi
find v6/runs -type f -newer /content/gate.start ! -name "*.pt" > /content/gate-files.txt
tar czf /content/gate-outputs.tar.gz -T /content/gate-files.txt
$PY -c "
import os
from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj='/content/gate-outputs.tar.gz', path_in_repo='$R/gate-outputs${GATE_ONLY:+-$GATE_ONLY}.tar.gz', repo_id='dragonscale-ai/kniv-v6-runs')
print('uploaded gate outputs')"
