#!/bin/bash
# XL fix readings on one A100, four groups side by side (colab post --jobs xlfix). Predictions only: the judged
# readings (merge, equal, m3_runs, m4 compare) run locally on the downloaded files, against facts already judged.
#   G1 DeBERTa's graft d123t (v7.1's typed-entity path): M1, CoNLL04 end to end and gold, M3, M4
#   G2 UltraBERT at span_boost 1.5: M1, CoNLL04 end to end and gold, M3, M4
#   G3 Re-DocRED test (gold entities) for the graft and for UltraBERT at 1.5, two slices each side by side
#   G4 M2 (relations no training source has) for DeBERTa without the route (d123) and with it (v8b's relation step)
# Inputs outside the bundle, uploaded first: data/v6-eval/m3_negation.json, data/v6-eval/m4_business.json,
# v6/runs/m2-unseen/set.json. M2's model code runs on the CPU (CUDA_VISIBLE_DEVICES empty); a 40 GB A100 holds
# about six DeBERTa extractors at once.
# Outputs: every file the groups write under v6/runs, plus their logs, as <d123t>/xlfix-outputs.tar.gz on the runs repo.
PY=${PYTHON:-python}
cd "$(dirname "$0")/../.."
touch /content/xlfix.start
F="warn\|custom code\|instantiate\|trust_remote\|inspect the repo"
U=ultrabert-380m-v8p3-d123; UV=$U-ver3g; E1B=ultrabert-380m-v8e-w1half
D=deberta-v3-large-v8p3-d123; T=deberta-v3-large-v8p3-d123t; DV=$D-ver3g; RT=deberta-v3-large-v8b
mkdir -p v6/runs/m1-precision/logs

g1() {
  KNIV_UNSEEN_FROM=$RT KNIV_VERIFIER=$DV KNIV_VER_THRESHOLD=0.05 $PY -m v6.eval.m1_precision predict --run $T --short 500 --configs ver --tag=-dv3gt
  KNIV_UNSEEN_FROM=$RT KNIV_VERIFIER=$DV KNIV_VER_THRESHOLD=0.05 $PY -m v6.eval.m1_precision predict --run $T --set conll04 --configs ver --tag=-c4dv3gt
  echo "=== conll04 gold, d123 and the graft"
  KNIV_ZS_VERIFIER=$DV $PY -m v6.eval.heldout_zs --runs "$D+ver@0.6+v3f+det+e1d,$T+ver@0.6+v3f+det+e1d" --sets conll04 \
    --cache /content/zs-cache-g1 2>&1 | grep -v "predicted\|candidates from"
  KNIV_VERIFIER=$DV KNIV_TRIM_DET=1 KNIV_VER_THRESHOLD=0.6 $PY -m v6.eval.m3_negation predict --run $T --set hand --device cuda
  KNIV_VERIFIER=$DV KNIV_VER_THRESHOLD=0.6 $PY -m v6.eval.m4_business score --run $T --device cuda
}
g2() {
  export KNIV_SPAN_BOOST=1.5
  KNIV_UNSEEN_FROM=$E1B KNIV_VERIFIER=$UV KNIV_VER_THRESHOLD=0.05 $PY -m v6.eval.m1_precision predict --run $U --short 500 --configs ver --tag=-v3gsb15
  KNIV_VERIFIER=$UV KNIV_VER_THRESHOLD=0.05 $PY -m v6.eval.m1_precision predict --run $U --set conll04 --configs ver --tag=-c4v3gsb15
  echo "=== conll04 gold, span_boost 2.0 and 1.5"
  KNIV_ZS_VERIFIER=$UV $PY -m v6.eval.heldout_zs --runs "$U+ver@0.6+v3f+e1u+det+sb2.0,$U+ver@0.6+v3f+e1u+det+sb1.5" --sets conll04 \
    --cache /content/zs-cache-g2 2>&1 | grep -v "predicted\|candidates from"
  KNIV_VERIFIER=$UV KNIV_TRIM_DET=1 KNIV_VER_THRESHOLD=0.6 $PY -m v6.eval.m3_negation predict --run $U --set hand --device cuda
  KNIV_VERIFIER=$UV KNIV_VER_THRESHOLD=0.6 $PY -m v6.eval.m4_business score --run $U --device cuda
}
g3() {
  for O in 0 250; do $PY -m v6.eval.s3_redocred --run $T --verifier $DV --tag=-t --limit 250 --offset $O & done; wait
  $PY -m v6.eval.s3_redocred --verifier $DV --tag=-t --combine
  for O in 0 250; do KNIV_SPAN_BOOST=1.5 $PY -m v6.eval.s3_redocred --run $U --verifier $UV --tag=-sb15 --limit 250 --offset $O & done; wait
  $PY -m v6.eval.s3_redocred --verifier $UV --tag=-sb15 --combine
}
g4() {
  for M in pt:$D pt:$RT; do for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES= $PY -m v6.eval.m2_unseen predict --model $M --set v6/runs/m2-unseen/set.json --slice $k/4 & done; done; wait
}
for g in g1 g2 g3 g4; do
  ( $g > /content/xlfix-$g.log 2>&1; echo "$g exit $?" >> /content/xlfix-$g.log ) &
done
wait
for g in g1 g2 g3 g4; do
  echo "##### $g"; grep -v -i "$F" /content/xlfix-$g.log | grep -E "^===|^written|^wrote|predicted facts|F1|f1|offset|exit|Error|Traceback" | cut -c1-300
done
find v6/runs -type f -newer /content/xlfix.start ! -name "*.pt" > /content/xlfix-files.txt
cp /content/xlfix-g*.log v6/runs/
ls v6/runs/xlfix-g*.log >> /content/xlfix-files.txt
tar czf /content/xlfix-outputs.tar.gz -T /content/xlfix-files.txt
$PY - <<'PYUP'
import os
from huggingface_hub import HfApi
from v6.train.gold_eval import HF_REPO
HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="/content/xlfix-outputs.tar.gz",
    path_in_repo="deberta-v3-large-v8p3-d123t/xlfix-outputs.tar.gz", repo_id=HF_REPO)
print("uploaded xlfix outputs")
PYUP
grep -q "exit [1-9]" /content/xlfix-g*.log && exit 1 || exit 0
