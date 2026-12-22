#!/bin/bash
# Verification runs of the released agent: starts one vLLM server, runs the requested tiers, stops the server.
#
# usage: scripts/verify_run.sh [tiers] [runs]
#   scripts/verify_run.sh                all tiers, 3 runs each (what the model card reports)
#   scripts/verify_run.sh t4             tier 4, 3 runs
#   scripts/verify_run.sh t4 1           tier 4, 1 run
#   scripts/verify_run.sh t3,t2,t1 3     any tiers, any number of runs
#
# Environment (see REPRODUCE.md):
#   MODEL  merged model weights (required)
#   DATA   ScreenSpot-Pro folder with images/ and annotations/ (required)
#   PY     python with requirements_release.txt (default ~/venvs/sspro-eval/bin/python)
#   OUT    results folder (default ~/sspro-verify); runs that already have results are skipped
#   GPUS   GPU ids, e.g. 0,1,2,3 (default: all); one model replica per GPU
#   VLLM_IMAGE, NAME (container name), PORT
#
# Server: TP 1, DP = number of GPUs, max_model_len 65536, max_pixels 48M. Decoding: temperature 0, thinking on,
# max_tokens 16384. Runs only from a clean checkout of the released code (CODE_SHA256 below).
set -uo pipefail
TIERS=${1:-t4,t3,t2,t1}; RUNS=${2:-3}
CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)   # repo root (this script lives in scripts/)
CODE_SHA256=f38a09bb86a295b5bf471d7dc88235cbefa46bd0a0ad7e4eb6e045da75491281   # code_sha256 of the released code, see code_sha256() below
MODEL=${MODEL:-}; DATA=${DATA:-}
PY=${PY:-$HOME/venvs/sspro-eval/bin/python}
OUT=${OUT:-$HOME/sspro-verify}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.33.0-x86_64}
NAME=${NAME:-vllm_verify}; PORT=${PORT:-18100}
TP=1; MAXLEN=65536; MNS=16; PX=48000000; WORKERS=128; TO=900; MAXTOK=16384
HOST=$(hostname -s)
die() { echo "error: $*" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/runner.log; }

# 1. checks: released code, clean checkout, inputs present
for T in ${TIERS//,/ }; do [[ $T =~ ^t[1-4]$ ]] || die "unknown tier: $T (use t1, t2, t3, t4)"; done
[[ $RUNS =~ ^[1-9][0-9]*$ ]] || die "runs must be a positive number: $RUNS"
# The code must be the released code: a hash over every tracked file of HEAD except scripts/, docs and reference
# results, so it holds in any clone, whatever the commit hash (a commit cannot record its own hash).
code_sha256() { git -C $CODE ls-tree -r HEAD \
  | awk -F'\t' '$2 !~ /^(scripts\/|results\/|REPRODUCE\.md$|readme\.md$|requirements_release\.txt$)/' \
  | sha256sum | cut -c1-64; }
[ "$(code_sha256)" = "$CODE_SHA256" ] || die "code differs from the released code (code_sha256 $(code_sha256), want $CODE_SHA256)"
[ -z "$(git -C $CODE status --porcelain)" ] || die "the checkout has local changes or untracked files (git status)"
[ -n "$MODEL" ] || die "set MODEL to the model folder (see REPRODUCE.md)"
[ -n "$DATA" ] || die "set DATA to the ScreenSpot-Pro folder (see REPRODUCE.md)"
[ -f $MODEL/config.json ] || die "model not found: MODEL=$MODEL"
[ -d $DATA/images ] && [ -d $DATA/annotations ] || die "dataset not found: DATA=$DATA (needs images/ and annotations/)"
$PY -c "import PIL, httpx, tqdm" 2>/dev/null || die "PY=$PY lacks the packages of requirements_release.txt"
[ -n "$GPUS" ] || die "no GPUs found; set GPUS"
NG=$(echo $GPUS | tr ',' '\n' | wc -l); DP=$((NG / TP))

# 2. the runs to do: t4 first, finished runs skipped
TODO=()
for TIER in t4 t3 t2 t1; do
  [[ ",$TIERS," == *",$TIER,"* ]] || continue
  for R in $(seq 1 $RUNS); do
    [ -f $OUT/${HOST}_${TIER}_r$R/results.json ] || TODO+=("${TIER}_r$R")
  done
done
mkdir -p $OUT
if [ ${#TODO[@]} -eq 0 ]; then
  echo "all requested runs already have results in $OUT"
  $PY $CODE/scripts/summarize_results.py $OUT; exit 0
fi
log "code $(git -C $CODE rev-parse HEAD); runs to do: ${TODO[*]}; gpus $GPUS (dp $DP, tp $TP)"

# 3. one server for all runs, removed on exit
docker rm -f $NAME >/dev/null 2>&1 || true
trap 'docker rm -f $NAME >/dev/null 2>&1 || true' EXIT
docker run -d --name $NAME --gpus "\"device=$GPUS\"" -p $PORT:8000 -v $MODEL:/model:ro --shm-size 128g \
  -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm -e VLLM_HTTP_MAX_REQUEST_BODY_SIZE=1073741824 \
  $VLLM_IMAGE /model --served-model-name KV-Ground-V2 --data-parallel-size $DP --tensor-parallel-size $TP \
  --max-model-len $MAXLEN --limit-mm-per-prompt.image 2 --limit-mm-per-prompt.video 0 --limit-mm-per-prompt.audio 0 \
  --mm-encoder-tp-mode data --gpu-memory-utilization 0.9 --max-num-seqs $MNS \
  --mm-processor-kwargs "{\"max_pixels\": $PX, \"min_pixels\": 65536}" >/dev/null || die "docker run failed"
(docker logs -f $NAME >> $OUT/vllm_log.txt 2>&1 &)
for i in $(seq 1 180); do
  curl -sf -m 5 http://localhost:$PORT/v1/models >/dev/null && break
  [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" = true ] || die "vLLM server died, see $OUT/vllm_log.txt"
  sleep 10
done
curl -sf -m 5 http://localhost:$PORT/v1/models >/dev/null || die "vLLM server not ready after 30 min, see $OUT/vllm_log.txt"
log "server ready"

# 4. runs
cd $CODE
for RUN in "${TODO[@]}"; do
  TIER=${RUN%_*}
  case $TIER in
    t1) AGENT="" ;;                          # one plain call
    t2) AGENT="--zoomin" ;;                  # zoom-in
    t3) AGENT="--zoomin --prescale" ;;       # zoom-in + prescale
    t4) AGENT="--self_verify" ;;             # self-verify agent
  esac
  D=$OUT/${HOST}_$RUN; mkdir -p $D
  { echo "host=$(hostname) run=$RUN tier=$TIER agent='$AGENT' gpus=$GPUS tp=$TP dp=$DP start=$(date -u +%FT%TZ)"
    echo "code=$CODE $(git -C $CODE rev-parse HEAD) branch=$(git -C $CODE rev-parse --abbrev-ref HEAD) code_sha256=$(code_sha256) clean"
    if [ -f $MODEL/MANIFEST.sha256.txt ]; then echo "model=$MODEL manifest_sha256=$(sha256sum $MODEL/MANIFEST.sha256.txt | cut -d' ' -f1)"
    else echo "model=$MODEL (no MANIFEST.sha256.txt)"; fi
    echo "server: $VLLM_IMAGE max_model_len=$MAXLEN max_num_seqs=$MNS max_pixels=$PX; decoding: temperature=0 thinking max_tokens=$MAXTOK"
  } > $D/run_info.txt
  log "$RUN start"
  NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 PYTHONDONTWRITEBYTECODE=1 $PY -u eval_screenspot_pro.py \
    --model_type qwen3_5_vllm_oai --screenspot_imgs $DATA/images --screenspot_test $DATA/annotations \
    --task all --language en --gt_type positive --inst_style instruction --log_path $D/results.json.part \
    --endpoint_url http://localhost:$PORT/v1/chat/completions --served_model_name KV-Ground-V2 \
    --num_workers $WORKERS --timeout $TO \
    --generation_kwargs "{\"max_tokens\": $MAXTOK, \"temperature\": 0.0, \"chat_template_kwargs\": {\"enable_thinking\": true}}" \
    $AGENT 2>&1 | tr '\r' '\n' | grep -vE '^\s*[0-9]+%\|' > $D/eval_log.txt
  if [ -f $D/results.json.part ]; then
    mv $D/results.json.part $D/results.json && echo "end=$(date -u +%FT%TZ)" >> $D/run_info.txt
    log "$RUN done, accuracy $($PY -c "import json; print(round(100 * json.load(open('$D/results.json'))['metrics']['overall']['action_acc'], 2))")"
  else
    log "$RUN FAILED, see $D/eval_log.txt"
  fi
done
log "finished"
$PY $CODE/scripts/summarize_results.py $OUT
