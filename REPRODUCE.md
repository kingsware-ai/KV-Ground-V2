# Reproducing the ScreenSpot-Pro results

This guide reproduces our ScreenSpot-Pro results from scratch: set up the client, download the data and the model,
start a vLLM server, run each tier, and compute mean and standard deviation over repeated runs.

## What is released

One model, evaluated at four tiers. Each tier is one flag of `eval_screenspot_pro.py`. Every other agent setting is
built into the agent classes, so a tier needs no further options.

| Tier | Flag | What it does | Code |
|---|---|---|---|
| t1 | *(none)* | one model call on the full screenshot | `models/qwen3_5_vllm_oai.py` |
| t2 | `--zoomin` | zoom-in agent: pass 1 on the full screenshot, pass 2 on a 4x crop around the pass-1 click | `models/zoomin_agent.py` |
| t3 | `--zoomin --prescale` | t2 on a screenshot upscaled 1.5x first (images of 8.4 MP and more are not upscaled) | `models/zoomin_agent.py` |
| t4 | `--self_verify` | self-verify agent: the model judges its own zoom-in answer, searches the screenshot when it rejects it, votes over several views and settles disagreements with pairwise comparisons | `models/self_verify_agent.py` |

## Expected results

The [model card](https://huggingface.co/kingsware-ai/KV-Ground-V2) reports three-run means. [Reference results](results/) contain one run per tier.

Runs vary by a few tenths of a point even at temperature 0, because vLLM batching is not bit-exact between runs, so
compare the mean of several runs, not a single run.

## Environment setup

The setup has two parts:

- **Model server:** the model runs in a Docker container of the official vLLM image
  (`vllm/vllm-openai:v0.33.0-x86_64`), which serves an OpenAI-compatible API on the GPUs. Everything heavy (CUDA,
  PyTorch, vLLM) is inside that image; nothing of it is installed on the host.
- **Evaluation client:** the scripts in this repo (`eval_screenspot_pro.py` and the agents in `models/`) run locally in a
  lightweight Python environment, specified by [`requirements_release.txt`](requirements_release.txt) (Pillow, httpx,
  tqdm). The client prepares the screenshots, sends the requests to the server and scores the answers; it needs no
  GPU and no torch.

Requirements:

- Linux with 8 GPUs of 80 GB each (we ran on H100 80GB and A100 80GB). Fewer GPUs work, but each run takes longer.
- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), for
  the model server.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for the evaluation client's Python 3.12 environment.
- Disk: about 52 GB for the model and 3.2 GB for the dataset.

## 1. Evaluation client: code and Python environment

We manage the environment with [uv](https://docs.astral.sh/uv/getting-started/installation/), which also fetches
Python 3.12 if the machine does not have it:

```bash
git clone https://github.com/kingsware-ai/KV-Ground-V2.git sspro-kv-ground-v2
cd sspro-kv-ground-v2
uv venv --python 3.12 ~/venvs/sspro-eval
uv pip install --python ~/venvs/sspro-eval -r requirements_release.txt
```

The environment lives outside the checkout: `scripts/verify_run.sh` runs only from a checkout without untracked files.

`requirements_release.txt` pins the exact versions we used (Pillow 13.0.0, httpx 0.29.0, tqdm 4.66.5). Keep Pillow at
that version: it resizes the screenshots, encodes the images sent to the model and draws the labels in the judge's
images, so another version can change what the model sees.

## 2. Data

Download ScreenSpot-Pro from Hugging Face:

```bash
uvx --from huggingface_hub hf download likaixin/ScreenSpot-Pro \
  --repo-type dataset \
  --local-dir /path/to/ScreenSpot-Pro
```

`uvx` runs the Hugging Face CLI without installing it into the client environment.

The folder must hold `images/` and `annotations/` (26 JSON files, 1,581 samples).

## 3. Model

Download all model files from [Hugging Face](https://huggingface.co/kingsware-ai/KV-Ground-V2/tree/main) into a local folder, for example `/path/to/model`. The folder
holds `config.json`, the tokenizer files, the chat template and 13 `*.safetensors` files.

## 4. Verify our results (recommended)

**Before running:** Use an isolated host. The script removes any existing Docker container named `vllm_verify` (or the name supplied in `NAME`) and publishes the service on all host interfaces by default. Choose an unused container name and restrict network access to the server.

To check our numbers, run `scripts/verify_run.sh`. It starts the vLLM server with the settings we used, runs the tiers
and stops the server again, so you do not need step 5. Point it at steps 1 to 3 and at a folder for the results:

```bash
export MODEL=/path/to/model
export DATA=/path/to/ScreenSpot-Pro
export PY=~/venvs/sspro-eval/bin/python
export OUT=~/sspro-verify

scripts/verify_run.sh
```

With no arguments it runs every tier 3 times, t4 first, which is what the model card reports. Most of the time goes to
the three t4 runs, so start it in the background for a full series:

```bash
mkdir -p $OUT
setsid nohup scripts/verify_run.sh > $OUT/verify.out 2>&1 &
```

To run less, give the tiers and the number of runs:

```bash
scripts/verify_run.sh t4         # tier 4, 3 runs
scripts/verify_run.sh t4 1       # tier 4, 1 run
scripts/verify_run.sh t3,t2,t1   # tiers 1 to 3, 3 runs each
```

- Each run's accuracy goes to `$OUT/runner.log` as it finishes; at the end the script prints the mean and standard
  deviation per tier. Compare them with the model card.
- Runs that already have results in `$OUT` are skipped, so you can stop the script and start it again.
- It uses all GPUs, one model replica per GPU. To use fewer, set `GPUS`, for example `GPUS=0,1,2,3`.
- It runs only from a clean checkout of the released code and stops otherwise.
- Each run folder (`$OUT/<host>_<tier>_r<run>`) holds `results.json` (accuracy in `metrics.overall.action_acc`, the
  prediction for every sample in `details`), `run_info.txt` (settings) and `eval_log.txt`.

## 5. Run step by step (to adapt or debug)

Do this instead of step 4 to see each step or to change a setting.

### 5.1 Start the vLLM server

```bash
export MODEL=/path/to/model
docker pull vllm/vllm-openai:v0.33.0-x86_64   # we used digest sha256:c8f1bcf9654369a2217db9dacfeebbe08eefaa4edf38fda59f43b007e9a890aa

docker run -d \
  --name vllm_sspro \
  --gpus '"device=0,1,2,3,4,5,6,7"' \
  -p 18000:8000 \
  -v $MODEL:/model:ro \
  --shm-size 128g \
  -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm \
  -e VLLM_HTTP_MAX_REQUEST_BODY_SIZE=1073741824 \
  vllm/vllm-openai:v0.33.0-x86_64 \
  /model \
  --served-model-name KV-Ground-V2 \
  --data-parallel-size 8 \
  --tensor-parallel-size 1 \
  --max-model-len 65536 \
  --limit-mm-per-prompt.image 2 \
  --limit-mm-per-prompt.video 0 \
  --limit-mm-per-prompt.audio 0 \
  --mm-encoder-tp-mode data \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 16 \
  --mm-processor-kwargs '{"max_pixels": 48000000, "min_pixels": 65536}'

# wait until it answers (a few minutes)
until curl -sf http://localhost:18000/v1/models >/dev/null; do sleep 10; done; echo ready
```

These settings matter. Each one fails in its own way when it is wrong:

| Setting | Why |
|---|---|
| `--limit-mm-per-prompt.image 2` | The t4 judge sends two images per call. With vLLM's default of 1, those calls fail with HTTP 400. |
| `VLLM_HTTP_MAX_REQUEST_BODY_SIZE=1073741824` | Upscaled screenshots are sent as PNG and exceed vLLM's 32 MB default request size. |
| `max_pixels` 48,000,000 | Below the size of the upscaled screenshots, the server shrinks them again without warning and prescale has no effect. |
| `--max-model-len 65536` | Large screenshots take tens of thousands of tokens, plus up to 16,384 output tokens. |
| `--data-parallel-size 8 --tensor-parallel-size 1` | One model replica per GPU. With fewer GPUs, set `--data-parallel-size` to their number. |

Stop it with `docker rm -f vllm_sspro` when you are done.

### 5.2 Run a tier

```bash
export DATA=/path/to/ScreenSpot-Pro
# if your machine uses an HTTP proxy, keep localhost out of it
export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1

AGENT="--self_verify"   # t1: ""   t2: "--zoomin"   t3: "--zoomin --prescale"   t4: "--self_verify"
~/venvs/sspro-eval/bin/python -u eval_screenspot_pro.py \
  --model_type qwen3_5_vllm_oai \
  --screenspot_imgs $DATA/images \
  --screenspot_test $DATA/annotations \
  --task all \
  --language en \
  --gt_type positive \
  --inst_style instruction \
  --endpoint_url http://localhost:18000/v1/chat/completions \
  --served_model_name KV-Ground-V2 \
  --num_workers 128 \
  --timeout 900 \
  --generation_kwargs '{"max_tokens": 16384, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": true}}' \
  --log_path ~/sspro-runs/h_t4_r1/results.json \
  $AGENT
```

- `--generation_kwargs` sets decoding for the grounding calls: temperature 0, thinking on, at most 16,384 tokens. The
  t4 judge calls use 8,192 tokens, built into the agent.
- The accuracy is `metrics.overall.action_acc` in `results.json`. `details` holds the prediction for every sample.
- Name the output folder `<anything>_<tier>_r<run>` (for example `h_t4_r1`), so the summary can group the runs by tier.

### 5.3 Repeat and summarize

Run each tier 3 times (`r1`, `r2`, `r3`), then:

```bash
~/venvs/sspro-eval/bin/python scripts/summarize_results.py ~/sspro-runs
```

It prints, per tier, the number of runs, the mean, the sample standard deviation and each run's accuracy.

## Troubleshooting

| Symptom | Cause |
|---|---|
| HTTP 400 on judge calls (too many images per prompt) | Server started without `--limit-mm-per-prompt.image 2`. |
| HTTP 413, or errors only on large screenshots | `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` not set on the server. |
| Connection errors to `localhost` | An HTTP proxy is set; add `localhost,127.0.0.1` to `NO_PROXY` and `no_proxy`. |
| t3 / t4 well below the model card, t1 / t2 fine | `max_pixels` too low: the server shrinks the upscaled screenshots. |
| Context-length errors | `--max-model-len` below 65536. |
| `Torch is not installed` warning | Harmless: torch is only used to set a seed when it is installed. |
