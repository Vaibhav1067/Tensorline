#!/usr/bin/env bash
# Tensorline vs vLLM: same GPU, same model (Qwen2.5-0.5B-Instruct fp16), same OS (WSL2 Ubuntu),
# same Python environment (vLLM's torch), same load generator, back to back.
# vLLM does not run on native Windows, so both servers run inside WSL for an apples-to-apples test.
#
# From Windows:  wsl -d Ubuntu -- bash /mnt/c/.../Tensorline/bench/run_vs_vllm.sh
#   LEVELS="1 4 16 64"  BENCH_ARGS="--prompt-words 800 --max-tokens 512"  SUFFIX=_heavy
set -e
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/vllm-env/bin/python}
VLLM=${VLLM:-$HOME/vllm-env/bin/vllm}
MODEL=Qwen/Qwen2.5-0.5B-Instruct
LEVELS=${LEVELS:-"1 4 16 64"}
BENCH_ARGS=${BENCH_ARGS:-""}
SUFFIX=${SUFFIX:-""}
MAX_LEN=${MAX_LEN:-2048}
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD
: "${HF_HOME:?set HF_HOME to the shared HF cache, e.g. /mnt/c/Users/<you>/.cache/huggingface}"; export HF_HOME
mkdir -p bench/results
wait_up() { until curl -sf "$1" > /dev/null; do sleep 2; kill -0 "$2" || { echo "server died"; exit 1; }; done; }

echo "== tensorline (WSL) =="
$PY -m tensorline.server --model $MODEL --port 8000 ${TL_ARGS:-} > bench/results/server_wsl_tensorline$SUFFIX.log 2>&1 &
pid=$!
wait_up localhost:8000/health $pid
$PY bench/bench.py --url http://127.0.0.1:8000 --concurrency $LEVELS --requests 16 $BENCH_ARGS \
  --out bench/results/vs_vllm_tensorline$SUFFIX.json
kill $pid; wait $pid 2>/dev/null || true

echo "== vllm $($PY -c 'import vllm; print(vllm.__version__)') =="
# Defaults left on: CUDA graphs, chunked prefill, prefix caching (vLLM V1). Memory share similar to Tensorline's.
$VLLM serve $MODEL --port 8001 --gpu-memory-utilization ${VLLM_MEM:-0.75} --max-model-len $MAX_LEN \
  > bench/results/server_wsl_vllm$SUFFIX.log 2>&1 &
pid=$!
wait_up localhost:8001/health $pid
$PY bench/bench.py --url http://127.0.0.1:8001 --model $MODEL --concurrency $LEVELS --requests 16 $BENCH_ARGS \
  --out bench/results/vs_vllm_vllm$SUFFIX.json
kill $pid; wait $pid 2>/dev/null || true
