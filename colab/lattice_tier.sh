# One tier's dev selection, final evals and GGUF export on their own, e.g. while the other tier trains on the same GPU.
# The main chain is paused (SIGSTOP: its running child keeps going) so the two never work on the same tier at once, and is
# resumed on exit; it then skips everything this finished. Log: /content/lattice_tier_<tier>.log, ends with TIER_DONE.
# Usage: bash colab/lattice_tier.sh e4b google/gemma-4-E4B-it
set -x
. /content/repo/colab/lattice_lib.sh
export VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.5}   # leave room for the training run (read by evalkit.engine)
CHAIN=$(pgrep -f 'colab/lattice_[c]hain.sh' | head -1)
if [ -n "$CHAIN" ]; then kill -STOP $CHAIN && echo "PAUSED chain $CHAIN"; trap "kill -CONT $CHAIN && echo RESUMED chain $CHAIN" EXIT; fi
mkdir -p $M
if final $1 $2; then echo TIER_DONE $1; else echo TIER_FAILED $1; fi
