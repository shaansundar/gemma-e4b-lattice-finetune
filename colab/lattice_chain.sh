# GPU chain for the Lattice-assistant round. Log: /content/lattice_chain.log; ends with LATTICE_CHAIN_DONE.
# Resumable: every step's output lives on Drive and a finished step is skipped, so after a runtime recycle (2026-10-11 lost
# /content mid-chain) re-running the launcher picks up where it stopped; training resumes from its newest checkpoint.
#  1 replay data (math traces from base E4B, general replay per model)
#  2 baselines on the Lattice eval: v2 (base checkpoint for this round) and E2B base
#  3 train E4B (continue v2) and E2B (fresh LoRA), each on the Lattice mix + replay
#  4 dev-only checkpoint selection (Lattice dev suites at an unseen seed + math dev)
#  5 per tier: final Lattice evals (router thinking) + GSM8K/MATH-500 with thinking, then GGUF (Q4_K_M) to Drive
set -x
. /content/repo/colab/lattice_lib.sh
mkdir -p $D $M
[ -s $D/lattice_mix.jsonl ] || cp /content/ldata/lattice_mix.jsonl $D/

until grep -q VENV_DONE /content/lattice_setup.log; do sleep 20; done
$HP colab/check_lattice_render.py || { echo RENDER_CHECK_FAILED; exit 1; }

# 1) replay data (needs only the vLLM venv: runs while lattice-cli builds)
step $D/math_e4b.jsonl $PY -u data/self_distill.py --kind math --model google/gemma-4-E4B-it --n-gsm8k 800 --n-math 1200 --n-deepmath 0 --k 1 --max-tokens 8192 --out $D/math_e4b.jsonl.part
step $D/replay_e4b.jsonl $PY -u data/self_distill.py --kind replay --model google/gemma-4-E4B-it --n 500 --out $D/replay_e4b.jsonl.part
step $D/replay_e2b.jsonl $PY -u data/self_distill.py --kind replay --model google/gemma-4-E2B-it --n 500 --out $D/replay_e2b.jsonl.part
until grep -q SETUP_DONE /content/lattice_setup.log; do sleep 30; done

# 2) baselines (Lattice suites; v2 never saw Lattice's tools)
S=$(missing $LE/v2.json.gz $LS)
if [ -n "$S" ]; then merge $G/ckpts/v2-r64/checkpoint-224 $M/v2 google/gemma-4-E4B-it && $E --model $M/v2 --label v2 --suites $S; rm -rf $M/v2; fi
S=$(missing $LE/e2b-base.json.gz $LS)
[ -n "$S" ] && $E --model google/gemma-4-E2B-it --label e2b-base --suites $S

# 3) mixes + training. Checkpoints resume only with the mix they were trained on: a tier whose mix is gone has its
#    checkpoints, logs and results moved aside (renamed .stale-<time>, never deleted).
for t in e4b e2b; do [ -s $D/mix_$t.jsonl ] || retire $t; done
step $D/mix_e4b.jsonl $HP data/lattice/final_mix.py --lattice $D/lattice_mix.jsonl --math $D/math_e4b.jsonl --replay $D/replay_e4b.jsonl --n-math 600 --n-replay 300 --out $D/mix_e4b.jsonl.part
step $D/mix_e2b.jsonl $HP data/lattice/final_mix.py --lattice $D/lattice_mix.jsonl --math $D/math_e4b.jsonl --replay $D/replay_e2b.jsonl --n-math 1700 --n-replay 300 --out $D/mix_e2b.jsonl.part
train e4b --data $D/mix_e4b.jsonl --init-adapter $G/ckpts/v2-r64/checkpoint-224 --lr 5e-5 --max-len 8192 --save-every 60 --log-every 5 || { echo TRAIN_FAILED e4b; exit 1; }
train e2b --data $D/mix_e2b.jsonl --base-model google/gemma-4-E2B-it --lr 1e-4 --max-len 8192 --save-every 60 --log-every 5 || { echo TRAIN_FAILED e2b; exit 1; }

# 4+5) per tier (lattice_lib.sh: final): dev-only checkpoint selection, final evals, then the GGUF for the app runtime
final e4b google/gemma-4-E4B-it
final e2b google/gemma-4-E2B-it
B=$(missing $BE/e2b-base.json.gz $MS)
[ -n "$B" ] && $PY -u colab/05_benchmark.py --label e2b-base --model google/gemma-4-E2B-it --suites $B --math-k 1
ls -la $G/gguf
echo LATTICE_CHAIN_DONE
