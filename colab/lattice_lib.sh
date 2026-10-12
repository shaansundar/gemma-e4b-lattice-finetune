# Shared by lattice_chain.sh (the GPU chain) and lattice_tier.sh (one tier's selection/evals/GGUF on its own):
# paths on Drive and the resumable step helpers. Source it; it only defines things (and cd's to the repo).
export PATH=/content/venv-vllm/bin:$HOME/.cargo/bin:$PATH   # vLLM's JIT needs ninja from the venv
export LATTICE_CLI=/content/lattice/target/release/lattice-cli
cd /content/repo
PY=/content/venv-vllm/bin/python
HP=/usr/bin/python3
G=/content/drive/MyDrive/gemma-e4b-lattice
D=$G/ldata          # intermediates on Drive, not /content
M=/content/models   # merged models: rebuilt from adapters when needed
LE=$G/lattice_eval  # run_eval.py reports
BE=$G/bench_v2      # 05_benchmark.py reports
LS=cmd,qa,excelforum,docs,script
MS=gsm8k_think,math500_think
E="$PY -u eval_lattice/run_eval.py --srl-root /content/srl --lattice-repo /content/lattice"

step () {  # step <out> <cmd...>: skipped when <out> exists; the command writes <out>.part, renamed on success
  local out=$1; shift
  if [ -s "$out" ]; then echo "SKIP $out"; return 0; fi
  "$@" && [ -s "$out.part" ] && mv -f "$out.part" "$out"
}
missing () {  # missing <report.json.gz> <suites>: the suites the report lacks, comma-joined (empty when complete)
  $HP -c "import gzip,json,os,sys;p=sys.argv[1];h=json.load(gzip.open(p))['suites'] if os.path.exists(p) else {};print(','.join(s for s in sys.argv[2].split(',') if s not in h))" "$1" "$2"
}
merge () { rm -rf "$2"; $HP colab/08_merge.py --adapter "$1" --out "$2" --base-model "$3"; }  # merge <adapter> <out> <base>
ckpts () { ls -d $1/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF, $0}' | sort -n | cut -d' ' -f2; }  # by step

retire () {
  local stamp=$(date -u +%Y%m%d%H%M) f
  for f in $G/ckpts/lattice-$1 $G/train_lattice_$1.log $LE/dev-$1-*.json.gz $BE/dev-$1-*.json.gz $LE/lattice-$1.json.gz \
           $BE/lattice-$1.json.gz $G/gguf/lattice-$1-Q4_K_M.gguf $D/selected_$1.txt; do
    [ -e "$f" ] && mv "$f" "$f.stale-$stamp" && echo "RETIRED $f"
  done
}
train () {  # train <tier> <args...>: resumes from the newest complete checkpoint; skipped once the final adapter is saved
  local t=$1 c last=""; shift
  local out=$G/ckpts/lattice-$t log=$G/train_lattice_$t.log
  grep -q "SAVED final adapter" $log 2>/dev/null && { echo "SKIP train $t"; return 0; }
  for c in $(ckpts $out); do [ -s $c/trainer_state.pt ] && last=$c; done
  $HP -u colab/02_train_lora_v2.py --out $out ${last:+--resume $last} "$@" 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee -a $log
  grep -q "SAVED final adapter" $log
}

select_ckpt () {  # $1 tier  $2 base model -> prints the selected checkpoint (adapter) dir
  local t=$1 sel=$D/selected_$1.txt BEST="" BESTS=-1 c n A B S
  if [ -s $sel ]; then cat $sel; return 0; fi
  for c in $(ckpts $G/ckpts/lattice-$t | tail -2); do
    n=$(basename $c)
    A=$(missing $LE/dev-$t-$n.json.gz cmd,qa); B=$(missing $BE/dev-$t-$n.json.gz math_dev)
    if [ -n "$A$B" ]; then
      merge $c $M/$t-$n $2 >&2
      [ -n "$A" ] && $E --model $M/$t-$n --label dev-$t-$n --suites $A --per-family 2 --seed 7 >&2
      [ -n "$B" ] && $PY -u colab/05_benchmark.py --label dev-$t-$n --model $M/$t-$n --suites math_dev >&2
      rm -rf $M/$t-$n
    fi
    S=$($HP -c "import gzip,json;a=json.load(gzip.open('$LE/dev-$t-$n.json.gz'))['suites'];m=json.load(gzip.open('$BE/dev-$t-$n.json.gz'))['suites']['math_dev']['acc'];print((a['cmd']['acc']+a['qa']['acc']+m)/3)")
    echo "dev $t $n score $S" >&2
    if [ -n "$S" ] && $HP -c "import sys;sys.exit(0 if $S > $BESTS else 1)"; then BEST=$c; BESTS=$S; fi
  done
  [ -n "$BEST" ] && echo $BEST > $sel && cat $sel
}

final () {  # $1 tier  $2 base model
  local t=$1 SEL L B Q=$G/gguf/lattice-$1-Q4_K_M.gguf
  SEL=$(select_ckpt $t $2); echo "SELECTED $t $SEL"
  [ -n "$SEL" ] || { echo "SELECT_FAILED $t"; return 1; }
  L=$(missing $LE/lattice-$t.json.gz $LS); B=$(missing $BE/lattice-$t.json.gz $MS)
  [ -z "$L$B" ] && [ -s $Q ] && { echo "SKIP final $t"; return 0; }
  merge $SEL $M/lattice-$t $2 || return 1
  [ -n "$L" ] && $E --model $M/lattice-$t --label lattice-$t --suites $L
  [ -n "$B" ] && $PY -u colab/05_benchmark.py --label lattice-$t --model $M/lattice-$t --suites $B --math-k 1
  if [ ! -s $Q ]; then
    mkdir -p $G/gguf
    $HP /content/llama.cpp/convert_hf_to_gguf.py $M/lattice-$t --outtype f16 --outfile /content/lattice-$t-f16.gguf && \
    /content/llama.cpp/build/bin/llama-quantize /content/lattice-$t-f16.gguf $Q.part Q4_K_M && mv -f $Q.part $Q
    rm -f /content/lattice-$t-f16.gguf
  fi
  rm -rf $M/lattice-$t
}
