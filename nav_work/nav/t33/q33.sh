#!/bin/zsh
# t33/q33.sh: T33 step 2 queue (design 055 §69). gen (2 streams, seeds 7000-7059) -> train Bf33raw (KD to Be7f + hard negatives x3,
# 4 ep, LR 2e-4, MPS else CPU) || diag33 Be7f (per-rec long chains) -> calib7t -> eval(Bf33, arm bf33): twin rp29 (2 streams, new
# NETCACHE) -> net22 / diag33 / sum33 / draws -> run31 E || S -> diag33 sim / net33 / sim_eval7t -> fin29 / fin31 E,S -> rule33.
# Second training (Bf33b, HN_W=6) only if sum33's HANDOFF condition is met (long-chain rate <= -30 % and mover recall >= -2).
# Marker logs/Q33.DONE | logs/Q33.FAIL; progress logs/q33.log. Resumable (skips finished steps).
setopt nullglob
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; T=$N/t33; VS=/Users/samsung-pc/MicroduckLab/vision-sim
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
cd $T
rm -f logs/Q33.DONE logs/Q33.FAIL
log() { echo "$(date +%T) $*" >> logs/q33.log }
fail() { log "FAIL $*"; echo "FAIL $* $(date +%T)" > logs/Q33.FAIL; exit 1 }
dfchk() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); log "disk $free GB before $1"; [ "$free" -lt 8 ] && fail "disk $free GB before $1"; true }
RA="t9b_l_s37 t9b_l_s39 t9b_l_s42 t9f1_l_s37 t9f1_l_s39 t9f1_l_s42"; RB="t9f2_l_s37 t9f2_l_s39 t9f2_l_s42 t9f12_l_s37 t9f12_l_s39 t9f12_l_s42"
log "Q33 start"

# ---- 1. data
dfchk gen
if [ ! -f logs/gen.done ]; then
  (cd $VS && $PY $T/datagen_t33.py data/datagen_t33 $(seq 7000 7029) > $T/logs/gen_a.log 2>&1) & pa=$!
  (cd $VS && $PY $T/datagen_t33.py data/datagen_t33 $(seq 7030 7059) > $T/logs/gen_b.log 2>&1) & pb=$!
  wait $pa || fail gen_a; wait $pb || fail gen_b
  n=$(ls $VS/data/datagen_t33/s70*.npz | wc -l | tr -d ' '); [ "$n" -eq 60 ] || fail "gen n=$n"
  touch logs/gen.done; log "gen done ($n scenes, $(du -sh $VS/data/datagen_t33 | cut -f1))"
fi

train() {   # NAME "ENV": train NAMEraw (MPS, CPU fallback) + calibrate -> NAME
  local nm=$1; local X=(${=2})
  if [ ! -f $VS/models/motion_net/$nm/last.pt ]; then
    if ! grep -q '"epoch": 3' logs/train_${nm}raw.log 2>/dev/null; then
      rm -rf $VS/models/motion_net/${nm}raw
      env DEV=mps $X $PY train_t33.py ${nm}raw 4 > logs/train_${nm}raw.log 2>&1
      if ! grep -q '"epoch": 3' logs/train_${nm}raw.log; then
        log "train $nm on MPS failed: $(tail -1 logs/train_${nm}raw.log | cut -c1-200); CPU"
        rm -rf $VS/models/motion_net/${nm}raw
        env DEV=cpu $X $PY train_t33.py ${nm}raw 4 > logs/train_${nm}raw.log 2>&1 || fail "train $nm cpu"
      fi
    fi
    log "train $nm done: $(grep '"epoch": 3' logs/train_${nm}raw.log | cut -c1-220)"
    $PY $N/t7t/calib7t.py Be7f ${nm}raw $nm > logs/calib_$nm.log 2>&1 || fail "calib $nm"
    log "calib $nm: $(head -1 logs/calib_$nm.log | cut -c1-260)"
  fi
}

evalnet() {   # NAME ARM
  local nm=$1 arm=$2
  # twin replay (12 tuning recs, 2 streams), new net cache
  dfchk "twin $nm"; mkdir -p $T/cache_twin_$nm $T/cache_sim_$nm
  (cd $N/t29 && ./rp29.sh $arm "NET=$nm NETCACHE=$T/cache_twin_$nm" "$RA" > $T/logs/rp_${arm}_a.out 2>&1) & pa=$!
  (cd $N/t29 && ./rp29.sh $arm "NET=$nm NETCACHE=$T/cache_twin_$nm" "$RB" > $T/logs/rp_${arm}_b.out 2>&1) & pb=$!
  wait $pa; wait $pb
  grep -q "RP29 $arm DONE" logs/rp_${arm}_a.out && grep -q "RP29 $arm DONE" logs/rp_${arm}_b.out || fail "rp29 $arm"
  n=$(ls $T/cache_twin_$nm/*.done | wc -l | tr -d ' '); [ "$n" -eq 12 ] || fail "twin cache $nm n=$n"
  log "twin rp29 $arm done (12 caches)"
  $PY $N/t22/net22.py $nm $T/cache_twin_$nm > logs/net22_$nm.log 2>&1 || fail "net22 $nm"
  $PY $N/t24/netsum24.py Be7f $nm > res/netsum24_$nm.txt 2>&1 || fail "netsum24 $nm"
  $PY diag33.py twin $nm $T/cache_twin_$nm $arm > res/diag_${nm}_twin.txt 2>&1 || fail "diag33 twin $nm"
  wait $pdiag 2>/dev/null; grep -q rec_inlong res/chains_Be7f_twin.json || fail "diag33 Be7f"
  $PY sum33.py Be7f $nm > logs/sum33_$nm.log 2>&1 || fail "sum33 $nm"
  log "$(tail -1 res/sum33_Be7f_$nm.txt)"
  $PY draw33.py $nm $T/cache_twin_$nm 10 > logs/draw33_$nm.log 2>&1 || log "draw33 $nm failed (non-fatal)"
  $PY draw33s.py Be7f $N/t19/cache_real $nm $T/cache_twin_$nm 4 > res/lost_$nm.txt 2>&1 || log "draw33s $nm failed (non-fatal)"
  # sim held-out, E || S
  dfchk "sim $nm"
  (cd $N/t31 && ./run31.sh $arm "MEARN=1 MFAIL=1 MUNK=1 NET=$nm NETCACHE=$T/cache_sim_$nm" E > $T/logs/run31_${arm}_E.log 2>&1) & pa=$!
  (cd $N/t31 && ./run31.sh $arm "MEARN=1 MFAIL=1 MUNK=1 NET=$nm NETCACHE=$T/cache_sim_$nm" S > $T/logs/run31_${arm}_S.log 2>&1) & pb=$!
  wait $pa; wait $pb
  grep -q "RUN31 $arm E DONE" logs/run31_${arm}_E.log && grep -q "RUN31 $arm S DONE" logs/run31_${arm}_S.log || fail "run31 $arm"
  log "run31 $arm E/S done"
  $PY diag33.py sim $nm $T/cache_sim_$nm E > res/diag_${nm}_sim_E.txt 2>&1 || fail "diag33 sim $nm"
  for st in E S; do $PY net33.py $st Be7f $N/t31/cache $nm $T/cache_sim_$nm > logs/net33_${nm}_$st.log 2>&1 || fail "net33 $nm $st"; done
  [ -f $N/t7t/res_net/sim_Be7f.json ] || (cd $N/t7t && $PY sim_eval7t.py Be7f photo_old photo_gen seq held real > $T/logs/simeval_Be7f.log 2>&1) || fail "sim_eval Be7f"
  (cd $N/t7t && $PY sim_eval7t.py $nm photo_old photo_gen seq held real > $T/logs/simeval_$nm.log 2>&1) || fail "sim_eval $nm"
  $PY $N/t29/fin29.py c3c $arm > res/fin29_$arm.txt 2>&1 || fail "fin29 $arm"
  for st in E S; do $PY $N/t31/fin31.py c3m3 $arm $st --twin c3c $arm > res/fin31_${arm}_$st.txt 2>&1 || fail "fin31 $arm $st"; done
  $PY rule33.py $arm $nm > logs/rule33_$arm.log 2>&1 || fail "rule33 $arm"
  log "RULE $arm: $(tail -1 res/rule33_$arm.txt)"
}

# ---- 2. train || Be7f diag (per-rec long chains)
dfchk train
($PY diag33.py twin Be7f $N/t19/cache_real c3c > res/diag_Be7f_twin.txt 2>&1) & pdiag=$!
train Bf33 ""
wait $pdiag
# ---- 3. evaluate
evalnet Bf33 bf33
# ---- 4. second training only under the HANDOFF condition
if $PY -c "import json,sys; sys.exit(0 if json.load(open('$T/res/sum33_Be7f_Bf33.json'))['_cond']['met'] else 1)"; then
  log "HANDOFF condition MET -> second training Bf33b (HN_W=6)"
  dfchk train2
  train Bf33b "HN_W=6"
  evalnet Bf33b bf33b
else
  log "HANDOFF condition not met -> no second training"
fi
log "Q33 DONE"; echo "Q33 DONE $(date +%T)" > logs/Q33.DONE
