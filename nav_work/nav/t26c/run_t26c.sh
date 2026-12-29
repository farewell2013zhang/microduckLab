#!/bin/zsh
# t26c/run_t26c.sh SEED: copy of t21/run_t21.sh with t26c/runs and t26c movers (sidecar from TRK_LIVE; T26c uses t26c/trk_live26c.py for both arms).
# t21/run_t21.sh SEED: copy of t20/run_t20.sh (shebang on line 1) with output t21/runs and movers t21/mover_MV_sSEED.json. Header of t20 below.
# t20/run_t20.sh SEED: copy of t18/run_t18.sh with the SHEBANG ON LINE 1 (T20 finding: since t13a the copies had a comment above
# "#!/bin/zsh", so env ran them with /bin/sh (bash): "env $FOLLOW_ENV" passed only FOLLOW=1 and every T4/T5/DS/REV2 follow flag
# (FOLLOW_HEAD, FOLLOW_DROPSAFE, ...) was OFF in all T13a-T18 online runs). Output t20/runs, movers t20/, binary BIN (default target_t20),
# sidecar TRK_LIVE (default t18/trk_live17.py). FOLLOW_DM passes through the env (T20 drop margin / flip limit, needs FOLLOW_DROPSAFE).
# t13d/run_t13.sh SEED: copy of t13a/run_t13.sh (t13d/runs, t13d movers, sidecar t13d/trk_live13d.py with SHW/TRX/TRUST_IMPL). Orig: t13a/run_t13.sh SEED: copy of t11/run_t11.sh with t13a/runs, t13a movers, sidecar t13a/trk_live13.py (TRUST/ACQ/SHOLD pass through).
# t11/run_t11.sh SEED: design 055 T11 (copy of t9/run_t9.sh): output t11/runs, movers t11/, sidecar t11/trk_live11.py (vpy_t11; APP=llr:TAU appearance cue, default 0 = off).
# t9/run_t9.sh SEED: design 055 T9 (copy of t8/run_t8.sh): output t9/runs, mover t9/mover_l_sSEED.json, sidecar t9/trk_live9.py
# (vpy_t9; F1 via FIX=epi:mean:0.1:touch=T[b], F2 via REAL_AIM=bbox REAL_AIM_PULL; both off by default = T8 t8r path).
# t8/run_t8.sh SEED: design 055 T8 formal eval (copy of t7o/run_t7o.sh): output t8/runs, mover t8/mover_l_sSEED.json, FOLLOW_REAL=1
# sidecar t8/trk_live8.py (h2 with T7s speed path: vpy_t7s3 FAST_FIX=2 FAST_NET=1 VPY_THREADS=2); final retreat score t8/score_retreat_8.py.
# t7o/run_t7o.sh SEED: design 055 T7o (copy of t7/run_t7.sh): binary target_t7o, output t7o/runs. FOLLOW_REAL=1 (exported
# env) starts the real tracker sidecar t7o/trk_live.py (net Be7f + epi + vcore NetTracker t7h build; FIX / NET / COAST_*
# from the env, defaults below = the T7h best h2) and vnav-twin follows its output (follow.rs Real). Frames recorded (REC=1)
# for the offline score. FOLLOW_RETREAT_STAND passes through.
# t7/run_t7.sh SEED: design 055 T7 offline recording (copy of t6r/run_t6r.sh): binary target_t7 (LOG_CAMSYNC=1), output t7/runs,
# camera frames saved by t7/rec_cam.py into t7/runs/TAG_frames (REC=0: no recorder). Default FOLLOW_HALF=22.5 (t7a config).
# t6r/run_t6r.sh SEED: design 055 T6r (copy of t6z/run_t6z.sh): binary target_t6r, output t7/runs; FOLLOW_RETREAT_MEM / FOLLOW_RM_* pass through the environment; t6r/score_retreat.py --draw at the end.
# t7s/run_t7s.sh SEED: design 055 T7s (copy of t6s/run_t6s.sh): binary target_t7s, output t7s/runs; FOLLOW_HALF / FOLLOW_STRAT / FOLLOW_ST_* / FOLLOW_HUB pass through the environment.
# t6s/run_t6s.sh SEED: design 055 T6s (copy of t5b/run_t5b.sh): binary BIN (default target_t7s), output t6s/runs; DS=1 (default) -> FOLLOW_DROPSAFE=1. Other FOLLOW_DS_* / FOLLOW_GLANCE / FOLLOW_HEADSAFE / TOFDBG pass through the environment.
# t5b/run_t5b.sh SEED: design 055 T5b (copy of t5/run_t5.sh): binary BIN (default target_t7s), output t5b/runs. Same flags as t5d with T5REV=1
# default here, FOLLOW_SCAN off by default (review: it never ran), REV2=1 -> FOLLOW_REV2=1 (review fixes); T5b flags: PV=1 -> FOLLOW_PV=1 (predictive viewpoints, follow.rs) with its sub-flags passed through env.
# t5/run_t5.sh SEED: design 055 T5 (copy of t4/run_t4.sh): binary target_t5, output t5/runs; MV=l/u as T4 (t4/mover_MV_sSEED.json),
# MV=g = the lingering mover t5/mover_g_sSEED.json (t5/mover_linger.py). T5 flags on by default (T5=0: T4d behaviour =
# T4 flags + FOLLOW_RETREAT_TRACK=1 on the T5 binary): FOLLOW_SEARCH FOLLOW_SCAN FOLLOW_STAY FOLLOW_TOFCUE, with T5REV=1 the T4-review fix FOLLOW_HOLDPRES=1; FOLLOW_HEAD_CL (FHC=1) and FOLLOW_HEAD_FF 0.2 were tried (t5c) and are NOT default: worse, and one fall (t5c_l_s13).
# --- t4/run_t4.sh header: - run_g21S.sh (same flags) with binary target_t4, the scripted mover
# (DUCK_SIM_MOVER=t4/mover_MV_sSEED.json, MV=u unleashed T3 path / l leashed 5 m; unless MOVER=0) and FOLLOW (default 1; FOLLOW=0 = control, behaviour as before).
# No stress by default (STL=0 SG=0,0 SLAG=0 STI=0,0). EXPLORE_S default 600. Output t4/runs/TAG_MV_sSEED.*
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
s=$1; MV=${MV:-u}; tag=${TAG:-t5a}_${MV}_s${s}
D=$N/t26c/runs; mkdir -p $D
export DUCK_SIM_START=$($PY $N/e/start.py $s)
if [ "${MOVER:-1}" = "1" ]; then if [ "$MV" = "g" ]; then export DUCK_SIM_MOVER=$N/t5/mover_g_s$s.json; else export DUCK_SIM_MOVER=$N/t26c/mover_${MV}_s$s.json; fi; else unset DUCK_SIM_MOVER; fi
echo "start $DUCK_SIM_START mover ${DUCK_SIM_MOVER:-none} FOLLOW=${FOLLOW:-1}"; df -h / | tail -1
[ -f $D/$tag.jsonl ] && { echo "$tag exists, not overwriting"; exit 1; }
pgrep -f "^[^ ]*/target_t[0-9a-z]*/release/vnav-twin" >/dev/null && { echo "a vnav-twin is running, not starting a second twin"; exit 1; }
export CAM_STAMP_LOG=$D/stamps_${tag}.txt; rm -f $CAM_STAMP_LOG $D/$tag.cam.txt $D/$tag.floor.txt
$N/restart_cam.sh 2>&1 | tail -1
[ "${REC:-1}" = "1" ] && $PY $N/t7/rec_cam.py $D/${tag}_frames > $D/$tag.rec.log 2>&1 &
if [ "${FOLLOW_REAL:-0}" = "1" ]; then
  env FIX=${FIX:-epi:mean:0.1} NET=${NET:-Be7f} COAST_H=${COAST_H:-1} COAST_CONF=${COAST_CONF:-6} COAST_YOUNG=${COAST_YOUNG:-2} COAST_OFF=${COAST_OFF:-4} COAST_VDECAY=${COAST_VDECAY:-0.85} FAST_FIX=${FAST_FIX:-2} FAST_NET=${FAST_NET:-1} VPY_THREADS=${VPY_THREADS:-2} REAL_AIM=${REAL_AIM:-point} REAL_AIM_PULL=${REAL_AIM_PULL:-0.5} APP=${APP:-0} TRUST=${TRUST:-0} ACQ=${ACQ:-0} SHOLD=${SHOLD:-0} SHW=${SHW:-0} TRX=${TRX:-0} TRUST_IMPL=${TRUST_IMPL:-rs} VPY_DIR=${VPY_DIR:-$N/t13d/vpy_t13d} \
    $PY ${TRK_LIVE:-$N/t18/trk_live17.py} $D/$tag.live.jsonl > $D/$tag.live.log 2>&1 &
  echo "trk_live started (FIX=${FIX:-epi:mean:0.1} NET=${NET:-Be7f} COAST_H=${COAST_H:-1} COAST_CONF=${COAST_CONF:-6} COAST_YOUNG=${COAST_YOUNG:-2} COAST_OFF=${COAST_OFF:-4} COAST_VDECAY=${COAST_VDECAY:-0.85} REAL_HINT=${REAL_HINT:-1} REAL_AIM=${REAL_AIM:-point})"
  sleep 8
fi
FLOOR_THING=1 FLOOR_OUT=$D/$tag.floor.txt $PY $N/g11/vmh_live.py $D/$tag.jsonl $CAM_STAMP_LOG $D/$tag.cam.txt 0.72 > $D/$tag.vmh.log 2>&1 &
echo '{"explore": true}' > $D/g_explore.json
FOLLOW_ENV=()
[ "${FOLLOW:-1}" = "1" ] && FOLLOW_ENV=(FOLLOW=1)
# T4 behaviour flags (T4=0: all off = T3 behaviour on the T4 binary; single flags can be overridden)
if [ "${FOLLOW:-1}" = "1" ] && [ "${T4:-1}" = "1" ]; then
  FOLLOW_ENV+=(FOLLOW_HEAD=${FH:-1} FOLLOW_HOLDREL=${FHR:-1} FOLLOW_LEAK=${FLK:-1} FOLLOW_CLOSE=${FCL:-1} FOLLOW_VP2=${FV2:-1} FOLLOW_ROAD=${FRD:-1} FOLLOW_HEAD_BRG=${FHB:-1} FOLLOW_HEAD_FF=${FFF:-0.3} FOLLOW_LEAK_PERSIST=${FLP:-10} FOLLOW_RETREAT_TRACK=${FRT:-1})
  [ "${T5:-1}" = "1" ] && FOLLOW_ENV+=(FOLLOW_SEARCH=${FS:-1} FOLLOW_SCAN=${FSC:-0} FOLLOW_STAY=${FST:-1} FOLLOW_TOFCUE=${FTC:-1} FOLLOW_HOLDPRES=${FHP:-${T5REV:-1}} FOLLOW_HEAD_CL=${FHC:-0})
fi
[ "${PV:-0}" = "1" ] && FOLLOW_ENV+=(FOLLOW_PV=1)
[ "${FOLLOW:-1}" = "1" ] && [ "${DS:-1}" = "1" ] && FOLLOW_ENV+=(FOLLOW_DROPSAFE=1)
[ "${FOLLOW:-1}" = "1" ] && [ "${REV2:-1}" = "1" ] && FOLLOW_ENV+=(FOLLOW_REV2=1)
BINP=$HOME/MicroduckLab/nav_work/${BIN:-target_t20}/release/vnav-twin; echo "binary $BINP mtime $(stat -f %Sm $BINP)"
echo "follow env: $FOLLOW_ENV"; env | grep -E "^(FOLLOW_PV_|FOLLOW_HALF|FOLLOW_STRAT|FOLLOW_ST_|FOLLOW_HUB|FOLLOW_DS_|FOLLOW_GLANCE|FOLLOW_HEADSAFE|TOF_|MAP_DROP|TOFDBG|NOGO_FILE|FOLLOW_RETREAT_MEM|FOLLOW_RM_|FOLLOW_RETREAT_STAND|FOLLOW_REAL|MOVER_TEX|REAL_)" 
env $FOLLOW_ENV LOG_CAMSYNC=1 FOLLOW_HALF=${FOLLOW_HALF:-22.5} EXPLORE_S=${EXPLORE_S:-600} ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03 SLAM_MH=1 SLAM_SCALE=1 SLAM_MH_CAM=1 CAM_MH_LIVE=$D/$tag.cam.txt EXPLORE_LOOK=1 EXPLORE_TRY=1 EXPLORE_TRY_GAP=${TRY_GAP:-0} SLAM_CAM_FLOOR=${CAMF:-1,3} CAM_FLOOR_LIVE=$D/$tag.floor.txt CAM_THING_KEEP=${KEEP:-2} EXPLORE_SMALL_UNREACH=${SU:-0} EXPLORE_LOOK_LAST=${LL:-1} EXPLORE_TIGHT_PREFER=${TP:-1} EXPLORE_TRY_CENTRE=${TC:-2} CAM_THING_RATIO=${CR:-0} EXPLORE_TRY_THING=${TT:-2} EXPLORE_TRY_CENTRE_FIX=${CF:-1} EXPLORE_REACH_FAR=${RF:-0.4} NAV_THING_LOCAL=${TL:-1} MAP_HIT_KEEP=${HK:-1} ESCAPE_SWEEP=${ES:-1} EXPLORE_TRY_MOVE=${TM:-0.3} EXPLORE_LOOK_OK=${LO:-1} EXPLORE_TRY_SIDE=${TS:-1} TURN_FREE=${TF:-1} STRESS_TOF_LOCAL=${STL:-0} MAP_HIT_CONFIRM=${HC:-0.5} EXPLORE_TRY_EXIT=${TE:-1} YAW_SCALE_EST=${YE:-1} YAW_EST_RETRO=${YR:-1} LOOP_RETURN_MAX=${LRX:-12} TILT_EST=${TIE:-0.02} EXPLORE_TRY_TURN=${TTN:-1} MAP_HIT_EVID=${HE:-0} STRESS_GYRO=${SG:-0,0} STRESS_LAG_MS=${SLAG:-0} STRESS_TILT=${STI:-0,0} LOG_TOF=1 EXPLORE=1 $HOME/MicroduckLab/nav_work/${BIN:-target_t20}/release/vnav-twin $D/g_explore.json $D/$tag.jsonl 2>$D/$tag.err | grep -v "^goal" | tail -4
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
wait
echo "== $tag: $(wc -l < $D/$tag.cam.txt) camera rows"
$PY $N/t8/eval_explore_8.py $D/$tag.jsonl $D/${tag}_cov.png 2>&1 | tail -15
[ "${FOLLOW:-1}" = "1" ] && $PY $N/t7s/score_follow.py $D/$tag.jsonl 2>&1 | tail -200
$PY $N/t8/score_retreat_8.py --draw $D/$tag.jsonl 2>&1 | tail -20
