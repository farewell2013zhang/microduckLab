#!/bin/zsh
# run the replay on the variants; at most 2 in parallel
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
B=/Users/samsung-pc/MicroduckLab/nav_work/target_t1/release/target_replay
for s in 8 9 10 11 12 13; do
  for v in lag tof b2 real; do
    $B t1/check/out/${v}_s$s.jsonl g/x3_s${s}L3.jsonl.slam.grid t1/check/out/${v}_s$s.est.jsonl 2>/dev/null &
    TGT_NEG=0 $B t1/check/out/${v}_s$s.jsonl g/x3_s${s}L3.jsonl.slam.grid t1/check/out/${v}_s$s.est0.jsonl 2>/dev/null; wait
  done
  $B t1/x3_s${s}_t$s.jsonl t1/check/out/empty_s$s.grid t1/check/out/nomap_s$s.est.jsonl 2>/dev/null &
  $B t1/check/out/real_s$s.jsonl t1/check/out/empty_s$s.grid t1/check/out/realnomap_s$s.est.jsonl 2>/dev/null; wait
done
