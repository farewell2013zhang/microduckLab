#!/bin/zsh
# t6s/after_a.sh: once batch A is done, rebuild target_t6s (log mtime) and run batch BC (cost separation + FOLLOW-off control)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
until grep -q "BATCH DONE" t6s/runs/batch_a.log; do sleep 20; done
while pgrep -f "^[^ ]*/target_t[0-9a-z]*/release/vnav-twin" >/dev/null; do sleep 10; done
(cd /Users/samsung-pc/MicroduckLab/vision-rs/vnav-twin && PATH=$HOME/.cargo/bin:$PATH cargo build --release --target-dir /Users/samsung-pc/MicroduckLab/nav_work/target_t6s 2>&1 | tail -1)
echo "binary mtime $(stat -f %Sm ../target_t6s/release/vnav-twin)"
R=""
for ms in l:8 u:8 l:9 u:9; do R="$R t6g0:$ms:FOLLOW_GLANCE=0"; done
for ms in l:8 u:8 l:9 u:9; do R="$R t6h0:$ms:FOLLOW_HEADSAFE=0"; done
R="$R t6x:u:11:FOLLOW=0"
echo "RUNS $R"
RUNS="$R" exec ./t6s/batch.sh
