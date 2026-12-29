#!/bin/zsh
# step D on explored maps (23 <- 21, 24 <- 22), then the same goals on map_s12L2 (run_d2) and the control (run_b)
for L in 1 2 3; do zsh /private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/run_dx.sh 23 $L /private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/e/ex_s21_L${L}_f1; zsh /private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/run_dx.sh 24 $L /private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/e/ex_s22_L${L}_f1; done
cd /private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav; for s in 23 24; do for L in 1 2 3; do zsh run_d2.sh $s $L F3; done; done
for s in 23 24; do for L in 1 2 3; do zsh run_b.sh $s $L; done; done
