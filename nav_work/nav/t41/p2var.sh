#!/bin/bash
# p2var.sh VAR P1DIR JSON TAG... : pass2 only (reuse pass1) + eval
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t41; P=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
V=$1; D=$2; J=$3; shift 3; mkdir -p out/$V
for t in "$@"; do ln -sf ../$D/$t.p1.npz out/$V/$t.p1.npz; LAB41="$J" $P lab41.py twin $t out/$V 2>&1 | grep pass2; done
REDO=1 NDRAW=0 $P eval41.py $V out/$V "$@" 2>&1 | grep "lab "
