#!/bin/zsh
# blocks until no trk_r20 / rp20 process is left (pattern built so this script never matches itself)
P="trk_r2""0.py|rp2""0.sh"
while pgrep -f "$P" >/dev/null; do sleep 30; done
echo WAIT20 DONE $(date +%T)
