#!/bin/zsh
# blocks until no trk_r19 / rp19 process is left (pattern assembled here so this script's own command line never matches)
P="trk_r1""9.py|rp1""9.sh"
while pgrep -f "$P" >/dev/null; do sleep 60; done
echo WAIT19 DONE $(date +%T)
