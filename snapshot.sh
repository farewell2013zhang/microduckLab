#!/bin/zsh
# Baseline snapshot: stage code, docs, summary results and run logs (no data/out/videos/images).
# Usage: ./snapshot.sh "message"   (commit only when the working baseline changes)
cd ${0:A:h}
L=$(mktemp)
find nav_work/nav vision-sim -type f -size -1000k \
  -not -path "*/out/*" -not -path "*/data/*" -not -path "*/sets/*" -not -path "*/__pycache__/*" -not -path "*cache*" -not -path "*/videos/*" -not -path "${EXCL:-/none/}*" \
  \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.toml" -o -name "*.log" \
     -o \( \( -path "*/res/*" -o -name "*DONE*" -o -name "*summary*" -o -name "*SUMMARY*" \) \( -name "*.txt" -o -name "*.json" \) \) \) > $L
git add .gitignore snapshot.sh
git add --pathspec-from-file=$L
rm -f $L
git commit -q -m "$1" && git log --oneline -1
