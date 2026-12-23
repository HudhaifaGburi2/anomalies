#!/bin/bash
# Revision runs of scripts/12_sota_baselines.py (6 workers x 2 threads).
cd /home/hg/Desktop/research/Maml-anomly
xargs -P 6 -L 1 bash -c '.venv/bin/python -I -u scripts/12_sota_baselines.py data "$@" --threads 2 > "${@: -1}.txt" 2>&1; echo "finished $*" >> results/runs/sota_progress.log' _ < results/runs/sota_jobs.txt
echo ALLDONE >> results/runs/sota_progress.log
