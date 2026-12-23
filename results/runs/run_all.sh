#!/bin/bash
# Runs every job line of jobs.txt with 4 workers (each ~0.55 GB RAM, 2 threads).
cd /home/hg/Desktop/research/Maml-anomly
xargs -P 4 -L 1 bash -c '.venv/bin/python -I -u scripts/10_maml_tcm_full.py data "$@" --threads 2 > "${@: -1}.txt" 2>&1; echo "finished $*" >> results/runs/progress.log' _ < results/runs/jobs.txt
echo ALLDONE >> results/runs/progress.log
