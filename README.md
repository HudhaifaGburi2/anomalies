# Adaptive Anomaly Identification in Industrial IoT using MAML

Code, results and camera-ready paper for *An Adaptive Anomaly Identification in Industrial IoT Process using Model-Agnostic Meta-Learning (MAML)* (A. Nadeem, H. Gburi — ICBDAIA'27, Springer LNCS).

| Path | Contents |
|---|---|
| `revision/paper.tex`, `refs.bib`, `figures/` | Camera-ready LNCS source (11 pages) |
| `revision/paper.pdf` | Compiled paper |
| `revision/response_to_reviewers.md` | Point-by-point response to the reviewers |
| `revision/paper_explained_ar.html` | Arabic explanation of every section, equation and result (open in a browser) |
| `submission/` | Upload-ready PDF and LaTeX zip |
| `scripts/10_maml_tcm_full.py` | Data, tasks, MAML / FOMAML / ProtoNet / pooled / fine-tune |
| `scripts/12_sota_baselines.py` | Isolation Forest, autoencoder, DevNet, ANIL, threshold metrics |
| `scripts/11_analyse.py`, `scripts/13_revision_analysis.py` | Statistics (Wilcoxon + Holm, bootstrap) and figures |
| `results/` | Tables (`11_tables.md`, `13_revision_tables.md`) and raw per-seed JSON (`runs/`) |

## Data
TCM steel tandem cold mill benchmark (Jakubowski et al., Zenodo [10.5281/zenodo.11469702](https://doi.org/10.5281/zenodo.11469702), CC BY 4.0). Download datasets 3–6 into `data/tcm/` (not tracked here).

## Rebuild the paper
```bash
cd revision && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```
