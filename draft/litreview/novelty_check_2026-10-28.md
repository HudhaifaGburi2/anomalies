# Novelty check: meta-learning / few-shot learning on TCM or tandem cold-mill data (2026-10-28)

Claim in the paper (Related Work): "To our knowledge, no published work applies few-shot learning or meta-learning to the TCM benchmark or other tandem cold-mill data or evaluates transfer to faults at unseen stands or to unseen fault categories."

## 1. Works citing the TCM dataset or paper (OpenAlex + Semantic Scholar)

- **Frontiers paper:** Jakubowski et al., Front. Artif. Intell. 2026, doi 10.3389/frai.2026.1770922. 3 citing works:
  - Wojak-Strzelecka, Bobek, Pashami, Nalepa (2026, SSRN 10.2139/ssrn.7070753): streaming anomaly detection with domain adaptation and domain-shift detection. Not meta-learning or few-shot.
  - Apeiranthitis et al. (2026, Electronics 15:4224): realism of public bearing vibration datasets. Not applicable.
  - Falade et al. (2026, IJSRM): leakage-aware temporal features, unseen-machine validation. Not meta-learning.
- **Zenodo dataset:** doi 10.5281/zenodo.11469702. 1 citing work:
  - Ning et al. (2026, Metall. Mater. Trans. B): continuous casting anomaly identification. Not meta-learning and not TCM experiments.
- Semantic Scholar does not index the Zenodo DOI.

## 2. Keyword searches (OpenAlex titles and abstracts, arXiv API, web)

Queries: "tandem cold mill" with meta-learning or few-shot; "cold rolling" with meta-learning or anomaly; "rolling mill" with model-agnostic meta-learning or few-shot; TCM benchmark steel predictive maintenance. None of them returned a paper applying meta-learning or few-shot learning to TCM or tandem cold-mill process data.

Nearest neighbours (different data, so no conflict):
- **MMDAN (2025, Eng. Res. Express, doi 10.1088/2631-8695/ae31ce):** few-shot meta-learning for cross-domain fault diagnosis on CWRU and an "RM" vibration dataset. This is equipment vibration, not cold-mill process data.
- **Peng et al. (2022, Entropy 25:83):** domain adaptation for faults on a hot-rolling mill test rig (gearbox and bearings). Not meta-learning, not cold mill.
- **Bearing MAML and OC-MAML papers:** already cited or represented in the paper.

## Verdict

No conflicting prior work was found, so the novelty claim stands as worded.

Caveat: Google Scholar itself cannot be queried automatically, because it blocks scripted access. OpenAlex and Semantic Scholar cover most of what Scholar indexes, but a 2-minute manual check of "Cited by" on Scholar for the Frontiers paper is still recommended.

## Follow-up the same day

- **Citation counts for the Frontiers paper:**
  - Dimensions (the source Frontiers uses for its citation count) gives 4.
  - Crossref gives 3.
  - OpenAlex gives 3; the 4th is presumably the Ning et al. paper, which OpenAlex links to the dataset DOI.
  - Semantic Scholar gives 2.
  - None of these citing works uses meta-learning or few-shot learning.
- **Google Scholar:** it returned its anti-robot page to automated access, so it could not be queried directly.
- **arXiv 2603.18032 (Wojak-Strzelecka et al.):** the record matches the reference. Its abstract describes a "data stream from the steel factory", so the paper's sentence was reworded to "steel-factory data streams".
- **Hospedales et al. survey:** Semantic Scholar gives IEEE TPAMI volume 44, pages 5149–5169; OpenAlex gives issue 9. The reference is now verified.
