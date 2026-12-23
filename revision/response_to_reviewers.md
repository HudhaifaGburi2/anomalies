# Response to Reviewers — Minor Revision

**Paper:** An Adaptive Anomaly Identification in Industrial IoT Process using Model-Agnostic Meta-Learning (MAML)
**Authors:** Adnan Nadeem, Hudhaifa Gburi

We thank the reviewers for their constructive comments. All of them were addressed in the revised manuscript, which now uses the Springer LNCS LaTeX template and is 11 pages long. All new experiments use the same held-out faults, query sets and fixed support sets as the original submission. When we retrained MAML, the pooled network and fine-tuning for the new metrics, the AUPRC values of the original Table 1 were reproduced exactly.

---

**Comment 1. Clarify the contribution and objectives, within the scope of AI and data science.**

The Introduction now frames the task in data-science terms: it is a few-shot, extremely imbalanced learning problem under a shift of the anomaly distribution.

A new **Objectives** paragraph states the research question and three objectives:
- **O1:** formulate adaptive anomaly identification on multivariate IIoT data as a meta-learning problem, with protocols that separate new variations of faults from new categories.
- **O2:** quantify what MAML adds over unsupervised, weakly supervised, transfer-learning and other meta-learning detectors.
- **O3:** identify the data-representation and task-design choices that make meta-learning work.

A separate **Contributions** paragraph lists (i)–(iv). The Conclusion now answers O1–O3 explicitly.

**Comment 3. Justify the methods and compare with baseline or state-of-the-art approaches.**

Section 4 has a new **Design rationale** paragraph. It gives three properties of the problem that motivate MAML and maps each family of baselines to the hypothesis it tests.

We added four state-of-the-art methods, all run with 10 seeds under the identical paired protocol (Eq. 9 for DevNet):
- Isolation Forest
- a deep autoencoder, the detector family previously used on cold-rolling data
- DevNet, a weakly supervised detector that learns from a few labelled anomalies
- ANIL, a meta-learning method that adapts only the output layer

The comparison therefore covers ten baselines in four families: label-free, per-task supervised, transfer learning and meta-learning. The new results are in Table 1, Table 2 and Fig. 1. MAML remains the best learned detector for new fault categories at K = 5. It significantly beats fine-tuning, FOMAML, ANIL, ProtoNet, Isolation Forest and the autoencoder, and is numerically better than DevNet. We report honestly that ANIL is best when a known fault appears at a new stand.

**Comment 4. Report results with suitable metrics, tables and figures, and discuss their robustness.**

- **Metrics:** besides AUPRC and AUROC, we now report two threshold metrics (Eq. 4): the best F1 score and the recall at a 1% false-alarm rate (Table 2).
- **Statistics:** Wilcoxon tests with Holm correction over all ten comparisons, 95% intervals over seeds, and bootstrap 95% intervals over faults.
- **Figure:** Fig. 1 adds per-fault paired differences (panels c and d).
- **Robustness:** a new paragraph, *Threshold metrics and robustness*, covers variation across seeds (AUPRC 0.900–0.938) and across faults. It also gives each method's worst-case gap to the best method on any fault: MAML 0.073, the smallest of all eleven methods.
- **Ablation:** the ablation is kept.

**Comment 5. Expand the discussion: implications and limitations (data quality, sample size, generalizability).**

Section 6 now has:
- an **Implications** paragraph for practitioners: a staged, human-in-the-loop deployment in the sense of Industry 5.0;
- a paragraph of implications for data science: how task design causes memorisation, why permutation-based task augmentation may transfer, and why label-free and pooled baselines are needed;
- a structured **Limitations** paragraph with three parts: data quality (simulated data, missing real-world noise and label errors, normalisation, drift, and test-set thresholds), sample size (15 faults, three categories, model sharing within folds), and generalisability (one benchmark, symmetric stands, static features, hyperparameters chosen on the same benchmark).

**Comment 6. Add recent references (2022–2026), more than 15 in total.**

The reference list has 31 entries, 22 of them published in 2022–2026. Examples:
- surveys of deep predictive maintenance, small-data prognostics and time-series anomaly detection (2024–2025);
- human-centric AI for Industry 5.0 (2022, 2025);
- weakly supervised anomaly detection (KDD 2023);
- evaluation metrics for anomaly detection (DMKD 2024);
- few-shot meta-learning fault diagnosis (2023, 2025);
- MAML for aerospace telemetry (2026).

Every reference was checked against Crossref, arXiv or DataCite.

**Comment 7. Use the equation editor and number all equations.**

All displayed mathematics is typeset with LaTeX math environments and numbered (Eqs. 1–10). We added equations that were previously described only in words: the summary inputs, AUPRC and the threshold metrics, the weighted loss, the stand permutation, the DevNet deviation loss and the ProtoNet score. Each equation was checked against the code that produced the results.

**Comment 8. Use the Springer LNCS single-column template, within 11 pages.**

The paper uses the unmodified official `llncs.cls` and `splncs04.bst` classes and is exactly 11 pages including references. All fonts are embedded and the build has no warnings.
