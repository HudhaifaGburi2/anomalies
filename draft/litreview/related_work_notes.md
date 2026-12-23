# Related-work notes: Few-shot adaptive anomaly detection in steel manufacturing with MAML

Keys refer to `references.json` / `references_lncs.txt`. There are 47 entries; 45 are verified against a primary or registry source (Crossref DOI record, PMLR/NeurIPS/JMLR/arXiv page metadata, ICLR virtual poster page, Zenodo API, EC page). Two are flagged UNVERIFIED for missing fields only: `hospedales2021survey` (volume/pages) and `lu2020scene` (LNCS volume).

Checked on 2026-10-21.

---

## 1. MAML and gradient-based meta-learning
MAML [finn2017maml] learns an initialisation that reaches good performance on a new task after a few gradient steps. Its second-order meta-gradient is costly, so first-order approximations and Reptile were proposed [nichol2018firstorder]. MAML is also known to be unstable and sensitive to hyperparameters, which motivated MAML++ fixes such as per-step learning rates and multi-step loss [antoniou2019maml]. ANIL [raghu2020anil] shows that much of MAML's benefit comes from reusing features rather than from rapid adaptation, which suggests checking which layers actually change in our 5-step inner loop. [hospedales2021survey] gives the general taxonomy.
**Gap:** nearly all of this work is evaluated on image or RL benchmarks. Second-order MAML versus FOMAML has rarely been compared on small tabular IIoT detectors where both the support set (K=1–10 faults) and the class balance are extreme.

## 2. Metric-based few-shot learning
Matching Networks introduced episodic N-way K-shot training [vinyals2016matching]. Prototypical Networks [snell2017proto] classify by distance to class means in an embedding space, and they are a strong, cheap baseline that needs no inner-loop optimisation.
**Gap / our use:** ProtoNets need no gradient steps at test time, so they are the natural non-gradient competitor to MAML. We test whether gradient adaptation beats a prototype when the "new class" is the same physical fault at a different stand.

## 3. Few-shot and meta-learned anomaly detection
OC-MAML [frikha2021ocmaml] changes MAML's episode sampling so that a detector adapts from a few *normal-only* samples. It is shown on time-series and CNC-milling sensor data. Several works use MAML to adapt to unseen anomaly classes or deployment contexts:
- FCAD, encrypted network traffic, few labelled anomalies of a new class [feng2021fcad].
- New video scenes [lu2020scene].
- Few-shot fast-adaptive anomaly detection on images [wang2022fsad].

Closed-form meta-learned one-class classifiers [iwata2021eigen] and deviation networks that use a few labelled anomalies without meta-learning [pang2019devnet] are alternatives.
**Gap:** none of these works targets multivariate process data from a multi-unit production line, where each fault is tied to a physical location. None studies how the structure of the meta-training tasks (which locations appear in training) controls transfer.

## 4. Memorisation and task augmentation in meta-learning
[yin2020memorization] show that when tasks are *not mutually exclusive*, a meta-learner can memorise a single function that solves all training tasks and skip adaptation altogether. Here, not mutually exclusive means the task can be inferred from the input alone. It then fails on new tasks. [rajendran2020metaaug] formalise meta-augmentation: adding randomness to the task-to-label mapping prevents both the base learner and the model from collapsing to trivial solutions. MetaMix / Channel Shuffle [yao2021metamix] are task-level augmentations against meta-overfitting.
**Gap that we fill:** our TCM tasks have exactly this non-mutually-exclusive structure. Each fault family is tied to a stand, and the stand-indexed features reveal which stand is faulty. Without augmentation, the meta-learner memorises where the training faults occur and fails at unseen stands. Stand-permutation augmentation is a physically motivated meta-augmentation in the sense of Rajendran et al.: it permutes the per-stand feature blocks so that the fault's location must be inferred from the support set. To our knowledge, our paper is the first to diagnose and fix the memorisation problem in industrial fault detection.

## 5. Few-shot and meta-learning fault diagnosis in industry
Most meta-learning fault-diagnosis work targets rotating machinery:
- MAML for bearing faults that generalises to new artificial faults [zhang2021bearingmaml].
- Bearings under complex working conditions [li2021metabearing].
- Task-sequencing meta-learning [hu2022tsml].
- Metric meta-learning for early bearing fault detection [song2024efd].
- MAML-based pump anomaly detection [zou2023pump].

Process-industry work is scarcer. MAML on Tennessee Eastman and power-supply multivariate data [li2025mvmt] and meta-learned adaptation of welding anomaly monitoring to new process configurations [meng2023welding] come closest to our setting. Surveys [feng2022metasurvey, zhang2022smallimbalanced] name cross-domain few-shot transfer and data scarcity as open problems.
**Gap:** the inputs are usually vibration signals and the problem is multi-class diagnosis. These papers do not analyse the task-construction failure mode (memorisation), and none addresses steel rolling.

## 6. Anomaly detection and predictive maintenance in IIoT
Classic [chandola2009survey] and deep-learning [pang2021deepad] surveys define the anomaly-detection setting. Pang et al. specifically name learning from a few labelled anomalies and generalising to novel anomalies as open challenges. Time-series reviews and benchmarks [blazquez2021tsad, schmidl2022tseval] show that no unsupervised detector dominates across datasets. PdM reviews [zonta2020pdm, serradilla2022dlpdm, liso2024industry40ad] stress how scarce labelled failure data is in Industry 4.0.
**Gap:** deployed detectors in plants are mostly unsupervised, or supervised per fault with abundant labels. The practical middle ground is barely covered: a handful of labelled faulty coils from maintenance logs, and a detector that must adapt quickly to them.

## 7. TCM benchmark and steel-rolling anomaly detection
The TCM benchmark [jakubowski2024tcmdata] contains six synthetic datasets from a physics-based model of a 5-stand tandem cold mill. Each has about 20k coils and 51 features, with 4 anomaly types (reduction, work roll, bearing, electric) giving 16 stand-specific labels; datasets 5–6 include data drift. The peer-reviewed data report [jakubowski2026frontiers] benchmarks only unsupervised batch and online detectors (AE, PCA, IForest, LODA, OCSVM, HBOS, K-means, HST, online OCSVM) with F1, AUCPR, AUCROC and G-mean. It states that performance is "far from perfect" on the harder sets. The same group evaluated explainable unsupervised AD on synthetic cold-rolling data [jakubowski2024iccs] and on real cold-rolling degradation data [jakubowski2022sensors]. They also published on hot rolling [jakubowski2021dsaa] and on physics-informed roll-wear prediction [jakubowski2022rollwear]. Classical rolling-mill monitoring uses multivariate statistical fault diagnosis [ma2017hsm]. The closest adaptation work on steel data, changepoint detection plus supervised domain adaptation on a cold-rolling stream [wojak2026shift], uses a *different, four-stand* simulator.
**Gap:** no published work on TCM uses labelled few-shot adaptation, meta-learning, or transfer across stands or fault categories.

## 8. Industry 4.0 / 5.0 framing
The European Commission's Industry 5.0 report [breque2021industry50] adds human-centricity, resilience and sustainability to Industry 4.0's technology focus. [xu2021industry50] and [leng2022industry50] give the academic view, in which Industry 5.0 systems must adapt quickly to new conditions and keep humans in the loop.
**Our angle:** a detector that a maintenance engineer can adapt with 1–10 labelled coils supports a human-in-the-loop, resilient Industry 5.0 workflow. New faults are added through a few expert labels instead of a full retraining campaign.

## 9. Statistical evaluation
[demsar2006stats] recommends the Wilcoxon signed-rank test, which is non-parametric, for comparing two methods over multiple datasets or tasks. Our analogue is the paired comparison across held-out fault labels and seeds. With about 5% faults, ROC curves can look misleadingly good. [saito2015prc] argue that PR curves and AUPRC are more informative under imbalance, and [davis2006prroc] establish the PR–ROC relationship and the interpolation caveats for AUPRC.
**Our use:** AUPRC is the primary metric and AUROC is secondary. Paired Wilcoxon tests compare MAML with each baseline per task.

## 10. Classic unsupervised baseline
Isolation Forest [liu2008iforest] is the standard label-free baseline. It is also one of the TCM authors' baselines [jakubowski2026frontiers], so citing it ties our label-free max-|z| baseline to the benchmark's published numbers.

---

## Closest prior works and how we differ

| Prior work | What they do | How our setup differs |
|---|---|---|
| **Jakubowski et al. 2026 [jakubowski2026frontiers], 2024 [jakubowski2024iccs]** (the only published uses of the TCM / synthetic cold-rolling data) | Unsupervised batch/online AD + XAI on TCM; all anomalies pooled; AE best. | We use the same benchmark but a **supervised few-shot** protocol, with one task per fault label (16 labels). We adapt with K=1/5/10 labelled faulty coils and test on unseen stands or unseen fault categories. They report no few-shot, meta-learning or cross-stand transfer results (checked in the Frontiers full text). |
| **Frikha et al. 2021 OC-MAML [frikha2021ocmaml]** | MAML adapted to few-shot *one-class* classification; CNC-milling sensor data. | Their support set is normal-only; ours is K labelled *faulty* coils plus normal coils. We transfer across physical locations (stands) and fault categories in a multi-unit process. We identify and fix the memorisation failure, which they do not study. |
| **Zhang et al. 2021 [zhang2021bearingmaml]** (and other bearing MAML works [li2021metabearing, song2024efd, zou2023pump]) | MAML/meta-learning for multi-class fault diagnosis from vibration signals; transfer to new artificial faults or conditions. | Our input is tabular process data (51 coil-level features), and each task is binary fault vs normal. Our tasks are **non-mutually-exclusive** because the same fault family appears at different stands, which creates the Yin et al. memorisation problem; we solve it with stand-permutation augmentation. |
| **Meng et al. 2023 [meng2023welding]** | Meta-learning to adapt welding anomaly monitoring to unseen process *configurations*. | Closest analogue to "new stand". However, it is a different process (ultrasonic welding) with no multi-unit layout and no permutation symmetry. It has no memorisation analysis and no comparison of first- vs second-order MAML vs ProtoNets. |
| **Li et al. 2025 MVMT [li2025mvmt]**; **Feng et al. 2021 FCAD [feng2021fcad]** | MAML on multivariate process data (Tennessee Eastman), and MAML for unseen anomaly classes (network traffic). | Same "unseen category from few labels" goal. They have no spatial/location structure in the tasks and no task-augmentation analysis, and neither is from steel or rolling. |
| **Wojak-Strzelecka et al. 2026 [wojak2026shift]** | Changepoint detection + supervised domain adaptation + XAI for cold-rolling data streams. | Uses a different 4-stand simulator. It is domain adaptation, not meta-learning or few-shot, and it targets domain shift rather than new fault types. |

**Defensible novelty claim.** As far as our searches reached, we did not find any prior work that (i) applies meta-learning or few-shot learning to the TCM benchmark or to tandem cold-mill data, or (ii) shows that location-tied industrial fault tasks trigger the meta-learning memorisation problem and that a physically motivated (stand-permutation) meta-augmentation resolves it. Frame (ii) as an application and empirical confirmation of Yin et al. / Rajendran et al. in an industrial setting, not as a new augmentation theory.

Suggested phrasing: "To the best of our knowledge, this is the first study of meta-learned few-shot fault detection on the TCM benchmark, and the first to show that location-specific industrial fault tasks induce the memorisation problem of [yin2020memorization], which stand-permutation meta-augmentation [rajendran2020metaaug] resolves."

---

## Novelty check: TCM + meta-learning searches (2026-10-21)

Web searches (WebSearch tool):
1. `meta-learning OR MAML OR few-shot "tandem cold mill" anomaly detection`: no hit mentions a tandem cold mill.
2. `"TCM: Benchmark Datasets for Predictive Maintenance in Steel Manufacturing"`: found only the Frontiers 2026 data report, the GitHub repo and the Zenodo record.
3. `"zenodo.11469702" OR "Anomaly-TCM" OR "tcm5_dataset" anomaly detection`: no third-party papers; only the dataset authors' 2023 slide deck.
4. `Jakubowski Bobek Nalepa synthetic tandem cold mill anomaly dataset paper 2024`: ICCS 2024 paper and slides; nothing on meta-learning.
5. `rolling mill fault diagnosis meta-learning few-shot`: rolling *bearing* papers only; no rolling-*mill* papers.
6. `cold rolling few-shot fault detection model-agnostic meta-learning steel strip`: no paper combines cold rolling with MAML.
7. `meta-learning few-shot anomaly detection steel industry blast furnace OR hot rolling OR strip`: only image-based strip-surface few-shot defect detection (not process data, not MAML) and the welding meta-learning paper.
8. `meta-learning few-shot fault diagnosis industrial process Tennessee Eastman journal MAML prototypical`: TE-based MAML [li2025mvmt]; not steel.

Citation sweeps (Semantic Scholar Graph API, `/paper/DOI:<doi>/citations`):
- 10.3389/frai.2026.1770922 (TCM data report): 2 citing papers, a bearing-dataset realism study and leakage-aware temporal features. Neither uses meta-learning on TCM.
- 10.1007/978-3-031-63775-9_24 (ICCS 2024): 2 citing papers, an XAI materials framework and an ICS-security survey. Neither is relevant.
- 10.3390/s22010291 (Sensors 2022): 56 citing papers, all scanned by title. None is meta-learning or few-shot on rolling-mill data.

Primary documents read:
- Frontiers 2026 full text: no mention of few-shot, meta-learning or cross-stand transfer.
- Jakubowski 2025-03-27 slide deck (geist.re): future work mentions "using data from process simulation as a prior step to actual training (by applying transfer learning)". This is sim-to-real transfer and not yet published. Cite it as motivation only if needed, and note that a sim-to-real transfer paper by this group may appear.
- arXiv 2603.18032 PDF: a 4-stand simulator, not TCM.

**Result: no prior MAML, meta-learning or few-shot work on the TCM benchmark or on tandem cold-mill data was found.** Limitations: Google Scholar and Scopus were not queryable from this environment, and DBLP and OpenReview were behind bot challenges. Re-run a Google Scholar "cited by" check on the Zenodo DOI and the Frontiers paper before submission.

---

## Items to fix before camera-ready
- `hospedales2021survey`: confirm volume/issue/pages on IEEE Xplore (doc 9428530). Crossref has only the 2021 early-access record.
- `lu2020scene`: confirm the ECCV 2020 LNCS volume number on SpringerLink.
- `nichol2018firstorder`, `iwata2021eigen`, `wojak2026shift` are arXiv-only. Check whether the latter two now have peer-reviewed versions.
- `meng2023welding`: the abstract content comes from institutional summaries, while the bibliographic fields are Crossref-verified. Skim the paper before citing specific claims.
- The TCM dataset record lists Jakubowski, Bobek and Nalepa as creators. Stanisz is a co-author of the ICCS/Sensors/DSAA papers but not of the dataset, so do not add him to the dataset citation.
