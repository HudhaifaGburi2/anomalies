TITLE: Few-Shot Adaptive Anomaly Detection for Predictive Maintenance in Steel Cold Rolling with Model-Agnostic Meta-Learning

AUTHOR: [Author names and ORCIDs to be added]

ADDRESS: [Affiliations and e-mail addresses to be added]

ABSTRACT: The Industrial Internet of Things (IIoT) integrates IoT sensors with AI models to manage industrial equipment effectively. This approach enables efficient process management, including predictive maintenance, manufacturing oversight, flexible supply chain operations, and real-time data sharing. However, despite the benefits, deploying IIoT poses several challenges, particularly in monitoring and identifying anomalies in manufacturing processes. In this paper, we focus on the scenario of predictive maintenance within the steel manufacturing industry. We examine the effectiveness of applying advanced AI models to IoT sensor data for the adaptive detection of anomalies in manufacturing processes. Our proposed methodology not only trains the model to detect anomalies but also allows it to adapt to new types and variations of anomalies from a few labelled examples. We utilize the publicly available TCM steel tandem cold mill predictive maintenance dataset, which consists of 51 features. After expressing each coil's measurements relative to the normal behaviour of its product, we train a neural-network detector with Model-Agnostic Meta-Learning (MAML) on four categories of anomalies, treating each fault type as a separate learning task. On fault categories never seen in training, the meta-learned detector reaches an AUPRC of 0.92 from five labelled examples, outperforming fine-tuning of a conventionally trained network (0.89), and a single gradient step taking milliseconds on a CPU already suffices. For known categories at an unseen stand, a stand-permutation augmentation yields detection above 0.98 with little need for adaptation, and with ten or more examples simpler models suffice.

KEYWORDS: Industrial Internet of Things, Predictive Maintenance, Anomaly Detection, Meta-Learning, MAML, Few-Shot Learning, Steel Manufacturing.

# Introduction

The Industrial Internet of Things (IIoT) connects machines, sensors and control systems so that process data can be collected and analysed continuously [@xu2021industry50; @leng2022industry50]. In Industry 4.0 this data mainly serves automation and efficiency; the Industry 5.0 agenda adds resilience and a human-centric role for AI, in which models support operators rather than replace them [@breque2021industry50; @xu2021industry50]. Predictive maintenance is one of the most valuable uses of IIoT data: detecting abnormal process behaviour early avoids unplanned stoppages, scrap and damage to expensive equipment [@zonta2020pdm].

Steel cold rolling is a demanding case. A tandem cold mill reduces the thickness of a steel strip in several consecutive stands, each with its own rolls, bearings and drive motor. Faults such as a degraded bearing, a loss of motor efficiency or work-roll friction change forces, torques and power draws only slightly, and they can occur at any stand [@jakubowski2026frontiers]. Data-driven detectors trained on historical faults work well when the same faults reappear, but two practical problems remain. First, labelled faults are rare: a plant may record only a handful of examples of a new failure before it must be detected reliably. Second, the set of faults is not fixed: a known fault category can appear at a stand where it has not been seen before, and entirely new categories can appear after a change of equipment or operating regime. A detector that cannot adapt quickly to such *new variations of anomalies* must be retrained from scratch, which is slow and needs data that does not yet exist.

Meta-learning addresses exactly this regime. Instead of learning one detector, a meta-learner practises on many related tasks how to become a good detector from a few examples [@hospedales2021survey]. Model-Agnostic Meta-Learning (MAML) [@finn2017maml] learns an initialisation of the network weights from which a few gradient steps on a small labelled support set yield a task-specific model. Its model-agnostic nature and its gradient-based adaptation make it a natural fit for industrial settings, where a deployed detector should be updated on site, in milliseconds, when a new fault has been confirmed by an engineer.

In this paper we study MAML for adaptive anomaly detection in a tandem cold mill, using the public TCM benchmark [@jakubowski2026frontiers]. We define each fault type as a separate task and evaluate adaptation to fault types that were never seen during training, under two protocols: a new variation of a known fault category (the same fault at an unseen stand) and an entirely new fault category. Our contributions are:

- A task formulation of mill fault detection for meta-learning, with product-relative inputs and two leave-out protocols that separate new variations from new categories of anomalies.
- Evidence that naive meta-training memorises *where* faults occur and fails on new stands, and that a physically motivated stand-permutation task augmentation removes this failure, in line with the memorisation problem described in the meta-learning literature [@yin2020memorization; @rajendran2020metaaug].
- A comparison of second-order MAML with first-order MAML, Prototypical Networks, pooled training with and without fine-tuning, a support-only classifier and a label-free deviation detector, over 10 random seeds with paired significance tests, sweeps over the number of labelled examples and adaptation steps, and ablations.
- A frank account of where meta-learning helps and where simpler methods are sufficient, which we consider necessary for a proof of concept intended for industrial use.

The rest of the paper is organised as follows. Section 2 reviews related work, Section 3 describes the data and the task formulation, Section 4 the method, Section 5 the experimental setup and Section 6 the results. Section 7 discusses limitations and Section 8 concludes.

# Related Work

## Anomaly Detection and Predictive Maintenance in IIoT

Anomaly detection has a long history in statistics and machine learning [@chandola2009survey], and deep models now dominate the field [@pang2021deepad]. In manufacturing, reviews of predictive maintenance in Industry 4.0 report a strong shift towards data-driven and deep-learning models, but also stress that labelled failure data is scarce, so most deployed detectors are unsupervised [@zonta2020pdm; @serradilla2022dlpdm; @liso2024industry40ad]. Benchmarks of time-series anomaly detectors show that no unsupervised method dominates across datasets [@blazquez2021tsad; @schmidl2022tseval]. Pang et al. [@pang2021deepad] name learning from a few labelled anomalies and generalising to unseen anomaly types as open challenges; deviation networks [@pang2019devnet] use a few labelled anomalies, but without adaptation to new anomaly types. Industry 5.0 adds the requirement that AI systems are resilient and keep humans in the loop [@breque2021industry50; @xu2021industry50; @leng2022industry50]; a detector that an engineer can extend with a handful of confirmed faults fits this view.

## Anomaly Detection in Steel Rolling

Rolling mills have been monitored with multivariate statistical methods for fault detection and root-cause diagnosis [@ma2017hsm]. More recently, Jakubowski et al. studied explainable anomaly detection for hot rolling [@jakubowski2021dsaa], asset degradation in cold rolling with variational autoencoders [@jakubowski2022sensors], physics-informed roll-wear prediction [@jakubowski2022rollwear] and explainable detectors on synthetic cold-rolling data [@jakubowski2024iccs]. The same group released the TCM benchmark used here [@jakubowski2024tcmdata] and evaluated unsupervised batch and online detectors on it, such as autoencoders, Isolation Forest [@liu2008iforest] and one-class SVMs, with all anomaly types pooled [@jakubowski2026frontiers]; they report that performance on the harder datasets is far from perfect. Wojak-Strzelecka et al. separate failures from domain shifts in cold-rolling data streams with domain adaptation, using a different four-stand simulator [@wojak2026shift]. To our knowledge, no published work applies few-shot learning or meta-learning to the TCM benchmark or to tandem cold-mill data, nor evaluates transfer to faults at unseen stands or to unseen fault categories.

## Meta-Learning and Few-Shot Fault Detection

Meta-learning trains a model across a distribution of tasks so that it learns new tasks from little data [@hospedales2021survey]. MAML [@finn2017maml] learns an initialisation for fast gradient-based adaptation; first-order variants and Reptile avoid the second derivatives [@nichol2018firstorder], MAML++ stabilises training [@antoniou2019maml], and ANIL shows that much of MAML's benefit can come from feature reuse rather than rapid adaptation [@raghu2020anil]. Metric-based methods such as Matching Networks [@vinyals2016matching] and Prototypical Networks [@snell2017proto] classify by distances in a learned embedding and need no gradient steps at test time. For anomaly detection, OC-MAML adapts a one-class detector from a few normal samples and was demonstrated on industrial sensor data from CNC milling [@frikha2021ocmaml]; other works adapt detectors to unseen anomaly classes in network traffic [@feng2021fcad] or to new scenes in images [@wang2022fsad]. In fault diagnosis, MAML and related methods have mostly been applied to vibration signals of bearings and pumps [@zhang2021bearingmaml; @li2021metabearing; @hu2022tsml; @song2024efd; @zou2023pump], and surveys list cross-domain few-shot transfer as an open problem [@feng2022metasurvey; @zhang2022smallimbalanced]. Closest to our setting are meta-learning on multivariate process data from the Tennessee Eastman benchmark [@li2025mvmt] and meta-learned adaptation of welding anomaly monitoring to new process configurations [@meng2023welding]. None of these works considers tasks that are tied to physical locations in a multi-unit process.

Yin et al. [@yin2020memorization] showed that when the tasks are not mutually exclusive, so that one function can solve all training tasks without looking at the support set, a meta-learner memorises that function and fails to adapt to new tasks. Rajendran et al. [@rajendran2020metaaug] formalised meta-augmentation, which adds randomness to the tasks to prevent this collapse, and task-level augmentations such as MetaMix reduce meta-overfitting [@yao2021metamix]. Our stand-permutation augmentation applies this idea to an industrial process: we show that location-specific fault tasks trigger the memorisation problem and that a permutation that follows the physical symmetry of the mill resolves it.

# Dataset and Problem Formulation

## The TCM Benchmark

The TCM benchmark [@jakubowski2024tcmdata; @jakubowski2026frontiers] contains data from a mathematical model of a five-stand tandem cold mill, produced for research on predictive maintenance in steel manufacturing and published under a CC BY 4.0 licence. Each row describes one rolled coil with 51 continuous features: five product descriptors (entry and exit thickness, width, entry and exit yield strength), and per stand the work-roll diameter and mileage, the reduction, the inter-stand tensions, the roll speed, the rolling force, the torque, the roll gap and the motor power. Four physics-based fault categories are simulated: a deviation of the reduction scheme (*Reduction*), a loss of motor efficiency (*Electric*), increased bearing losses (*Bearing*) and increased work-roll friction (*WorkRoll*). Except for Reduction, every category is simulated separately at each of the five stands, which gives 16 fault labels. We use the four files that contain all 16 labels (datasets 3–6; 80,017 coils). Datasets 5 and 6 additionally include drift in the operating conditions. We remove the 90 coils that carry two fault labels at once, leaving 76,126 normal coils and 3,849 faulty coils. Table 1 summarises the faults.

Table: Fault labels used in this study (datasets 3–6 of the TCM benchmark, coils with a single fault).
| Category | Labels | Faulty coils per label | Total |
|---|---|---|---|
| Reduction | 1 (whole mill) | 942 | 942 |
| Electric (motor efficiency) | 5 (one per stand) | 159–321 | 1,123 |
| Bearing (bearing losses) | 5 (one per stand) | 91–208 | 688 |
| WorkRoll (roll friction) | 5 (one per stand) | 175–233 | 1,048 |
| Normal | – | – | 76,126 |

## Preprocessing

Process variables in a cold mill depend strongly on the product being rolled; the same force can be normal for one product and abnormal for another. We therefore express every coil relative to the normal behaviour of its own product. A product is identified by its entry and exit thickness, width and entry yield strength. For each product and file we compute the mean and standard deviation of each feature over its normal *training* coils and transform each coil as

$$ z = sign(u) · log(1 + |u|),  u = (x − μ~product~) / σ~product~ $$ (1)

The logarithm compresses the very large deviations that some faults produce. The five work-roll mileage counters are removed because they only grow with time, which leaves 46 features; descriptors that are constant within a product become zero. Optionally we append two order-free summaries of each coil, the largest absolute deviation max~j~|z~j~| and the mean of the three largest, giving 48 inputs. Normal coils reserved for validation and testing are selected before the product statistics are computed and are never used in them.

## Tasks and Evaluation Protocols

A *task* is the detection of one fault label against normal coils. An episode of a task consists of a *support set* with K labelled faulty coils and 10K normal coils, and a *query set* of further faulty and normal coils of the same task. This mirrors the industrial situation in which an engineer has confirmed K occurrences of a new fault and plenty of normal operation is available.

We evaluate adaptation to faults that are completely absent from training under two protocols. In the **new-variation** protocol, all faults of one stand (Electric~s~, Bearing~s~, WorkRoll~s~) are held out; the three faults of the next stand are used for validation and the remaining ten labels, including Reduction, for meta-training. All four categories are therefore seen during training, and the test asks whether the detector handles a known category at a new location. In the **new-category** protocol, all five labels of one category (Electric, Bearing or WorkRoll) are held out; the stand-3 labels of the two other categories are used for validation and the remaining nine labels for meta-training. Rotating the held-out stand (five folds) or category (three folds) yields 15 held-out faults per protocol. Reduction has no stand variants and is always part of meta-training.

For every held-out fault, 30% of its coils form the pool from which test support sets are drawn and the other 70% form the query, together with 5,000 held-out normal coils that are used for nothing else. A separate set of 5,000 normal coils serves for model selection. The prevalence of faults in a query is between 1% and 12%, so we report the area under the precision–recall curve (AUPRC), which is informative under class imbalance [@saito2015prc; @davis2006prroc], together with the area under the ROC curve (AUROC).

# Method

## Detector

The detector f~θ~ is a multilayer perceptron with two hidden layers of 64 ReLU units and one output logit, applied to the inputs of Section 3.2. It is deliberately small: it trains on a CPU and adapts in milliseconds, which matters for deployment close to the machine.

## Model-Agnostic Meta-Learning

For a task 𝒯~i~ with support set S~i~ and query set Q~i~, MAML [@finn2017maml] adapts the shared initialisation θ with a few steps of gradient descent on the support loss,

$$ θ′~i~ = θ − α ∇~θ~ ℒ(f~θ~; S~i~), repeated for m = 5 steps, $$ (2)

and learns θ by minimising the query loss of the *adapted* parameters over a batch of tasks,

$$ θ ← θ − β ∇~θ~ Σ~i~ ℒ(f~θ′~i~~; Q~i~). $$ (3)

ℒ is the binary cross-entropy; in the support loss the faulty coils are weighted by 10 to balance the 1:10 ratio of the support set. The gradient in (3) is taken through the inner updates (second-order MAML). The outer optimiser is Adam with β = 10^−3^, four tasks per meta-batch and 2,000 meta-iterations; K is drawn from {1, 5, 10} for every training episode, and the inner step size α ∈ {0.01, 0.05} is chosen on the validation faults. At test time the detector for a new fault is obtained by applying (2) once to the K labelled faulty coils and 10K normal coils of the support set.

## Stand-Permutation Task Augmentation

The 16 fault labels are not mutually exclusive tasks in the sense of [@yin2020memorization]: a single network can detect all training faults at once without looking at the support set, simply by learning which sensors of which stands deviate for each fault. A meta-learner trained this way has no incentive to adapt, and it learns to ignore the sensors of stands that are free of training faults. We remove this shortcut with a task augmentation that follows the physics of the mill: all stands share the same set of measurements, so in every training episode we draw a random permutation of the five stand indices and apply it to the per-stand features (work-roll diameter, reduction, speed, force, torque, gap, motor power and tension) of both the support and query sets. A fault at stand 3 then appears at a random stand, and the detector must infer from the support set where the fault manifests. This is a form of meta-augmentation [@rajendran2020metaaug; @yao2021metamix]. The augmentation is applied identically to the meta-learning methods and to the pooled baselines.

## Compared Methods

We compare MAML with the following methods, all using the same inputs, network and training episodes:

- **Max |z|**: the largest product-relative deviation of a coil, a label-free detector that needs no fault examples.
- **LogReg on support**: a class-balanced logistic regression fitted to the support set only.
- **Pooled, no adaptation**: the same network trained on all training episodes with the ordinary loss and no inner loop, applied directly to the new fault.
- **Pooled + fine-tune**: the pooled network fine-tuned on the support set with plain gradient descent; step size {0.01, 0.1} and number of steps {5, 20} are chosen on the validation faults.
- **FOMAML**: first-order MAML, which ignores the second derivatives in (3) [@finn2017maml; @nichol2018firstorder].
- **ProtoNet**: a Prototypical Network [@snell2017proto] that uses the two hidden layers as an embedding and scores a coil by its squared distance to the normal prototype minus its distance to the fault prototype, both computed from the support set.

# Experimental Setup

Every method is trained once per fold and seed and evaluated on the held-out faults of that fold. Checkpoints are selected every 200 meta-iterations by the mean validation AUPRC after adaptation, computed on the validation faults and the validation normal coils. For every held-out fault and K ∈ {1, 2, 5, 10, 20} we draw five support sets, which are fixed and shared by all methods and seeds, so that comparisons are paired. Training is repeated with 10 random seeds; the seed changes the initialisation and the training episodes, while the data split stays fixed. Methods without training (Max |z|, LogReg) therefore have no seed variance. Main results use the stand-permutation augmentation and the two summary inputs; the ablation in Section 6.3 removes them.

We test whether MAML differs from each other method with the Wilcoxon signed-rank test over the 15 held-out faults, each fault represented by its mean over seeds and draws, as recommended for comparing classifiers over multiple datasets [@demsar2006stats]; p-values are adjusted with the Holm procedure across the six comparisons at each K. Because the faults of one fold share a trained model, the 15 faults are not fully independent, so we also report 95% confidence intervals over the 10 seeds, which capture training variance only. All experiments run on a CPU with PyTorch; the code is available from the authors.

# Results

## Adaptation to Unseen Faults

Table 2 reports the AUPRC on the 15 held-out faults of each protocol, and Fig. 1 shows the full sweep over K. AUROC values follow the same ranking but are compressed near 1: all learned methods reach 0.994–0.999 on new variations, and MAML reaches 0.975, 0.987 and 0.990 at K = 1, 5 and 10 on new categories.

Table: AUPRC on unseen faults, mean over 15 held-out faults (± 95% CI over 10 training seeds). ^+^ / ^−^: MAML is significantly better / worse than this method (Wilcoxon signed-rank over faults, Holm-adjusted p < 0.05). Best value per column in bold.
| Method | Var. K=1 | Var. K=5 | Var. K=10 | Cat. K=1 | Cat. K=5 | Cat. K=10 |
|---|---|---|---|---|---|---|
| Max \vert z\vert (no labels) | 0.897^+^ | 0.897^+^ | 0.897^+^ | **0.897** | 0.897 | 0.897 |
| LogReg on support | 0.351^+^ | 0.894^+^ | 0.979^+^ | 0.351^+^ | 0.894 | **0.979**^−^ |
| Pooled, no adaptation | 0.980±.002 | 0.980±.002^+^ | 0.980±.002^+^ | 0.874±.007^−^ | 0.874±.007^+^ | 0.874±.007^+^ |
| Pooled + fine-tune | 0.966±.010^+^ | 0.979±.003^+^ | 0.984±.002^+^ | 0.744±.042^+^ | 0.891±.007^+^ | 0.940±.005^−^ |
| ProtoNet | 0.976±.005 | **0.992**±.001^−^ | **0.992**±.001^−^ | 0.670±.019^+^ | 0.816±.015^+^ | 0.831±.015^+^ |
| FOMAML | 0.977±.003^+^ | 0.981±.002^+^ | 0.983±.002^+^ | 0.864±.016 | 0.895±.006^+^ | 0.906±.007^+^ |
| MAML | **0.981**±.004 | 0.985±.003 | 0.987±.003 | 0.855±.013 | **0.917**±.008 | 0.929±.007 |

@FIG figures/fig_k_sweep.png | 4.7 | AUPRC on unseen faults as a function of the number K of labelled faulty coils in the support set (mean and 95% CI over 10 seeds). Horizontal lines: methods that do not use the support set.

**New variations.** With stand-permutation augmentation, a fault category seen during training is detected almost perfectly at a stand where it was never seen: every learned method exceeds 0.96 AUPRC already at K = 1. The pooled network without any adaptation reaches 0.980, and MAML improves on it by only 0.001–0.007. MAML is significantly better than fine-tuning, FOMAML and the two simple baselines at every K, but ProtoNet is the best method for K = 2–10 (0.992 at K = 5, significantly better than MAML). In this protocol the augmentation, not the adaptation, does most of the work.

**New categories.** Detecting a fault category that was never seen in training is much harder, and here the adaptation matters. At K = 5, MAML reaches 0.917 AUPRC and is significantly better than fine-tuning the pooled network (0.891; better on 11 faults, worse on none), than FOMAML (0.895) and than ProtoNet (0.816). Its main advantage is robustness at very small K: fine-tuning with a single example lowers the pooled network's AUPRC from 0.874 to 0.744, whereas MAML stays at 0.855. ProtoNet, whose embedding was shaped only by the training categories, transfers poorly to a new category. The window in which MAML is the best method is narrow, however. At K = 1 the label-free Max |z| detector is better (0.897), and from K = 10 on, a logistic regression fitted to the support set alone (0.979 at K = 10) and, at K = 20, the fine-tuned network (0.969 vs 0.942) overtake it. MAML is not significantly different from Max |z| at any K (Holm-adjusted p ≥ 0.06).

## Adaptation Steps and Cost

Whether the detector adapts within a few iterations can be tested directly by varying the number of gradient steps at test time (K = 5). On new categories, MAML with a single step reaches 0.905 AUPRC, more than fine-tuning reaches with 20 steps (0.893); 20 steps raise MAML to 0.924. On new variations, MAML is flat (0.984–0.986) and fine-tuning rises from 0.967 to 0.979. Adapting MAML to a new fault takes about 5 ms on one CPU core (five steps), compared with 13–17 ms for the validated fine-tuning configuration (mostly 20 steps), about 1 ms for ProtoNet and 130–160 ms for fitting the logistic regression.

## Ablation: Augmentation and Summary Inputs

Table 3 removes the stand-permutation augmentation and the two summary inputs (seeds 0–2, K = 5).

Table: Ablation, AUPRC at K = 5 (mean over 15 held-out faults, seeds 0–2).
| Augmentation | Summary inputs | Var.: Pooled | Var.: Pooled + FT | Var.: MAML | Cat.: Pooled | Cat.: Pooled + FT | Cat.: MAML |
|---|---|---|---|---|---|---|---|
| no | no | 0.030 | 0.619 | 0.358 | 0.248 | 0.720 | 0.586 |
| no | yes | 0.580 | 0.739 | 0.779 | 0.745 | 0.795 | 0.852 |
| yes | no | 0.944 | 0.959 | 0.977 | 0.367 | 0.647 | 0.646 |
| yes | yes | 0.980 | 0.980 | 0.984 | 0.873 | 0.891 | 0.913 |

Without either component, the meta-learner memorises where faults occur. The pooled network detects almost nothing at a new stand (0.030), and MAML (0.358) is *worse* than plain fine-tuning (0.619): a meta-learner that can solve all training tasks without its support set has no reason to learn how to adapt [@yin2020memorization]. Stand permutation removes this failure on new variations (MAML 0.358 → 0.977). For new categories, the two summary inputs are the decisive component (0.586 → 0.852), since a new category deviates in sensors whose combination was never seen, and the summaries describe the size of a deviation regardless of where it occurs. With either component, MAML matches or outperforms fine-tuning, and both together give the best results in both protocols.

## Per-Fault Analysis

The per-fault results on new categories (K = 5) explain the mixed picture. MAML is the best method on four of the five Electric faults (0.876–0.931, against 0.819–0.900 for fine-tuning and 0.747–0.820 for Max |z|; the logistic regression is better on Electric_3). A loss of motor efficiency changes the power draw only slightly, so the support examples carry real information. By contrast, Bearing_5 and the WorkRoll faults at stands 2–5 produce large single-sensor deviations, and Max |z| detects them better than any learned method (e.g. WorkRoll_3: 0.958 vs 0.892 for MAML). WorkRoll_5 is the hardest fault for every method (MAML 0.780).

# Discussion and Limitations

**Where meta-learning helps.** The results support the central claim of this proof of concept in a specific regime: when an anomaly category appears that the detector has never seen, and an engineer can label only a few occurrences, MAML is the best of the learned detectors for two to five examples and the most accurate of all compared methods at five, and it gets there in one to five gradient steps and a few milliseconds. The learned initialisation also makes adaptation safe: unlike fine-tuning, it does not degrade when only one example is available. This matches the industrial use case of extending a deployed detector on site after a new fault has been confirmed.

**Where it does not.** For a known fault category at a new location, a detector trained with stand-permutation augmentation already generalises, and adaptation adds little; the metric-based ProtoNet is slightly better, in line with the observation that much of MAML's benefit can come from feature reuse [@raghu2020anil]. Once about ten labelled examples exist, a simple classifier on the product-relative features is the better choice. The label-free Max |z| detector remains a strong reference, especially for faults that cause large deviations in one sensor, and it complements MAML, which is stronger on subtle faults such as motor efficiency losses. A practical system would therefore combine a label-free deviation score with a meta-learned detector, and switch to a supervised classifier once enough examples have accumulated.

**The role of the task design.** The largest effects in this study come from the task design, not from the choice of meta-learner. Without stand permutation and summary inputs, the meta-learner memorises the fault locations and fails on new stands. We expect the same problem in other multi-unit processes, such as parallel production lines, multi-cylinder engines or wind farms, wherever tasks are tied to physical locations, and symmetry-based task augmentation should transfer to them.

**Limitations.** The TCM data come from a mathematical model of a mill rather than from a real plant, so validation on industrial data is still needed. We use one benchmark and static per-coil features, without the temporal context of successive coils. The 15 held-out faults of a protocol are not independent: faults of one fold share a trained model, and the data split and support draws are fixed, so the confidence intervals reflect training variance only. Coils with two simultaneous faults were removed. Finally, the product-relative normalisation requires enough normal coils of each product, and a new product would need a short period of normal operation before it can be monitored.

# Conclusion

We have shown, as a proof of concept on the TCM steel cold-rolling benchmark, that a detector trained with Model-Agnostic Meta-Learning can adapt to fault types it has never seen, from a few labelled examples and in a few gradient steps. Treating each fault as a task, normalising each coil relative to its product and permuting stands during meta-training were all necessary. With five labelled examples of an entirely new fault category, MAML significantly outperformed fine-tuning, first-order MAML and Prototypical Networks. On known categories at new stands, augmentation alone already gave near-perfect detection, and with ten or more examples simpler supervised models were sufficient. Future work will validate the approach on real mill data, add the temporal context of successive coils, and combine meta-learned and label-free detectors in an operator-in-the-loop system in the spirit of Industry 5.0.

REF antoniou2019maml: Antoniou, A., Edwards, H., Storkey, A.: How to train your MAML. In: International Conference on Learning Representations (ICLR) (2019).
REF blazquez2021tsad: Blázquez-García, A., Conde, A., Mori, U., Lozano, J.A.: A review on outlier/anomaly detection in time series data. ACM Comput. Surv. 54(3), 1–33 (2021). https://doi.org/10.1145/3444690
REF breque2021industry50: Breque, M., De Nul, L., Petridis, A.: Industry 5.0: towards a sustainable, human-centric and resilient European industry. European Commission, DG Research and Innovation, Publications Office of the EU, Luxembourg (2021). https://doi.org/10.2777/308407
REF chandola2009survey: Chandola, V., Banerjee, A., Kumar, V.: Anomaly detection: a survey. ACM Comput. Surv. 41(3), 1–58 (2009). https://doi.org/10.1145/1541880.1541882
REF davis2006prroc: Davis, J., Goadrich, M.: The relationship between precision-recall and ROC curves. In: Proceedings of the 23rd International Conference on Machine Learning, pp. 233–240. ACM (2006). https://doi.org/10.1145/1143844.1143874
REF demsar2006stats: Demšar, J.: Statistical comparisons of classifiers over multiple data sets. J. Mach. Learn. Res. 7, 1–30 (2006).
REF feng2021fcad: Feng, T., Qi, Q., Wang, J., Liao, J.: Few-shot class-adaptive anomaly detection with model-agnostic meta-learning. In: 2021 IFIP Networking Conference (IFIP Networking), pp. 1–9. IEEE (2021). https://doi.org/10.23919/ifipnetworking52078.2021.9472814
REF feng2022metasurvey: Feng, Y., Chen, J., Xie, J., Zhang, T., Lv, H., Pan, T.: Meta-learning as a promising approach for few-shot cross-domain fault diagnosis: algorithms, applications, and prospects. Knowl.-Based Syst. 235, 107646 (2022). https://doi.org/10.1016/j.knosys.2021.107646
REF finn2017maml: Finn, C., Abbeel, P., Levine, S.: Model-agnostic meta-learning for fast adaptation of deep networks. In: Proceedings of the 34th International Conference on Machine Learning. PMLR, vol. 70, pp. 1126–1135 (2017).
REF frikha2021ocmaml: Frikha, A., Krompaß, D., Köpken, H.-G., Tresp, V.: Few-shot one-class classification via meta-learning. Proc. AAAI Conf. Artif. Intell. 35(8), 7448–7456 (2021). https://doi.org/10.1609/aaai.v35i8.16913
REF hospedales2021survey: Hospedales, T.M., Antoniou, A., Micaelli, P., Storkey, A.J.: Meta-learning in neural networks: a survey. IEEE Trans. Pattern Anal. Mach. Intell. (2021). https://doi.org/10.1109/tpami.2021.3079209
REF hu2022tsml: Hu, Y., Liu, R., Li, X., Chen, D., Hu, Q.: Task-sequencing meta learning for intelligent few-shot fault diagnosis with limited data. IEEE Trans. Ind. Inform. 18(6), 3894–3904 (2022). https://doi.org/10.1109/tii.2021.3112504
REF jakubowski2021dsaa: Jakubowski, J., Stanisz, P., Bobek, S., Nalepa, G.J.: Explainable anomaly detection for hot-rolling industrial process. In: 2021 IEEE 8th International Conference on Data Science and Advanced Analytics (DSAA), pp. 1–10. IEEE (2021). https://doi.org/10.1109/dsaa53316.2021.9564228
REF jakubowski2022rollwear: Jakubowski, J., Stanisz, P., Bobek, S., Nalepa, G.J.: Roll wear prediction in strip cold rolling with physics-informed autoencoder and counterfactual explanations. In: 2022 IEEE 9th International Conference on Data Science and Advanced Analytics (DSAA), pp. 1–10. IEEE (2022). https://doi.org/10.1109/dsaa54385.2022.10032357
REF jakubowski2022sensors: Jakubowski, J., Stanisz, P., Bobek, S., Nalepa, G.J.: Anomaly detection in asset degradation process using variational autoencoder and explanations. Sensors 22(1), 291 (2022). https://doi.org/10.3390/s22010291
REF jakubowski2024iccs: Jakubowski, J., Stanisz, P., Bobek, S., Nalepa, G.J.: Assessment of explainable anomaly detection for monitoring of cold rolling process. In: Computational Science – ICCS 2024. LNCS, vol. 14836, pp. 330–344. Springer, Cham (2024). https://doi.org/10.1007/978-3-031-63775-9_24
REF jakubowski2024tcmdata: Jakubowski, J., Bobek, S., Nalepa, G.J.: TCM: Benchmark datasets for predictive maintenance in steel manufacturing. Zenodo (2024), dataset, version 1.0.0. https://doi.org/10.5281/zenodo.11469702
REF jakubowski2026frontiers: Jakubowski, J., Bobek, S., Nalepa, G.J.: Benchmark datasets for predictive maintenance challenges in steel manufacturing. Front. Artif. Intell. 9, 1770922 (2026). https://doi.org/10.3389/frai.2026.1770922
REF leng2022industry50: Leng, J., Sha, W., Wang, B., Zheng, P., Zhuang, C., Liu, Q., Wuest, T., Mourtzis, D., Wang, L.: Industry 5.0: prospect and retrospect. J. Manuf. Syst. 65, 279–295 (2022). https://doi.org/10.1016/j.jmsy.2022.09.017
REF li2021metabearing: Li, C., Li, S., Zhang, A., He, Q., Liao, Z., Hu, J.: Meta-learning for few-shot bearing fault diagnosis under complex working conditions. Neurocomputing 439, 197–211 (2021). https://doi.org/10.1016/j.neucom.2021.01.099
REF li2025mvmt: Li, W., Nie, Y., Yang, F.: Multi-variable transformer-based meta-learning for few-shot fault diagnosis of large-scale systems. Sensors 25(9), 2941 (2025). https://doi.org/10.3390/s25092941
REF liso2024industry40ad: Liso, A., Cardellicchio, A., Patruno, C., Nitti, M., Ardino, P., Stella, E., Renò, V.: A review of deep learning-based anomaly detection strategies in Industry 4.0 focused on application fields, sensing equipment, and algorithms. IEEE Access 12, 93911–93923 (2024). https://doi.org/10.1109/access.2024.3424488
REF liu2008iforest: Liu, F.T., Ting, K.M., Zhou, Z.-H.: Isolation forest. In: 2008 Eighth IEEE International Conference on Data Mining, pp. 413–422. IEEE (2008). https://doi.org/10.1109/icdm.2008.17
REF ma2017hsm: Ma, L., Dong, J., Peng, K., Zhang, K.: A novel data-based quality-related fault diagnosis scheme for fault detection and root cause diagnosis with application to hot strip mill process. Control Eng. Pract. 67, 43–51 (2017). https://doi.org/10.1016/j.conengprac.2017.07.005
REF meng2023welding: Meng, Y., Lu, K.-C., Dong, Z., Li, S., Shao, C.: Explainable few-shot learning for online anomaly detection in ultrasonic metal welding with varying configurations. J. Manuf. Process. 107, 345–355 (2023). https://doi.org/10.1016/j.jmapro.2023.10.047
REF nichol2018firstorder: Nichol, A., Achiam, J., Schulman, J.: On first-order meta-learning algorithms. arXiv preprint arXiv:1803.02999 (2018).
REF pang2019devnet: Pang, G., Shen, C., van den Hengel, A.: Deep anomaly detection with deviation networks. In: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, pp. 353–362. ACM (2019). https://doi.org/10.1145/3292500.3330871
REF pang2021deepad: Pang, G., Shen, C., Cao, L., van den Hengel, A.: Deep learning for anomaly detection: a review. ACM Comput. Surv. 54(2), 1–38 (2021). https://doi.org/10.1145/3439950
REF raghu2020anil: Raghu, A., Raghu, M., Bengio, S., Vinyals, O.: Rapid learning or feature reuse? Towards understanding the effectiveness of MAML. In: International Conference on Learning Representations (ICLR) (2020).
REF rajendran2020metaaug: Rajendran, J., Irpan, A., Jang, E.: Meta-learning requires meta-augmentation. In: Advances in Neural Information Processing Systems 33, pp. 5705–5715 (2020).
REF saito2015prc: Saito, T., Rehmsmeier, M.: The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE 10(3), e0118432 (2015). https://doi.org/10.1371/journal.pone.0118432
REF schmidl2022tseval: Schmidl, S., Wenig, P., Papenbrock, T.: Anomaly detection in time series: a comprehensive evaluation. Proc. VLDB Endow. 15(9), 1779–1797 (2022). https://doi.org/10.14778/3538598.3538602
REF serradilla2022dlpdm: Serradilla, O., Zugasti, E., Rodriguez, J., Zurutuza, U.: Deep learning models for predictive maintenance: a survey, comparison, challenges and prospects. Appl. Intell. 52(10), 10934–10964 (2022). https://doi.org/10.1007/s10489-021-03004-y
REF snell2017proto: Snell, J., Swersky, K., Zemel, R.: Prototypical networks for few-shot learning. In: Advances in Neural Information Processing Systems 30 (2017).
REF song2024efd: Song, W., Wu, D., Shen, W., Boulet, B.: Early fault detection for rolling bearings: a meta-learning approach. IET Collab. Intell. Manuf. 6(2), e12103 (2024). https://doi.org/10.1049/cim2.12103
REF vinyals2016matching: Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., Wierstra, D.: Matching networks for one shot learning. In: Advances in Neural Information Processing Systems 29 (2016).
REF wang2022fsad: Wang, Z., Zhou, Y., Wang, R., Lin, T.-Y., Shah, A., Lim, S.N.: Few-shot fast-adaptive anomaly detection. In: Advances in Neural Information Processing Systems 35, pp. 4957–4970 (2022). https://doi.org/10.52202/068431-0358
REF wojak2026shift: Wojak-Strzelecka, N., Bobek, S., Nalepa, G.J., Stefanowski, J.: Towards differentiating between failures and domain shifts in industrial data streams. arXiv preprint arXiv:2603.18032 (2026).
REF xu2021industry50: Xu, X., Lu, Y., Vogel-Heuser, B., Wang, L.: Industry 4.0 and Industry 5.0—inception, conception and perception. J. Manuf. Syst. 61, 530–535 (2021). https://doi.org/10.1016/j.jmsy.2021.10.006
REF yao2021metamix: Yao, H., Huang, L.-K., Zhang, L., Wei, Y., Tian, L., Zou, J., Huang, J., Li, Z.: Improving generalization in meta-learning via task augmentation. In: Proceedings of the 38th International Conference on Machine Learning. PMLR, vol. 139, pp. 11887–11897 (2021).
REF yin2020memorization: Yin, M., Tucker, G., Zhou, M., Levine, S., Finn, C.: Meta-learning without memorization. In: International Conference on Learning Representations (ICLR) (2020).
REF zhang2021bearingmaml: Zhang, S., Ye, F., Wang, B., Habetler, T.: Few-shot bearing fault diagnosis based on model-agnostic meta-learning. IEEE Trans. Ind. Appl. 57(5), 4754–4764 (2021). https://doi.org/10.1109/tia.2021.3091958
REF zhang2022smallimbalanced: Zhang, T., Chen, J., Li, F., Zhang, K., Lv, H., He, S., Xu, E.: Intelligent fault diagnosis of machines with small & imbalanced data: a state-of-the-art review and possible extensions. ISA Trans. 119, 152–171 (2022). https://doi.org/10.1016/j.isatra.2021.02.042
REF zonta2020pdm: Zonta, T., da Costa, C.A., da Rosa Righi, R., de Lima, M.J., da Trindade, E.S., Li, G.P.: Predictive maintenance in the Industry 4.0: a systematic literature review. Comput. Ind. Eng. 150, 106889 (2020). https://doi.org/10.1016/j.cie.2020.106889
REF zou2023pump: Zou, F., Sang, S., Jiang, M., Li, X., Zhang, H.: Few-shot pump anomaly detection via Diff-WRN-based model-agnostic meta-learning strategy. Struct. Health Monit. 22(4), 2674–2687 (2023). https://doi.org/10.1177/14759217221132114
