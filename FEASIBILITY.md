# Feasibility: "Anomaly detection in Industrial IoT processes using MAML"

Date: 2026-10-12. Numbers below come from `scripts/` (outputs in `results/`). Run with
`.venv/bin/python -I scripts/<name>.py data`.

## Verdict

- **Anomaly-TCM (Zenodo 10.5281/zenodo.11469702, CC BY 4.0): usable.** It has real task structure
  (products, fault families, stands, drift) and measurable few-shot headroom.
- **Kaggle "Industrial IoT Dataset (Synthetic)" (Apache 2.0): not usable for this topic.** No task
  structure and a one-variable label.
- A conference paper is plausible on TCM alone, but only as a *few-shot / cold-start adaptation* paper,
  and MAML has to beat a very strong 2-sample heuristic. Not yet shown: that MAML does.

## Dataset 1 - Anomaly-TCM (`data/tcm/`, 6 CSVs, 61.9 MB)

Simulated 5-stand tandem cold mill. Each file ~20k chronological rows, 51 float features, 16 boolean
labels (Reduction + {Electric, Bearing, WorkRoll} x 5 stands), no NaNs.

| ds | rows | anomalous | products | fault labels | drift |
|----|------|-----------|----------|--------------|-------|
| 1 | 20009 | 5.2% | 4  | 1  | no  |
| 2 | 20001 | 5.2% | 20 | 1  | no  |
| 3 | 20003 | 4.9% | 4  | 16 | no  |
| 4 | 20001 | 4.6% | 20 | 16 | no  |
| 5 | 20005 | 5.2% | 5  | 16 | yes |
| 6 | 20008 | 4.8% | 25 | 16 | yes |

Facts that shape the paper:
- Anomalies are **point anomalies** (median run length 1, max 15). This is per-coil tabular detection,
  not windowed time-series detection.
- Products interleave (median run of 5-6 rows), 430-5227 rows and 17-299 anomalies per product.
  **Product = natural meta-learning task.** 58 distinct products in total: the files are disjoint
  except that ds6 contains all 20 ds4 products plus 5 new ones.
- **Cold start is built into the drift files.** In ds6 the 5 new products first appear at rows
  8000-8276; in ds5 one of the 5 products first appears at row 8037. Drift also includes a shift of
  roll speeds / motor power within a product (~0.65 within-product std between stream halves).

### Baselines (AUPRC, any-anomaly)

Within-dataset, chronological 70/30 split:

| ds | supervised GBM | IsolationForest | per-product max-z (normals only) |
|----|------|------|------|
| 1 | 0.998 | 0.589 | 0.997 |
| 2 | 0.994 | 0.113 | 0.989 |
| 3 | 0.928 | 0.149 | 0.955 |
| 4 | 0.751 | 0.079 | 0.967 |
| 5 | 0.425 | 0.119 | 0.926 |
| 6 | 0.341 | 0.068 | 0.874 |

- ds1/ds2 are solved; no paper there.
- Product-agnostic models fail on ds4-6 (GBM 0.34-0.75, IsolationForest ~0.1). Conditioning on the
  product is what matters: a z-score against that product's own normals gets 0.87-0.97.
- Transfer without adaptation is poor: ds3->ds4 0.083, ds1+2->ds3 0.325, ds3+4->ds5 0.675,
  ds3+4->ds6 0.603; leave-products-out GBM 0.668 (ds4) / 0.559 (ds6).
- Unseen fault family (supervised, ds3+4): Electric 0.053 vs 0.972 when seen, WorkRoll 0.088 vs 0.603,
  Reduction 0.479 vs 0.982, Bearing 0.510 vs 0.883.
- Zero-shot physics surrogate (GBR outputs<-inputs, trained on other products): 0.446 / 0.502.

### Cold-start curve - the regime where meta-learning could matter

Support = first N normal rows of a new product, query = the rest, mean AUPRC over products:

| N normals | ds4 own-std | ds4 transferred-std | ds6 own-std | ds6 transferred-std |
|-----|-------|-------|-------|-------|
| 2   | -     | 0.879 | -     | 0.786 |
| 5   | 0.159 | 0.911 | 0.156 | 0.828 |
| 10  | 0.226 | 0.933 | 0.310 | 0.845 |
| 20  | 0.661 | 0.938 | 0.574 | 0.855 |
| 50  | 0.902 | 0.941 | 0.861 | 0.859 |
| 200 | 0.953 | 0.946 | 0.877 | 0.867 |

"Transferred-std" = mean from the N support rows, per-feature spread borrowed from other products.
That is a trivial form of meta-knowledge and it already reaches 0.79-0.88 with two samples.
**This is the baseline MAML must beat, and it is the main risk of the paper.**

Remaining headroom is in specific fault families (AUPRC family-vs-normal, N=5 transferred vs N=200 own):

| | Reduction | Electric | Bearing | WorkRoll |
|--|--|--|--|--|
| ds4 | 0.948 / 0.987 | 0.611 / 0.836 | 0.891 / 0.978 | 0.705 / 0.908 |
| ds6 | 0.741 / 0.785 | 0.380 / 0.783 | 0.919 / 0.959 | 0.618 / 0.768 |

Electric and WorkRoll at low N, and everything on ds6, are where a learned adaptation can show a gain.
Drift is mild for a per-product detector (ds6 early/mid/late 0.943 / 0.857 / 0.901).

## Dataset 2 - Kaggle Industrial IoT (Synthetic) (`data/iiot_kaggle/`, 51.5 MB)

500,000 rows, 22 columns, 33 machine types, target `Failure_Within_7_Days` (6.0%).
- One row per machine (500,000 unique `Machine_ID`): no time axis, no process stream.
- Machine types are statistically identical: between-type std of feature means is ~1% of overall std;
  failure rate 5.7-6.4% for every type; a global model scores AUROC 0.980-0.987 on every type.
  There is nothing for meta-learning to adapt to.
- The label is one feature: `Operational_Hours` alone gives AUROC 0.982 / AUPRC 0.729, versus
  0.983 / 0.746 for a GBM on all features. Failures occur only in the top two deciles of hours.
- `Remaining_Useful_Life_days` leaks the label (<=6 days iff failure).

Any MAML result on it would be noise. Use it at most as a stated negative control.

## What the paper could claim

Framing: *few-shot cold-start anomaly detection for new products in a tandem cold mill*.
- Tasks = products. Meta-train on ds3/ds4 products; meta-test on ds5 (all products unseen) and on the
  5 late-arriving products of ds6. The 20 products ds6 shares with ds4 are not unseen tasks: report
  them separately as a drift-only test, never as cold start.
- Support = N in {2, 5, 10, 20} normal coils (one-class, as in Frikha et al., AAAI 2021), optionally
  plus K labelled anomalies. Query = remaining coils.
- Second axis: unseen fault family (hold out Electric or WorkRoll).
- Required baselines: transferred-std max-z, Mahalanobis with pooled covariance, pooled model +
  fine-tuning, ProtoNet, first-order MAML/Reptile, per-product models with full data (upper bound).
- Compute: torch here is CPU-only and the GPU is a 4 GB GTX 1050 Ti. A small MLP/autoencoder with
  second-order MAML on 51 features is fine on CPU; transformers are out of scope.

Protocol caveat: the cold-start table selects support rows using labels (first N *normal* coils), the
usual one-class assumption. With the first N coils unfiltered (~5% contaminated) the transferred-std
baseline barely moves: ds4 0.879 (N=5) / 0.912 (N=10), ds6 0.819 / 0.825. Report both settings.

## Risks

1. The simple 2-sample baseline may not be beatable by a meaningful margin. Test this first.
2. Both datasets are synthetic; TCM is noise around a physics model. Reviewers will ask for real data.
   A second, real multi-task dataset would strengthen the paper considerably.
3. MAML for few-shot industrial anomaly detection exists (Frikha et al. AAAI 2021 on CNC milling;
   MAML-VAE for facility management; MAML + LSTM-AE on CNC machines; TranAD). Novelty has to be the
   task formulation and benchmark on TCM, where no few-shot/meta-learning results were found
   (two searches, not exhaustive).
4. No published baselines exist for these exact files. The authors' ICCS 2024 paper (Jakubowski et al.,
   "Assessment of Explainable Anomaly Detection for Monitoring of Cold Rolling Process",
   doi 10.1007/978-3-031-63775-9_24) uses an earlier 4-stand, 42-variable, 3%-anomaly version: best
   PRAUC 0.81 (autoencoder), Isolation Forest 0.39, LOF 0.60. It has no few-shot, transfer or
   meta-learning experiments. Numbers are not directly comparable to the 5-stand Zenodo files.

## Not done

- (Superseded: MAML has since been trained, see the last section.)
- The labelled K-shot learning curve (`scripts/02_baselines.py`, section 5) was too slow and did not finish.
- Single seed and single split for all numbers; no confidence intervals.

## MAML vs the 2-sample baseline (2026-10-12, `scripts/06_maml.py`, `results/06_maml.txt`)

Setup. Tasks = products. Meta-train on 20 products (ds3 + ds4), 4 ds4 products for meta-validation
(early stopping, inner learning rate). Test on ds5/ds6 only. 46 features (mileage dropped), scaler and
transferred spread fitted on meta-train normals. Model: MLP 64-64-1, 3000 meta-iterations, 3 seeds.
- **One-class MAML** (Frikha et al. structure): inner loop = 3 gradient steps on N normal coils only;
  outer loss = BCE on a labelled query (48 normal + 16 anomalous coils) of the same product. Second order.
- **Pooled**: same network and episodes, no inner loop during training. Tested with no adaptation and
  with the identical inner loop as fine-tuning.
- Two input variants: `raw` (globally standardised) and `ctx` (centred on the support mean, scaled by
  the transferred spread, i.e. the baseline's z-vector).
- Evaluation: per-product AUPRC on all rows after the product's first 50 coils, 5 support draws
  (consecutive blocks of N coils), averaged over products. ± is the std over 3 seeds.

Mean AUPRC:

| Group | Method | N=2 | N=5 | N=10 |
|---|---|---|---|---|
| ds5, 4 unseen products | transferred-std max-z | 0.805 | 0.847 | 0.854 |
| | Pooled-raw, no adaptation | 0.933±0.012 | 0.933±0.012 | 0.933±0.012 |
| | MAML-raw | 0.945±0.005 | 0.945±0.005 | 0.945±0.005 |
| | Pooled-ctx, no adaptation | 0.933±0.003 | 0.941±0.002 | 0.952±0.002 |
| | MAML-ctx | 0.940±0.004 | 0.949±0.005 | 0.960±0.004 |
| 6 late-arriving unseen products, support = first N coils unfiltered | transferred-std max-z | 0.769 | 0.802 | 0.815 |
| | Pooled-raw, no adaptation | 0.921±0.016 | 0.921±0.016 | 0.921±0.016 |
| | MAML-raw | 0.902±0.007 | 0.908±0.005 | 0.899±0.003 |
| | Pooled-ctx, no adaptation | 0.913±0.004 | 0.913±0.003 | 0.918±0.009 |
| | MAML-ctx | 0.927±0.006 | 0.930±0.009 | 0.933±0.008 |
| same 6 products, support = first N normal coils | transferred-std max-z | 0.806 | 0.817 | 0.821 |
| | Pooled-ctx, no adaptation | 0.921±0.004 | 0.921±0.004 | 0.931±0.007 |
| | MAML-ctx | 0.935±0.008 | 0.937±0.011 | 0.949±0.005 |
| ds6, 20 products seen in training (drift only) | transferred-std max-z | 0.800 | 0.819 | 0.827 |
| | Pooled-ctx, no adaptation | 0.917±0.001 | 0.934±0.001 | 0.943±0.001 |
| | MAML-ctx | 0.923±0.008 | 0.938±0.006 | 0.945±0.002 |

Fine-tuning the pooled network with the same inner loop changed nothing or hurt (see results file).
Max-z with the product's own statistics from all its normal rows scores 0.89-0.91 on the same queries.

What the numbers say:
1. **Every neural model beats the 2-sample baseline by 0.09-0.16 AUPRC**, and also beats max-z with
   full product statistics. The largest gains are on Electric and WorkRoll faults (late products, N=5,
   unfiltered: Electric 0.805 -> 0.940, WorkRoll 0.583 -> 0.786, Reduction 0.737 -> 0.884).
2. **Most of that gain is not meta-learning.** A plain pooled network with zero adaptation and zero
   support coils (Pooled-raw) already reaches 0.92-0.93 on unseen products. The baseline is unsupervised;
   the networks were trained with labelled faults of the same four families. That is the main difference.
3. **MAML adds about +0.01 to +0.02 over the pooled network** in the support-centred variant on unseen
   products (+0.007 to +0.018). Seed ranges separate in only 4 of 9 unseen-product comparisons, so with
   3 seeds this is suggestive, not established. On seen products the difference is +0.003 to +0.006,
   within noise.
4. MAML-raw ignores the support (flat in N) and is hurt by contaminated support (0.90 vs 0.92 pooled).
   Support-centred input is the variant to keep.

Against the criterion set before the run (beat both the heuristic and pretrain+finetune by more than the
seed std at N in {2,5,10} on unseen products): **met against the heuristic, only marginally and
inconsistently met against the pooled network.**

Consequence for the paper: "MAML beats a 2-sample heuristic" is true but a reviewer will attribute it
to supervised fault labels. A paper whose headline is MAML needs the +0.01-0.02 edge confirmed (10+
seeds, paired test) and probably a setting where adaptation matters more than it does here. The
stronger, already-supported finding is that labelled fault knowledge transfers across products and
through drift in this simulator.

Caveats on this run: the MAML-vs-pooled difference is a mean over 10 unseen products and 3 seeds;
per-product scores were not kept and the trained weights were not saved, so no paired test over products
exists yet (the script now saves weights). In the filtered-support setting the last support draw at N=10
can reach 2-3 rows past row 50 and so overlap the query; the unfiltered setting is clean.

Next experiment: label-free one-class MAML (inner and outer loss on normal coils only, no fault labels)
against the 2-sample heuristic. That is the like-for-like test of meta-learning. If it does not beat
0.80-0.85, the supportable paper is the supervised-transfer finding, not a MAML paper.

Not done: unseen-fault-family test for the neural models; unsupervised neural baseline (autoencoder,
no fault labels); more than 3 seeds; first-order MAML / Reptile / ProtoNet; hyperparameter search
beyond the inner learning rate.

## X-IIoTID: where meta-learning is needed (2026-10-12, `scripts/07_xiiotid_need_check.py`)

Direction: the paper focuses on IIoT in the Industry 5.0 sense, with meta-learning as the goal.
X-IIoTID (Al-Hawawreh et al., IIoT testbed, `data/xiiotid/`, 355 MB; licence listed as "Unknown" on
Kaggle, original on IEEE DataPort): 820,834 flows, 59 usable features (network, host resource, alert
and log features), 421,417 normal, 18 attack types from 28 to 141,261 flows.

Check: attack-vs-normal detection, gradient boosting, subsample capped at 8,000 flows per attack plus
80,000 normal, random 70/30 flow split. AUPRC, held-out attack vs normal, mean over 18 attacks:

| Trained with the attack | Attack unseen | K=1 | K=5 | K=10 |
|---|---|---|---|---|
| 0.909 | 0.562 | 0.52 / 0.70 | 0.78 / 0.79 | 0.85 / 0.84 |

K-shot cells: logistic regression on the support alone / pooled model retrained with up-weighted support
(K attack flows + 10K normal flows, 2 draws).

- 9 of 18 attacks fall below 0.5 when unseen: Modbus_register_reading 0.080, Discovering_resources 0.093,
  fuzzing 0.011, MitM 0.008, crypto-ransomware 0.198, RDOS 0.356, Fake_notification 0.396, C&C 0.447,
  TCP Relay 0.481. Unlike TCM, a pooled model does not transfer to new tasks here.
- Simple K-shot methods leave a gap at K=5-10 on several of them: Discovering_resources 0.55-0.65 vs 0.99
  seen, C&C 0.78-0.85 vs 0.98, TCP Relay 0.77-0.91 vs 0.94, crypto-ransomware 0.75-0.94 vs 0.85,
  fuzzing 0.15-0.26 vs 0.81. Others are solved by K=5 (Modbus 0.99, Exfiltration 0.99, RDOS 0.95-1.00).
- This is the setting where meta-learning has room: new attack type, K = 1-10 labelled flows.

Caveats: single split and subsample; random rather than time-based split (flows of one attack burst sit
on both sides); MitM (117 flows) and Fake_notification (28) are too small to trust; no MAML trained on
this dataset yet; few-shot meta-learning for IoT intrusion detection is an active area (a 2026 survey
counts MAML in 4 of 8 meta-learning studies), so novelty needs checking against X-IIoTID specifically.

## MAML on X-IIoTID: new attack type from K labelled flows (2026-10-12, `scripts/08_maml_xiiotid.py`)

Setup. 16 attack types as tasks (MitM and Fake_notification dropped, too few flows). 4-fold
cross-validation over attack types: each fold holds out 4 attacks for test, 2 for validation, trains on 10.
Support = K attack flows from the earliest 20% of that attack + 10K normal flows; query = later flows of
the attack (up to 3000) + 10,000 held-out normal flows. MLP 79-64-64-1, 5 inner steps, second-order MAML,
2000 meta-iterations, 3 seeds, 5 support draws. Inner learning rate and fine-tuning settings chosen on
the validation attacks. Mean AUPRC over the 16 unseen attacks (± std over seeds):

| Method | K=1 | K=5 | K=10 |
|---|---|---|---|
| Logistic regression on the support only | 0.816 | 0.924 | 0.939 |
| Pooled network, no adaptation | 0.577±0.010 | 0.577±0.010 | 0.577±0.010 |
| Pooled network + fine-tuning | 0.878±0.009 | 0.928±0.004 | 0.935±0.012 |
| MAML | 0.899±0.008 | 0.938±0.004 | 0.947±0.005 |

- Adaptation is necessary here: without it the pooled network scores 0.577.
- MAML is the best method at every K. Over fine-tuning: +0.021 (K=1), +0.010 (K=5), +0.012 (K=10);
  better by more than 0.01 on 9/16 attacks at K=1 (worse on 1), 3/16 at K=5 (worse on 2), 4/16 at K=10
  (worse on 2).
- The clear gain is at K=1 (0.899 vs 0.878 fine-tuning, 0.816 logistic regression). At K=5 and K=10 a
  logistic regression on 5-10 attack flows plus 50-100 normal flows is within 0.01-0.015 of MAML.
- Still unsolved for every method at K=5: fuzzing (0.50-0.60) and Discovering_resources (0.70-0.75).
- Largest MAML gains at K=5: insider_malcious 0.886 -> 0.960, fuzzing 0.501 -> 0.595. Largest loss:
  Discovering_resources 0.753 -> 0.699.

Caveats: 3 seeds; normal flows split randomly, not by time; validation attacks for folds 2-3 are easy
(val AUPRC 0.95-1.00), so model selection there is weak; no ProtoNet / first-order MAML / Reptile;
inner learning rate 0.2 diverged and was removed after a smoke run.

## MAML on TCM with tasks = fault labels (the experiment the draft abstract describes) - 2026-10-13

`scripts/09_maml_tcm_faults.py`, outputs `results/09_{stand_aug,family_aug,stand_noaug}.{txt,json}`.
Setup: ds3-6 pooled, coils with two faults dropped, each coil z-scored against its own product's normal
coils (signed log) plus two summary inputs (max |z|, mean of top-3 |z|). Task = one of 15 stand-specific
fault labels vs normal (Reduction is always in meta-train). Support = K faulty + 10K normal coils, 5 inner
steps, second-order MAML, 3 seeds, 5 support draws, query = 70% of the fault's coils + 10,000 normal coils.
Training episodes use stand-permutation augmentation (stand indices shuffled per episode), for MAML and
for the pooled model alike. Mean AUPRC over the 15 held-out faults:

**New variation (all faults of one stand held out; all four categories seen in training)**

| method | K=1 | K=5 | K=10 |
|--|--|--|--|
| Max \|z\| (no fault labels) | 0.886 | 0.886 | 0.886 |
| LogReg on support only | 0.279 | 0.866 | 0.970 |
| Pooled, no adaptation | 0.975 | 0.975 | 0.975 |
| Pooled + fine-tune | 0.967 | 0.974 | 0.978 |
| MAML | 0.976 | 0.981 | 0.983 |

**New category (a whole fault family held out)**

| method | K=1 | K=5 | K=10 |
|--|--|--|--|
| Max \|z\| (no fault labels) | 0.886 | 0.886 | 0.886 |
| LogReg on support only | 0.279 | 0.866 | 0.970 |
| Pooled, no adaptation | 0.842 | 0.842 | 0.842 |
| Pooled + fine-tune | 0.802 | 0.865 | 0.890 |
| MAML | 0.837 | 0.897 | 0.910 |

- Without the augmentation everything learned fails on a new stand: pooled 0.015, fine-tune 0.185-0.724,
  MAML 0.144-0.360 (the network memorises where training faults sit; MAML query loss before = after).
- New variation: detection is high (0.98) but adaptation adds little: MAML minus no-adaptation is
  +0.001 / +0.006 / +0.008, MAML minus fine-tune +0.009 / +0.007 / +0.004.
- New category: adaptation matters and MAML beats fine-tuning (+0.035 / +0.032 / +0.020; better on 10/15
  faults at K=5, worse on 0). Unseen Electric faults: 0.77-0.82 without adaptation -> 0.85-0.93 with MAML
  at K=5. But at K=1 MAML (0.837) is below the label-free max |z| (0.886), and at K=10 LogReg on the
  support alone (0.970) beats MAML (0.910).
- Owed before submission: 10+ seeds with a paired test, first-order MAML and ProtoNet, a no-summary-input
  ablation, product statistics computed without the test normals.


## Paper experiment (scripts/10 + 11, 10 seeds, leak-free splits), 2026-10-21

Source: results/runs/*.json; full tables in results/11_tables.md; paper in draft/MAML_TCM_paper.docx (10 pages, ICBDAIA27 limit 8-10 pages).


### New variation (one stand held out): AUPRC, mean over 15 held-out faults, 10 seeds (± 95% CI over seeds)

| Method | K=1 | K=5 | K=10 |
|---|---|---|---|
| Max \|z\| (no fault labels) | 0.897 ± 0.000 | 0.897 ± 0.000 | 0.897 ± 0.000 |
| LogReg on support | 0.351 ± 0.000 | 0.894 ± 0.000 | 0.979 ± 0.000 |
| Pooled, no adaptation | 0.980 ± 0.002 | 0.980 ± 0.002 | 0.980 ± 0.002 |
| Pooled + fine-tune | 0.966 ± 0.010 | 0.979 ± 0.003 | 0.984 ± 0.002 |
| ProtoNet | 0.976 ± 0.005 | 0.992 ± 0.001 | 0.992 ± 0.001 |
| FOMAML | 0.977 ± 0.003 | 0.981 ± 0.002 | 0.983 ± 0.002 |
| MAML | 0.981 ± 0.004 | 0.985 ± 0.003 | 0.987 ± 0.003 |

### New variation (one stand held out): AUROC, mean over 15 held-out faults, 10 seeds (± 95% CI over seeds)

| Method | K=1 | K=5 | K=10 |
|---|---|---|---|
| Max \|z\| (no fault labels) | 0.974 ± 0.000 | 0.974 ± 0.000 | 0.974 ± 0.000 |
| LogReg on support | 0.849 ± 0.000 | 0.990 ± 0.000 | 0.998 ± 0.000 |
| Pooled, no adaptation | 0.997 ± 0.000 | 0.997 ± 0.000 | 0.997 ± 0.000 |
| Pooled + fine-tune | 0.994 ± 0.002 | 0.997 ± 0.000 | 0.998 ± 0.000 |
| ProtoNet | 0.997 ± 0.001 | 0.999 ± 0.000 | 0.999 ± 0.000 |
| FOMAML | 0.997 ± 0.001 | 0.998 ± 0.000 | 0.998 ± 0.000 |
| MAML | 0.998 ± 0.001 | 0.998 ± 0.001 | 0.998 ± 0.001 |

### New variation (one stand held out): MAML vs each method, Wilcoxon signed-rank over faults (AUPRC), Holm-adjusted p

| Compared with | K=1: Δ, wins/losses, p | K=5: Δ, wins/losses, p | K=10: Δ, wins/losses, p |
|---|---|---|---|
| Max \|z\| (no fault labels) | +0.084, 11/0, p=0.00932 | +0.088, 11/0, p=0.00749 | +0.089, 11/0, p=0.00749 |
| LogReg on support | +0.630, 15/0, p=0.000366 | +0.091, 13/0, p=0.00589 | +0.007, 7/0, p=0.0192 |
| Pooled, no adaptation | +0.001, 1/0, p=0.096 | +0.006, 4/0, p=0.00749 | +0.007, 4/0, p=0.00737 |
| Pooled + fine-tune | +0.014, 5/0, p=0.033 | +0.006, 4/0, p=0.00749 | +0.003, 2/0, p=0.00749 |
| ProtoNet | +0.005, 2/2, p=0.433 | -0.007, 0/5, p=0.00749 | -0.005, 0/5, p=0.00749 |
| FOMAML | +0.003, 3/0, p=0.00427 | +0.004, 4/0, p=0.00589 | +0.004, 4/0, p=0.00589 |

### New variation (one stand held out): per fault, AUPRC at K=5 (mean over seeds)

| Fault | Max \|z\| (no fault labels) | LogReg on support | Pooled, no adaptation | Pooled + fine-tune | ProtoNet | FOMAML | MAML |
|---|---|---|---|---|---|---|---|
| Bearing_1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Bearing_2 | 0.980 | 0.976 | 0.995 | 0.995 | 0.999 | 0.996 | 0.998 |
| Bearing_3 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Bearing_4 | 1.000 | 0.976 | 0.997 | 0.997 | 1.000 | 0.996 | 0.997 |
| Bearing_5 | 0.890 | 0.822 | 0.893 | 0.878 | 0.939 | 0.906 | 0.919 |
| Electric_1 | 0.747 | 0.808 | 0.994 | 0.993 | 0.999 | 0.994 | 0.998 |
| Electric_2 | 0.786 | 0.824 | 0.996 | 0.996 | 0.999 | 0.997 | 0.998 |
| Electric_3 | 0.780 | 0.940 | 0.998 | 0.998 | 1.000 | 0.999 | 1.000 |
| Electric_4 | 0.820 | 0.887 | 0.997 | 0.997 | 0.999 | 0.997 | 0.998 |
| Electric_5 | 0.799 | 0.881 | 0.999 | 1.000 | 1.000 | 0.999 | 1.000 |
| WorkRoll_1 | 0.999 | 0.930 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| WorkRoll_2 | 0.913 | 0.816 | 0.953 | 0.961 | 0.983 | 0.962 | 0.973 |
| WorkRoll_3 | 0.958 | 0.842 | 0.986 | 0.987 | 0.994 | 0.982 | 0.989 |
| WorkRoll_4 | 0.937 | 0.868 | 0.970 | 0.972 | 0.994 | 0.976 | 0.977 |
| WorkRoll_5 | 0.853 | 0.838 | 0.919 | 0.911 | 0.972 | 0.915 | 0.934 |

### New variation (one stand held out): adaptation time per new fault (K=5, CPU, ms)

- Max \|z\| (no fault labels): 0.00 ms
- LogReg on support: 156.01 ms
- Pooled, no adaptation: 0.00 ms
- Pooled + fine-tune: 16.72 ms
- ProtoNet: 1.34 ms
- FOMAML: 5.98 ms
- MAML: 5.27 ms

### New category (one fault family held out): AUPRC, mean over 15 held-out faults, 10 seeds (± 95% CI over seeds)

| Method | K=1 | K=5 | K=10 |
|---|---|---|---|
| Max \|z\| (no fault labels) | 0.897 ± 0.000 | 0.897 ± 0.000 | 0.897 ± 0.000 |
| LogReg on support | 0.351 ± 0.000 | 0.894 ± 0.000 | 0.979 ± 0.000 |
| Pooled, no adaptation | 0.874 ± 0.007 | 0.874 ± 0.007 | 0.874 ± 0.007 |
| Pooled + fine-tune | 0.744 ± 0.042 | 0.891 ± 0.007 | 0.940 ± 0.005 |
| ProtoNet | 0.670 ± 0.019 | 0.816 ± 0.015 | 0.831 ± 0.015 |
| FOMAML | 0.864 ± 0.016 | 0.895 ± 0.006 | 0.906 ± 0.007 |
| MAML | 0.855 ± 0.013 | 0.917 ± 0.008 | 0.929 ± 0.007 |

### New category (one fault family held out): AUROC, mean over 15 held-out faults, 10 seeds (± 95% CI over seeds)

| Method | K=1 | K=5 | K=10 |
|---|---|---|---|
| Max \|z\| (no fault labels) | 0.974 ± 0.000 | 0.974 ± 0.000 | 0.974 ± 0.000 |
| LogReg on support | 0.849 ± 0.000 | 0.990 ± 0.000 | 0.998 ± 0.000 |
| Pooled, no adaptation | 0.977 ± 0.002 | 0.977 ± 0.002 | 0.977 ± 0.002 |
| Pooled + fine-tune | 0.947 ± 0.011 | 0.985 ± 0.001 | 0.992 ± 0.001 |
| ProtoNet | 0.924 ± 0.005 | 0.972 ± 0.003 | 0.975 ± 0.003 |
| FOMAML | 0.977 ± 0.003 | 0.983 ± 0.001 | 0.986 ± 0.001 |
| MAML | 0.975 ± 0.003 | 0.987 ± 0.002 | 0.990 ± 0.002 |

### New category (one fault family held out): MAML vs each method, Wilcoxon signed-rank over faults (AUPRC), Holm-adjusted p

| Compared with | K=1: Δ, wins/losses, p | K=5: Δ, wins/losses, p | K=10: Δ, wins/losses, p |
|---|---|---|---|
| Max \|z\| (no fault labels) | -0.042, 3/9, p=0.0603 | +0.020, 5/7, p=0.804 | +0.032, 5/7, p=0.804 |
| LogReg on support | +0.504, 15/0, p=0.000366 | +0.023, 10/2, p=0.0707 | -0.050, 0/12, p=0.00153 |
| Pooled, no adaptation | -0.019, 0/8, p=0.00787 | +0.043, 10/0, p=0.00153 | +0.055, 11/0, p=0.00153 |
| Pooled + fine-tune | +0.111, 12/0, p=0.00171 | +0.026, 11/0, p=0.00604 | -0.011, 2/8, p=0.0302 |
| ProtoNet | +0.185, 14/0, p=0.000366 | +0.101, 12/0, p=0.000732 | +0.098, 12/0, p=0.000732 |
| FOMAML | -0.009, 0/5, p=0.121 | +0.022, 10/0, p=0.00171 | +0.023, 10/1, p=0.00183 |

### New category (one fault family held out): per fault, AUPRC at K=5 (mean over seeds)

| Fault | Max \|z\| (no fault labels) | LogReg on support | Pooled, no adaptation | Pooled + fine-tune | ProtoNet | FOMAML | MAML |
|---|---|---|---|---|---|---|---|
| Bearing_1 | 1.000 | 1.000 | 1.000 | 0.999 | 0.995 | 0.999 | 1.000 |
| Bearing_2 | 0.980 | 0.976 | 0.976 | 0.979 | 0.968 | 0.973 | 0.978 |
| Bearing_3 | 1.000 | 0.999 | 0.999 | 1.000 | 1.000 | 0.999 | 0.999 |
| Bearing_4 | 1.000 | 0.976 | 0.990 | 0.990 | 0.971 | 0.988 | 0.990 |
| Bearing_5 | 0.890 | 0.822 | 0.831 | 0.812 | 0.754 | 0.857 | 0.854 |
| Electric_1 | 0.747 | 0.808 | 0.787 | 0.819 | 0.627 | 0.819 | 0.876 |
| Electric_2 | 0.786 | 0.824 | 0.820 | 0.842 | 0.679 | 0.857 | 0.887 |
| Electric_3 | 0.780 | 0.940 | 0.811 | 0.880 | 0.615 | 0.830 | 0.887 |
| Electric_4 | 0.820 | 0.887 | 0.856 | 0.886 | 0.744 | 0.879 | 0.914 |
| Electric_5 | 0.799 | 0.881 | 0.838 | 0.900 | 0.671 | 0.863 | 0.931 |
| WorkRoll_1 | 0.999 | 0.930 | 0.987 | 0.981 | 0.988 | 0.984 | 0.990 |
| WorkRoll_2 | 0.913 | 0.816 | 0.811 | 0.811 | 0.821 | 0.872 | 0.879 |
| WorkRoll_3 | 0.958 | 0.842 | 0.858 | 0.864 | 0.878 | 0.880 | 0.892 |
| WorkRoll_4 | 0.937 | 0.868 | 0.835 | 0.860 | 0.840 | 0.877 | 0.900 |
| WorkRoll_5 | 0.853 | 0.838 | 0.717 | 0.739 | 0.687 | 0.753 | 0.780 |

### New category (one fault family held out): adaptation time per new fault (K=5, CPU, ms)

- Max \|z\| (no fault labels): 0.00 ms
- LogReg on support: 126.77 ms
- Pooled, no adaptation: 0.00 ms
- Pooled + fine-tune: 12.63 ms
- ProtoNet: 0.63 ms
- FOMAML: 4.16 ms
- MAML: 4.65 ms

### Ablation: AUPRC (mean over faults, seeds 0-2)

| Setting | Stand augmentation | Summary inputs | Method | K=1 | K=5 | K=10 |
|---|---|---|---|---|---|---|
| stand | no | no | Pooled, no adaptation | 0.030 | 0.030 | 0.030 |
| stand | no | no | Pooled + fine-tune | 0.263 | 0.619 | 0.778 |
| stand | no | no | MAML | 0.207 | 0.358 | 0.437 |
| stand | no | yes | Pooled, no adaptation | 0.580 | 0.580 | 0.580 |
| stand | no | yes | Pooled + fine-tune | 0.590 | 0.739 | 0.803 |
| stand | no | yes | MAML | 0.615 | 0.779 | 0.816 |
| stand | yes | no | Pooled, no adaptation | 0.944 | 0.944 | 0.944 |
| stand | yes | no | Pooled + fine-tune | 0.935 | 0.959 | 0.968 |
| stand | yes | no | MAML | 0.951 | 0.977 | 0.980 |
| stand | yes | yes | Pooled, no adaptation | 0.980 | 0.980 | 0.980 |
| stand | yes | yes | Pooled + fine-tune | 0.969 | 0.980 | 0.985 |
| stand | yes | yes | MAML | 0.979 | 0.984 | 0.986 |
| family | no | no | Pooled, no adaptation | 0.248 | 0.248 | 0.248 |
| family | no | no | Pooled + fine-tune | 0.335 | 0.720 | 0.852 |
| family | no | no | MAML | 0.354 | 0.586 | 0.654 |
| family | no | yes | Pooled, no adaptation | 0.745 | 0.745 | 0.745 |
| family | no | yes | Pooled + fine-tune | 0.691 | 0.795 | 0.855 |
| family | no | yes | MAML | 0.712 | 0.852 | 0.888 |
| family | yes | no | Pooled, no adaptation | 0.367 | 0.367 | 0.367 |
| family | yes | no | Pooled + fine-tune | 0.441 | 0.647 | 0.740 |
| family | yes | no | MAML | 0.439 | 0.646 | 0.713 |
| family | yes | yes | Pooled, no adaptation | 0.873 | 0.873 | 0.873 |
| family | yes | yes | Pooled + fine-tune | 0.761 | 0.891 | 0.936 |
| family | yes | yes | MAML | 0.851 | 0.913 | 0.926 |
