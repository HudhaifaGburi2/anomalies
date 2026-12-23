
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
