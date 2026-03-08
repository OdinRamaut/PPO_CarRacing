# Training Convergence Report

*Note: Metrics labeled 'Final' are averaged over the last 10% of the training steps to evaluate true convergence stability, avoiding variance from single episodes.*

| Experiment ID | Final Return (Mean ± SD) | Max Return | Final Avg Speed | Final Avg Jerk | Final Ep Length | Steps | Resumes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline_Earlystop_Threshold_20_50_80_environment.early_stop.enabled=True,environment.early_stop.threshold=-20.0,experiment_name=Baseline_Earlystop_Threshold_20_50_80 | 34.35 ± 76.34 | 231.06 | 8.58 | 0.7771 | 965 | 499,712 | 0 |
| Baseline_Earlystop_Threshold_20_50_80_environment.early_stop.enabled=True,environment.early_stop.threshold=-50.0,experiment_name=Baseline_Earlystop_Threshold_20_50_80 | 368.32 ± 193.54 | 817.60 | 28.43 | 0.6227 | 1000 | 499,712 | 0 |
| Baseline_Earlystop_Threshold_20_50_80_environment.early_stop.enabled=True,environment.early_stop.threshold=-80.0,experiment_name=Baseline_Earlystop_Threshold_20_50_80 | 141.80 ± 120.97 | 479.86 | 14.51 | 0.8155 | 1000 | 499,712 | 0 |
