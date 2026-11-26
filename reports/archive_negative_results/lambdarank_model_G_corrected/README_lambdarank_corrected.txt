CORRECTED LAMBDARANK-STYLE MODEL G EXPERIMENT
=================================================================

Input: C:\Users\Nick\PycharmProjects\pythonProject5\reports\model_G_class_weight_predictions.csv
Compounds: 1059
Actives: 97
Decoys: 962
Folds used: 3 and 4 only
Folds 0, 1 and 2: untouched
Features: Model G five-feature set only
Initialization: pairwise logistic coefficients
Gradient: corrected negative pairwise logistic gradient
Method: custom linear LambdaRank-style approximation

FOLD METRICS
              method  train_fold  test_fold  n_compounds  n_actives  roc_auc  average_precision  precision_1pct  recall_1pct  enrichment_1pct  precision_5pct  recall_5pct  enrichment_5pct  ndcg_1   ndcg_5  ndcg_10  ndcg_20  train_score_sd  test_score_sd  test_unique_scores
LambdaRank_Corrected           4          3          533         49 0.711208           0.313212        0.666667     0.081633         7.251701        0.481481     0.265306         5.237339     1.0 0.868795  0.63322 0.589175        1.174028       1.107678                 533
LambdaRank_Corrected           3          4          526         48 0.731520           0.505833        1.000000     0.125000        10.958333        0.666667     0.375000         7.305556     1.0 1.000000  1.00000 0.932500        0.918997       1.094516                 526

POOLED METRICS
              method  n_compounds  n_actives  roc_auc  average_precision  precision_1pct  recall_1pct  enrichment_1pct  precision_5pct  recall_5pct  enrichment_5pct  ndcg_1  ndcg_5  ndcg_10  ndcg_20  score_mean  score_sd  score_min  score_max  unique_scores
    Model_G_baseline         1059         97 0.722014           0.400431             1.0     0.113402        10.917526        0.566038     0.309278         6.179732     1.0     1.0      1.0 0.894071    0.107403  0.132641   0.004526   0.961757           1059
LambdaRank_Corrected         1059         97 0.719785           0.410495             1.0     0.113402        10.917526        0.622642     0.340206         6.797705     1.0     1.0      1.0 0.896029    0.057083  1.104259  -2.374549   6.621299           1059

BOOTSTRAP SUMMARY
   metric  mean_difference    ci_2_5  ci_97_5  valid_replicates
delta_auc        -0.002674 -0.016046 0.010667              2000
 delta_ap         0.009917 -0.002185 0.024556              2000

OPTIMIZATION DIAGNOSTICS
 fold  outer_iteration  optimizer_success  optimizer_status                                optimizer_message  iterations  function_evaluations  objective_before  objective_after  objective_decreased  pair_weight_sum  pair_weight_min  pair_weight_max  coefficient_norm  train_score_mean  train_score_sd  test_score_mean  test_score_sd  test_unique_scores  train_fold
    3                1               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           8                    10          0.148839         0.139430                 True              1.0     1.533203e-08         0.000392          1.313367      1.188741e-15        1.164601         0.039292       1.154523                 533           4
    3                2               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           8                    10          0.129198         0.128822                 True              1.0     1.592221e-08         0.000374          1.315551      1.161724e-15        1.181975         0.010321       1.135254                 533           4
    3                3               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           7                    10          0.128773         0.128726                 True              1.0     1.619231e-08         0.000373          1.303130      1.121199e-15        1.176371        -0.009860       1.115273                 533           4
    3                4               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           6                     8          0.128692         0.128686                 True              1.0     1.633610e-08         0.000373          1.301843      1.121199e-15        1.172504        -0.016774       1.107610                 533           4
    3                5               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           5                     7          0.128723         0.128722                 True              1.0     1.631385e-08         0.000373          1.301367      1.107690e-15        1.173999        -0.017151       1.107774                 533           4
    3                6               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           4                     6          0.128667         0.128666                 True              1.0     1.630673e-08         0.000373          1.301041      1.148215e-15        1.174465        -0.017164       1.107841                 533           4
    3                7               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           4                     7          0.128746         0.128746                 True              1.0     1.631469e-08         0.000373          1.300721      1.107690e-15        1.173623        -0.018296       1.107227                 533           4
    3                8               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           2                     4          0.128690         0.128690                 True              1.0     1.631421e-08         0.000373          1.300998      1.148215e-15        1.174028        -0.017796       1.107678                 533           4
    4                1               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL          10                    13          0.283158         0.257423                 True              1.0     2.390798e-08         0.000489          0.943186      1.543064e-15        0.879753        -0.032424       0.993073                 526           3
    4                2               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           9                    11          0.228251         0.217856                 True              1.0     1.737204e-08         0.000420          1.325222      3.239435e-15        0.957731         0.198595       1.158330                 526           3
    4                3               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           9                    12          0.248813         0.240660                 True              1.0     2.175439e-08         0.000446          0.976790      1.729698e-15        0.894856        -0.018925       1.032187                 526           3
    4                4               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           8                    11          0.227201         0.221715                 True              1.0     1.776939e-08         0.000422          1.272198      3.082796e-15        0.935491         0.166782       1.123148                 526           3
    4                5               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           9                    12          0.237192         0.233127                 True              1.0     2.063922e-08         0.000436          1.023593      1.959658e-15        0.901069         0.018639       1.047722                 526           3
    4                6               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           8                    11          0.226696         0.223749                 True              1.0     1.826747e-08         0.000425          1.237191      2.929489e-15        0.923181         0.145065       1.101533                 526           3
    4                7               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           9                    12          0.236366         0.233716                 True              1.0     2.049450e-08         0.000436          1.031630      2.039644e-15        0.895664         0.030060       1.044760                 526           3
    4                8               True                 0 CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL           8                    11          0.225970         0.223937                 True              1.0     1.846077e-08         0.000425          1.214833      2.829506e-15        0.918997         0.132960       1.094516                 526           3