MODEL G PAIRWISE RANKING EXPERIMENT
============================================================

Input: C:\Users\Nick\PycharmProjects\pythonProject5\reports\model_G_class_weight_predictions.csv
Compounds: 1059
Actives: 97
Decoys: 962
Scaffolds: 43
Folds used: 3 and 4 only
Folds 0, 1 and 2: untouched
Features: Model G five-feature set only

Methods:
1. RankSVM
2. Pairwise logistic ranking
3. LambdaRank-style NDCG-weighted pairwise logistic ranking

IMPORTANT: LambdaRank_Style is a custom linear LambdaRank-inspired implementation, not LightGBM LambdaRank.

POOLED METRICS
           method  n_compounds  n_actives  roc_auc  average_precision  precision_1pct  recall_1pct  enrichment_1pct  precision_5pct  recall_5pct  enrichment_5pct  ndcg_1   ndcg_5  ndcg_10  ndcg_20
 Model_G_baseline         1059         97 0.722014           0.400431        1.000000     0.113402        10.917526        0.566038     0.309278         6.179732     1.0 1.000000 1.000000 0.894071
          RankSVM         1059         97 0.731455           0.344154        0.909091     0.103093         9.925023        0.471698     0.257732         5.149776     1.0 1.000000 0.921602 0.770340
Pairwise_Logistic         1059         97 0.730351           0.341451        0.818182     0.092784         8.932521        0.452830     0.247423         4.943785     1.0 1.000000 0.857981 0.765989
 LambdaRank_Style         1059         97 0.500000           0.091596        0.181818     0.020619         1.985005        0.113208     0.061856         1.235946     0.0 0.383566 0.248908 0.160637

BOOTSTRAP SUMMARY
           method    metric  mean_difference    ci_2_5   ci_97_5  valid_replicates
          RankSVM delta_auc         0.008689 -0.012755  0.027670              2000
          RankSVM  delta_ap        -0.055576 -0.100299 -0.021625              2000
Pairwise_Logistic delta_auc         0.007714 -0.012180  0.025406              2000
Pairwise_Logistic  delta_ap        -0.057807 -0.100769 -0.025356              2000
 LambdaRank_Style delta_auc        -0.225041 -0.302163 -0.157654              2000
 LambdaRank_Style  delta_ap        -0.312833 -0.461664 -0.179532              2000
