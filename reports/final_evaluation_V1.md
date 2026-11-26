```
FINAL MODEL EVALUATION RECORD, tag V1, 2026-11-26T16:19
Not an experiment: no declaration, no prediction, no gate, no verdict. Production = bagged W (w_production_v3) and C (c_production_v2). C remains NOT CONFIRMED (earlier logged status).

STAMP (sha256 first 16 / bytes):
  c_production_v2.joblib           ec2efbf5ce07312f    13,834,074  2026-11-24T05:19:32
  w_production_v3.joblib           e45edb2d643ec152     8,139,210  2026-11-24T05:19:33
  phase3_table_newC2.csv           4ce9c1faf22eb4f9     1,232,007  2026-11-24T05:20:01
  e212_production_info.json        c119be1a9f99d80a           567  2026-11-24T05:20:01
  e196_result.json                 cc96ec2e591e854d           245  2026-11-24T00:52:42
  e196_table.csv                   8a8187ffccdb8d3e         8,604  2026-11-24T00:52:42
  e179_layerA_rows.csv             b6d0e1a3147ccdb0       177,359  2026-11-22T19:04:08
  e179_lofo_summary.csv            b43c9a0d61e61d69         2,768  2026-11-22T18:14:06
  e198_known_drug_panel.csv        f3978ddbce69b669         4,152  2026-11-23T16:57:07

RECOMPUTED ON THE CURRENT POOL (1414 positives, 27 families); production W = W_single, feature variant s; E196 reading: BAGGED W NOT ACCEPTED UNDER C: production C on single-W features; u from 5 subsample members; C supported at bag level (G4); run time 6.7 h

=== LAYER A (grouped 60/40, 5 repeats; cluster-weighted share of matched decoys outscored) ===
  W          mean +0.941  SD 0.022  range +0.901 .. +0.966
  C          mean +0.962  SD 0.014  range +0.946 .. +0.982
  BASE       mean +0.611  SD 0.022  range +0.582 .. +0.637
  C_minus_W  mean +0.021  SD 0.014  range +0.006 .. +0.045
    repeat 0: train 815 test 518 (share 0.37) W 0.946 C 0.952 BASE 0.606
    repeat 1: train 761 test 553 (share 0.39) W 0.901 C 0.946 BASE 0.637
    repeat 2: train 1012 test 331 (share 0.23) W 0.966 C 0.982 BASE 0.582
    repeat 3: train 792 test 562 (share 0.40) W 0.947 C 0.974 BASE 0.635
    repeat 4: train 823 test 485 (share 0.34) W 0.945 C 0.955 BASE 0.594

=== LAYER B (leave-one-family-out): 26 evaluable of 27 families ===
  W  median 0.973  mean 0.928  min 0.642  >= 0.65 96%  >= 0.70 96%
  C  median 0.978  mean 0.950  min 0.799  >= 0.65 100%  >= 0.70 100%
  C - W: median +0.004  mean +0.022 (95 % family-bootstrap +0.006 .. +0.042)  worst -0.034  C better in 17/26 families
  families with W < 0.90: 9 (Biohaven2023c, Knopp, LOCKED_Biohaven2023b, LOCKED_Legacy, chembl_g0, chembl_g6, chembl_g7, chembl_small, paper_OSTACOLO2020_JMC63_163); mean C - W there +0.049
  per family (evaluable first): family, n, W, C
    Angelini                       n=200 ev=True  W 0.995  C 0.999
    Biohaven2023c                  n=317 ev=True  W 0.806  C 0.799
    E185_ALL                       n= 66 ev=True  W 0.981  C 0.978
    Icagen                         n= 76 ev=True  W 0.929  C 0.986
    Knopp                          n= 91 ev=True  W 0.897  C 0.970
    LOCKED_Biohaven2023            n= 56 ev=True  W 0.997  C 0.998
    LOCKED_Biohaven2023b           n=154 ev=True  W 0.855  C 0.842
    LOCKED_Hansoh2024              n= 17 ev=True  W 0.989  C 0.999
    LOCKED_Legacy                  n=  9 ev=True  W 0.871  C 0.969
    LOCKED_Valeant2008             n= 30 ev=True  W 0.997  C 1.000
    Lundbeck                       n= 21 ev=True  W 0.996  C 0.962
    SMALL_POOLED                   n= 14 ev=True  W 0.993  C 0.998
    Simcere2014                    n= 28 ev=True  W 1.000  C 0.999
    chembl_g0                      n= 43 ev=True  W 0.787  C 0.830
    chembl_g1                      n= 32 ev=True  W 1.000  C 1.000
    chembl_g2                      n= 29 ev=True  W 0.901  C 0.987
    chembl_g3                      n= 28 ev=True  W 0.978  C 0.956
    chembl_g4                      n= 19 ev=True  W 0.997  C 1.000
    chembl_g5                      n= 16 ev=True  W 0.994  C 0.961
    chembl_g6                      n= 17 ev=True  W 0.871  C 0.885
    chembl_g7                      n= 16 ev=True  W 0.897  C 0.895
    chembl_g8                      n=  9 ev=True  W 0.991  C 1.000
    chembl_small                   n= 29 ev=True  W 0.845  C 0.878
    paper_BOCK2019_CMC14_952       n= 24 ev=True  W 0.969  C 0.994
    paper_HN37_JMC64_5816          n=  9 ev=True  W 0.949  C 0.978
    paper_OSTACOLO2020_JMC63_163   n= 18 ev=True  W 0.642  C 0.842
    Ono                            n= 46 ev=False W 0.646  C 0.699
  CAVEAT: Recomputed on the CURRENT pool (E212): the numbers are not comparable one-to-one with E179 (single-W recipe, older pool) or E196 (pool of that date).
  CAVEAT: Layer A: C's meta-model is trained on inner grouped-fold out-of-fold signals of the training side only; the test side never enters W or C training. Splits follow the E179 rule (whole Butina 0.60 groups until the training share reaches 60 %); the actual test share is printed per repeat.
  CAVEAT: Layer B: nested leave-one-group-out meta-model as E196; the E208 trained inactives (E212 NEG_X) are part of every W fit, including folds for the Biohaven families (same recipe as E212; a possible small same-series negative leak for those families).
  CAVEAT: No gate is applied; no verdict is assigned; C remains NOT CONFIRMED.

=== SCREENING DRUG PANEL (55 compounds, 8 flagged TRAINED) ===
  ALL: openers 15 (A 11), non-openers 40
    pctW   AUC 0.988 (A only 1.000); openers >= 0.95 0.73, >= 0.90 0.87, median 1.000; non-openers >= 0.90 0.00
    pctC   AUC 0.973 (A only 0.989); openers >= 0.95 0.80, >= 0.90 0.80, median 1.000; non-openers >= 0.90 0.05
    pctGF  AUC 0.857 (A only 0.898); openers >= 0.95 0.47, >= 0.90 0.53, median 0.913; non-openers >= 0.90 0.17
  NOT_TRAINED: openers 7 (A 3), non-openers 40
    pctW   AUC 0.975 (A only 1.000); openers >= 0.95 0.43, >= 0.90 0.71, median 0.926; non-openers >= 0.90 0.00
    pctC   AUC 0.943 (A only 0.958); openers >= 0.95 0.57, >= 0.90 0.57, median 0.973; non-openers >= 0.90 0.05
    pctGF  AUC 0.846 (A only 0.983); openers >= 0.95 0.43, >= 0.90 0.43, median 0.888; non-openers >= 0.90 0.17

--- REFERENCE: stored earlier results (older pool / single-W recipe), not recomputed here ---
=== LAYER A (grouped split of the pooled positives; E179 recipe W vs BASE) ===
  60/40: repeats 5  W 0.871 (SD 0.030)  BASE 0.656  W-BASE +0.215
  70/30: repeats 5  W 0.886 (SD 0.034)  BASE 0.653  W-BASE +0.233
  80/20: repeats 5  W 0.887 (SD 0.044)  BASE 0.683  W-BASE +0.204
  (recomputed from the rows file as the mean over clusters; the logged E179 numbers are the reference if the last digit differs)
  (this stored Layer A covers the single-W recipe only; Layer A for the bagged W and C is the recomputed section above)

=== LAYER B (leave-one-family-out) ===
NOTE: the E196 LOFO table was computed on the pool as it was at E196; E212 later added families (Biohaven2023c, Lundbeck, Ono, E208 inactives) to the production fit and did not redo this table. The production files are therefore described by the E196 LOFO numbers plus the E212 held-out check in e212_production_info.json.
E196 table (single W = Ws, bagged W = Wb, C on single W = Cs, C on bagged W = Cb, C with bagged u = Cbu): 23 evaluable of 23 families
  Ws   median 0.953  mean 0.907  min 0.639  >= 0.65 96%  >= 0.70 96%
  Wb   median 0.960  mean 0.908  min 0.642  >= 0.65 96%  >= 0.70 96%
  Cs   median 0.976  mean 0.947  min 0.819  >= 0.65 100%  >= 0.70 100%
  Cb   median 0.984  mean 0.948  min 0.819  >= 0.65 100%  >= 0.70 100%
  Cbu  median 0.980  mean 0.948  min 0.826  >= 0.65 100%  >= 0.70 100%
  Wb - Ws    median +0.002  mean +0.001  worst -0.061  better in 13/23 families
  Cb - Wb    median +0.011  mean +0.040  worst -0.049  better in 15/23 families
  Cb - Cs    median +0.001  mean +0.001  worst -0.033  better in 13/23 families
  Cbu - Cb   median +0.000  mean -0.000  worst -0.021  better in 5/23 families
  per family (evaluable): family, n, Ws, Wb, Cs, Cb, Cbu
    Angelini                       n=200 Ws 0.994 Wb 0.991 Cs 0.998 Cb 0.998 Cbu 0.998
    Icagen                         n= 76 Ws 0.911 Wb 0.944 Cs 0.976 Cb 0.984 Cbu 0.980
    Knopp                          n= 91 Ws 0.758 Wb 0.709 Cs 0.938 Cb 0.925 Cbu 0.930
    LOCKED_Biohaven2023            n= 56 Ws 0.996 Wb 0.998 Cs 0.999 Cb 0.999 Cbu 0.999
    LOCKED_Biohaven2023b           n=154 Ws 0.793 Wb 0.804 Cs 0.819 Cb 0.819 Cbu 0.826
    LOCKED_Hansoh2024              n= 17 Ws 0.993 Wb 0.997 Cs 0.999 Cb 0.999 Cbu 0.999
    LOCKED_Legacy                  n=  9 Ws 0.801 Wb 0.872 Cs 0.944 Cb 0.970 Cbu 0.970
    LOCKED_Valeant2008             n= 30 Ws 1.000 Wb 1.000 Cs 1.000 Cb 1.000 Cbu 1.000
    SMALL_POOLED                   n= 14 Ws 0.993 Wb 1.000 Cs 0.994 Cb 0.995 Cbu 0.995
    Simcere2014                    n= 28 Ws 1.000 Wb 1.000 Cs 0.994 Cb 0.999 Cbu 0.999
    chembl_g0                      n= 43 Ws 0.760 Wb 0.724 Cs 0.868 Cb 0.841 Cbu 0.839
    chembl_g1                      n= 32 Ws 0.999 Wb 1.000 Cs 1.000 Cb 1.000 Cbu 1.000
    chembl_g2                      n= 29 Ws 0.909 Wb 0.866 Cs 0.949 Cb 0.934 Cbu 0.912
    chembl_g3                      n= 28 Ws 0.959 Wb 0.976 Cs 0.956 Cb 0.964 Cbu 0.966
    chembl_g4                      n= 19 Ws 0.991 Wb 0.999 Cs 0.992 Cb 0.994 Cbu 0.994
    chembl_g5                      n= 16 Ws 0.975 Wb 0.993 Cs 0.929 Cb 0.944 Cbu 0.940
    chembl_g6                      n= 17 Ws 0.789 Wb 0.728 Cs 0.866 Cb 0.833 Cbu 0.833
    chembl_g7                      n= 16 Ws 0.855 Wb 0.924 Cs 0.857 Cb 0.901 Cbu 0.907
    chembl_g8                      n=  9 Ws 0.989 Wb 0.989 Cs 1.000 Cb 1.000 Cbu 1.000
    chembl_small                   n= 29 Ws 0.887 Wb 0.834 Cs 0.901 Cb 0.888 Cbu 0.879
    paper_BOCK2019_CMC14_952       n= 24 Ws 0.923 Wb 0.960 Cs 0.992 Cb 0.992 Cbu 0.992
    paper_HN37_JMC64_5816          n=  9 Ws 0.953 Wb 0.938 Cs 0.982 Cb 0.984 Cbu 0.984
    paper_OSTACOLO2020_JMC63_163   n= 18 Ws 0.639 Wb 0.642 Cs 0.836 Cb 0.836 Cbu 0.853

E179 LOFO summary (recipe W vs BASE): 17 evaluable of 17 families
  W    median 0.891  mean 0.846  min 0.351  >= 0.65 82%  >= 0.70 82%
  BASE median 0.689  mean 0.651  min 0.235  >= 0.65 65%  >= 0.70 47%
```
