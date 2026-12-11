# PW4 — Machine Learning: supervised and unsupervised

Reproduce everything with one command: `snakemake --cores 1`

Files: `fetch_concrete.py`, `sessionA.py`, `sessionB.py`, `Snakefile`, `data/`, `results/`.

---

# Session A — Concrete strength (supervised learning)

**Data.** Yeh, I-C. (1998), *Modeling of strength of high-performance concrete using artificial neural networks*,
Cement and Concrete Research 28(12). UCI Machine Learning Repository, "Concrete Compressive Strength" (id 165).
1030 laboratory tests, 8 inputs, 1 target, no missing values.

## A1. Variables and units

| name in code | meaning | unit |
|---|---|---|
| cement | cement | kg/m³ |
| slag | blast furnace slag | kg/m³ |
| ash | fly ash | kg/m³ |
| water | water | kg/m³ |
| superplastic | superplasticizer | kg/m³ |
| coarse_agg | coarse aggregate | kg/m³ |
| fine_agg | fine aggregate | kg/m³ |
| age | age of the sample | day (1–365) |
| strength (target) | compressive strength | MPa |

The column order of my new names matches the order of `concrete.variables`.

## A2. Cleaning decisions

- 25 duplicate rows and 0 missing values. After `drop_duplicates()` there are **1005** rows (from 1030).
- **Why a repeated row is a problem:** if the same row lands in both the training and the test part, the model is scored on an example it has already seen. The test score is then too optimistic, because the test set is no longer new, unseen data. Removing duplicates before the split prevents this.
- **Scales:** `coarse_agg` (mean ≈ 974), `fine_agg` (≈ 773), `cement` (≈ 279) and `water` (≈ 182) have large numerical values, while `superplastic` (0–32, SD ≈ 6) is small. `age` is strongly skewed (median 28 days, maximum 365). Scaling is therefore needed for KNN (distances), for polynomial features (e.g. `coarse_agg³` ≈ 10⁹), and for comparing coefficients.
- **Plots** (`results/A2_strength_vs_cement_age.png`): strength increases with cement on average, but the scatter is very large (at about 300 kg/m³ it ranges from ≈ 8 to ≈ 80 MPa), so cement alone does not determine strength. With age, strength rises quickly during the first ≈ 28 days and then flattens; the relationship is curved, not linear.

## A3. Split

80/20, `random_state=42`: **804** training rows, **201** test rows. Every model and scaler is fitted on the training part only.

## A4. Linear regression

Fitted equation (coefficients in MPa per kg/m³, `age` in MPa per day):

```
strength [MPa] = -23.39 + 0.1167·cement + 0.0981·slag + 0.0846·ash - 0.1314·water
                 + 0.3315·superplastic + 0.0155·coarse_agg + 0.0206·fine_agg + 0.1106·age
```

| train RMSE | test RMSE | test MAE | train R² | train adj. R² | test R² |
|---|---|---|---|---|---|
| 10.00 | 11.19 | 8.90 | 0.610 | 0.606 | 0.580 |

Train and test errors are close, so there is no overfitting, but R² ≈ 0.6 means the model explains only about 60 % of the variation: it **underfits** (the test RMSE of 11 MPa is large compared with the SD of strength, 16.3 MPa). The signs are physically sensible (more water lowers strength, more cement raises it).

**Residuals vs age** (`results/A4_residuals_vs_age.png`, logarithmic axis): the residuals are not a random cloud around zero; they follow a pattern with age (confirm on your plot). A systematic pattern in the residuals means the model is missing structure: the true dependence on age is curved, but a straight line cannot represent it, so the error is not pure noise.

## A5. Polynomial regression

| degree | p | train RMSE | test RMSE | train R² | train adj. R² | test R² |
|---|---|---|---|---|---|---|
| 1 | 8 | 10.00 | 11.19 | 0.610 | 0.606 | 0.580 |
| 2 | 44 | 6.99 | 8.31 | 0.809 | 0.798 | 0.769 |
| 3 | 164 | 4.40 | 5.95 | 0.925 | 0.905 | 0.881 |
| 4 | 494 | 2.33 | 39.41 | 0.979 | 0.945 | −4.206 |

- **Chosen degree: 3**, which has the lowest test RMSE (5.95 MPa) and the highest test R² (0.881). The choice is made on test error, because training error always rewards the most complex model.
- **Degree 4:** it has p = 494 features for only 804 training rows, so the model has almost as many parameters as examples and memorises the training noise. Train RMSE drops to 2.33 but test RMSE explodes to 39.4 and test R² is −4.2, worse than always predicting the mean (overfitting, high variance).
- **Adjusted R² does not protect against this:** at degree 4 it is still 0.945, higher than at degree 3. It only penalises the number of features mildly and it is computed on the training data. Only held-out data reveals overfitting.

## A6. Classification (strength ≥ 40 MPa)

Class 1 ("reaches 40 MPa") is 35.8 % of the rows; `stratify` keeps this proportion in both parts. `strength` is never used as an input.

### KNN (scaler + `KNeighborsClassifier`)

| K | 1 | 3 | 5 | 7 | 15 | 25 | 51 | 101 |
|---|---|---|---|---|---|---|---|---|
| train acc | 0.998 | 0.934 | 0.907 | 0.893 | 0.848 | 0.841 | 0.805 | 0.757 |
| test acc | 0.831 | 0.801 | 0.816 | **0.836** | 0.826 | 0.806 | 0.781 | 0.736 |

At K = 1 each point is its own neighbour, so training accuracy is almost perfect (memorising) while test accuracy is lower. For large K the vote becomes too smooth (underfitting). **Chosen K = 7**: highest test accuracy and a much smaller train–test gap than K = 1.

**With and without scaler (K = 7):** 0.836 with the scaler, 0.821 without. On five different splits:

| random_state | 0 | 1 | 2 | 3 | 4 | mean | std |
|---|---|---|---|---|---|---|---|
| scaled | 0.801 | 0.851 | 0.821 | 0.836 | 0.806 | 0.823 | 0.021 |
| unscaled | 0.801 | 0.831 | 0.831 | 0.836 | 0.791 | 0.818 | 0.020 |

The difference between scaled and unscaled (0.005 on average) is much smaller than the spread between splits (≈ 0.02), so it is **not meaningful**. The same holds for K = 7 versus K = 15 (about 1 point). Here the unscaled distance is dominated by `cement`, `age` and the aggregates, and cement and age are in fact the most informative inputs, which is why not scaling hurts little. I still keep the scaler, because KNN compares raw distances and in general a variable measured in large numbers would dominate.

### Decision tree (`criterion="entropy"`)

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 8 | None |
|---|---|---|---|---|---|---|---|---|
| leaves | 2 | 4 | 8 | 16 | 26 | 38 | 61 | 80 |
| train acc | 0.755 | 0.755 | 0.840 | 0.869 | 0.889 | 0.930 | 0.973 | 0.998 |
| test acc | 0.701 | 0.701 | 0.796 | 0.826 | 0.846 | 0.841 | 0.856 | 0.881 |
| gap | 0.053 | 0.053 | 0.044 | 0.044 | 0.044 | 0.090 | 0.117 | 0.117 |

The gap between train and test accuracy grows with depth (0.044 up to depth 5, then 0.09 and 0.117): the tree starts to memorise. On this split the test accuracy of the unlimited tree is still the highest (0.881), so the choice is a trade-off. **Chosen depth = 5**: the gap is still at its smallest, and 26 leaves can still be read, while an 80-leaf tree cannot. I gain readability and robustness and lose about 3.5 points of test accuracy compared with the unlimited tree.

Top two levels of the tree:

```
|--- age <= 42.00
|   |--- cement <= 257.70
|   |   |--- water <= 156.20
|   |   |--- water >  156.20
|   |--- cement >  257.70
|   |   |--- superplastic <= 0.95
|   |   |--- superplastic >  0.95
|--- age >  42.00
|   |--- superplastic <= 6.45
|   |   |--- fine_agg <= 749.55
|   |   |--- fine_agg >  749.55
|   |--- superplastic >  6.45
|   |   |--- cement <= 203.35
|   |   |--- cement >  203.35
```

**Root question: "is age ≤ 42 days?"** This makes physical sense: concrete gains strength by hydration over the first weeks (see A2). Young concrete with little cement or a lot of water is weak (water/cement ratio), and superplasticizer lets one reduce water, which raises strength.

## A7. Metrics (test set, positive = reaches 40 MPa; 72 positives, 129 negatives)

| model | TP | FP | FN | TN | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| KNN K=7 (t = 0.5) | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| Tree depth=5 | 58 | 17 | 14 | 112 | 0.846 | 0.773 | 0.806 | 0.789 |
| KNN K=7 (t = 0.9) | 18 | 1 | 54 | 128 | 0.726 | 0.947 | 0.250 | 0.396 |

The two models differ by only 2–4 test rows, which is within the spread found above, so neither is clearly better.

**Dangerous mistake:** the false positive (FP): weak concrete declared as reaching 40 MPa and used in a structure. It is controlled by **precision** = TP / (TP + FP). A false negative only rejects good concrete, which costs money.

Thresholds for KNN K = 7:

| threshold | TP | FP | FN | TN | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 61 | 23 | 11 | 106 | 0.831 | 0.726 | 0.847 | 0.782 |
| 0.5 | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| 0.7 | 39 | 11 | 33 | 118 | 0.781 | 0.780 | 0.542 | 0.639 |
| 0.9 | 18 | 1 | 54 | 128 | 0.726 | 0.947 | 0.250 | 0.396 |

With K = 7 the probabilities are multiples of 1/7, so 0.7 means "at least 5 of 7 neighbours" and 0.9 means "all 7". Raising the threshold raises precision and lowers recall. **Chosen threshold: 0.9** because a false positive is the dangerous error: only 1 weak mix is declared strong (precision 0.947). The price is a recall of 0.25: 54 of the 72 good mixes are rejected (F1 falls to 0.396). A threshold of 0.7 would cost recall without improving precision.

## A8. Which ingredients matter?

| feature | raw coef | standardised coef (MPa/SD) | tree importance | permutation KNN | permutation tree |
|---|---|---|---|---|---|
| cement | 0.1167 | 12.12 | 0.2525 | 0.1646 | 0.1698 |
| slag | 0.0981 | 8.44 | 0.0363 | 0.0552 | 0.0085 |
| ash | 0.0846 | 5.44 | 0.0374 | 0.0159 | 0.0000 |
| water | −0.1314 | −2.83 | 0.0952 | 0.0680 | 0.0119 |
| superplastic | 0.3315 | 1.97 | 0.1645 | 0.0663 | 0.1881 |
| coarse_agg | 0.0155 | 1.20 | 0.0109 | 0.0384 | 0.0017 |
| fine_agg | 0.0206 | 1.67 | 0.0905 | 0.0808 | 0.0720 |
| age | 0.1106 | 6.89 | 0.3126 | 0.1757 | 0.1648 |

Figure: `results/A8_importance.png` (standardised coefficients, tree importance, KNN permutation importance).

- **Raw versus standardised coefficients.** The raw coefficients are in different units (MPa per kg/m³ versus MPa per day), so their sizes cannot be compared: `superplastic` has the largest raw coefficient (0.33) but a small effect over its real range (SD ≈ 6 kg/m³), while `cement` and `slag`, whose SD is about 100 kg/m³, have small raw coefficients but large effects. After standardisation the ranking is cement, slag, age, ash, water, superplastic, fine_agg, coarse_agg.
- **Agreement.** `cement` and `age` are in the top three for all methods (the tree and KNN permutation put `age` first, then `cement`). The methods disagree on the others: `superplastic` matters a lot for the tree but little for the linear model and KNN, and `slag` is large only in the linear model. (The coefficients come from the regression on strength, the others from the classification of ≥ 40 MPa.)
- **Engineers' rule** (strength is controlled mainly by the water/cement ratio and by age): partly consistent. Age and cement are at the top; water is only in the middle, because the effect depends on the ratio, which a single variable does not capture.
- **Does high importance mean that changing the ingredient changes the strength?** No. Importance describes how the model uses a variable on observational data, which is a correlation. As in PW3, ingredients are correlated (for example superplasticizer is used together with less water, and slag and cement replace each other), so a confounder can create importance without a causal effect. Only a controlled experiment, changing one ingredient while holding the others fixed, shows causation.

(The optional bonus with `log(age)` and water/binder was not done.)

---

# SESSION B — Wine chemistry (unsupervised)

Data: Forina, M. et al., *PARVUS — An Extendible Package for Data Exploration, Classification and Correlation*
(UCI Wine data, shipped with scikit-learn). 178 wines from one region of Italy, three cultivars, 13 chemical
measurements each (alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols,
proanthocyanins, colour intensity, hue, OD280/OD315 of diluted wines, proline). Labels are hidden until B6.

## B1. Ranges
Largest ranges / SD: **proline** (range 1402, SD 315), **magnesium** (92, SD 14.3), alcalinity of ash (19.4, SD 3.3).
Smallest: **nonflavanoid phenols** (0.53, SD 0.12), hue (1.23, SD 0.23), ash (1.87, SD 0.27).
The units differ by orders of magnitude.

## B2. PCA on raw data
PC1 explains **99.81 %** of the variance; its loading on **proline is 0.9998** (magnesium 0.018, all others < 0.005).
PCA maximises variance, and variance depends on the measurement unit: proline is simply numerically large, so it
alone defines PC1. I would **not** accept it as "the main chemical difference between the wines": it is an artefact of units (B1), not chemistry.

## B3. Scaled PCA
| PC | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| explained | .362 | .192 | .111 | .071 | .066 | .049 | .042 | .027 | .022 | .019 | .017 | .013 | .008 |
| cumulative | .362 | .554 | .665 | .736 | .802 | .851 | .893 | .920 | .942 | .962 | .979 | .992 | 1.0 |

Scree plot: `results/B3_scree.png`. **8 components** keep ≥ 90 % (7 give 89.3 %); the PC1–PC2 plane keeps **55.4 %**.
The variance is spread over many components — now it is real structure.

Loadings (`results/B3_loadings.csv`):

| | positive side | negative side |
|---|---|---|
| **PC1** | flavanoids .42, total phenols .40, OD280/OD315 .38, proanthocyanins .31, hue .30, proline .29 | nonflavanoid phenols −.30, malic acid −.25, alcalinity of ash −.24 |
| **PC2** | colour intensity .53, alcohol .48, proline .37, ash .32, magnesium .30 | hue −.28, OD280/OD315 −.16 |

PC1 ≈ **phenolic richness**: wines rich in phenols/flavanoids (and high OD280, hue) vs wines with more nonflavanoid
phenols, malic acid and alkaline ash. PC2 ≈ **strength/intensity**: deep-coloured, alcoholic, high-proline wines
vs paler wines with higher hue. In the single-colour PC1–PC2 scatter (`results/B3_pc1_pc2.png`) I see **3 groups** by eye.

## B4. K-Means
(a) k = 3, `n_init=1`, `random_state` 0…7: inertia = 1277.9, 1278.8, 1277.9, 1277.9, 1280.0, 1278.8, 1282.5, 1278.8 (spread 4.5).
They differ because K-Means starts from random centres and converges to a local minimum that depends on the start.
`n_init=10` runs 10 complete runs from different starts and keeps the lowest inertia (1277.9, the best value seen).

(b) inertia for k = 1…10: 2314, 1659, **1278**, 1181, 1110, 1044, 996, 945, 913, 865 (`results/B4_elbow.png`).
The drops are −655, −381, then only −97, −70, …: the curve bends at **k = 3**, so I choose k = 3 (consistent with the 3 groups seen in B3).
Minimising inertia alone is useless: it always decreases with k and reaches 0 at k = n (each wine its own cluster).

## B5. Clusters (k = 3)
Sizes: **65 / 51 / 62**. Centres in real units (`results/B5_centres.csv`):

| | alcohol | malic | flavanoids | colour int. | hue | OD280 | proline |
|---|---|---|---|---|---|---|---|
| 0 | 12.25 | 1.90 | 2.05 | 2.97 | 1.06 | 2.80 | 510 |
| 1 | 13.13 | 3.31 | 0.82 | 7.23 | 0.69 | 1.70 | 619 |
| 2 | 13.68 | 2.00 | 3.00 | 5.45 | 1.07 | 3.16 | 1100 |

- **Cluster 0** (65): light wines — lowest alcohol and colour intensity, low proline, moderate phenols.
- **Cluster 1** (51): dark, phenol-poor wines — highest malic acid and colour intensity, lowest flavanoids, hue and OD280.
- **Cluster 2** (62): strong, phenol-rich wines — highest alcohol, proline (≈1100), flavanoids and total phenols.

Coloured scatter: `results/B5_clusters.png`.

## B6. The reveal
| K-Means (k = 3) on | agreement |
|---|---|
| (i) scaled data | **0.966** |
| (ii) raw, unscaled data | 0.702 |
| (iii) first 2 PCs of scaled data | **0.966** |

- (i) crosstab: cultivar 0 → cluster 2 (59/59), cultivar 1 → cluster 0 (65/71), cultivar 2 → cluster 1 (48/48): only 6 of 178 wines are "wrong".
- (ii) raw is much worse (0.70): as shown in B2, distances are dominated by proline (and magnesium), so K-Means clusters essentially along one variable and ignores the other 11 chemical measurements.
- (iii) equals (i): the PC1–PC2 plane keeps only 55 % of the variance, but the separation between cultivars lies in those two dominant directions; the remaining components mostly add noise.
- K-Means never saw the cultivars, yet recovers them with 96.6 % agreement: the three grape varieties have genuinely different chemical profiles (phenolic content, colour, proline, alcohol) — the structure was in the measurements all along. (Caveat: the cluster→cultivar matching is chosen after the fact to maximise agreement, which is mildly optimistic.)

## B7. Snakemake
`Snakefile` with rules `all`, `fetch`, `session_a`, `session_b`. One command: **`snakemake --cores 1`**.

1. `snakemake -n`: the plan lists 4 jobs (fetch → session_a, session_b → all); nothing is executed.
2. After deleting `data/` and `results/`: `snakemake --cores 1` runs all four rules; the folders are created automatically.
3. Run again: *"Nothing to be done (all requested files are present and up to date)."* Every output exists and is newer than its inputs, so no rule is stale.
4. After changing `K_CHOSEN` in `sessionA.py`: only **`session_a`** (and the final `all`) rerun, because `sessionA.py` is an input of `session_a` and is now newer than `results/A_metrics.csv`. `session_b` is untouched (its inputs did not change) and `fetch` is not rerun because it has no inputs at all: its output `data/concrete.csv` exists and nothing it depends on changed (editing a *different* rule's script cannot make it stale). That also avoids re-downloading from the internet.

## Bonus — what do labels buy you?
Split 75/25 (`random_state=42`, stratified), test accuracy: KNN on 13 scaled features **0.933**; KNN on 2 PCs **0.933**.
The unsupervised agreement was 0.966. The comparison is not completely fair: (1) the supervised score is on only 45 held-out
wines (one wine = 2.2 points), the agreement is on all 178 wines; (2) K-Means agreement uses the best cluster→cultivar
matching, chosen with the labels, and is not out-of-sample; (3) a single split is noisy. With a fair protocol,
supervised learning (which uses labels) should be at least as good.
