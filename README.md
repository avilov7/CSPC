# CSPC - Computer Science for Physics and Chemistry

My coursework for the UFAZ course. Each practical has its own folder with the code, figures and results.

- [PW1 Lab A](#pw1-lab-a) and [PW1 Lab B](#pw1-lab-b): simulation, tests, plotting
- [PW2 Lab A](#pw2-lab-a) and [PW2 Lab B](#pw2-lab-b): numerical methods and optimization
- [PW3](#pw3-data-distributions-testing-and-causation): distributions, tests, causation
- [PW4](#pw4-machine-learning): machine learning
- [PW5](#pw5-seismic-signal-analysis): seismic signal analysis

**Setup**

```bash
conda env create -f "PW1/Lab A/environment.yml"
conda activate cspc
conda install -c conda-forge matplotlib scipy pandas scikit-learn snakemake
pip install ucimlrepo   # only to re-download the concrete data in PW4
```

---

## PW1 Lab A

- **Unit Tests:** All 3 tests passed (`pytest -v`).
- **Performance Comparison (N0 = 200,000):**
  - Pure-Python loop time: 2.0147 s
  - NumPy time: 0.0002 s
  - Speed-up factor: NumPy is about 12245x faster.

**Conclusion:** NumPy vectorization significantly speeds up the radioactive decay simulation compared to a standard Python loop, because one binomial draw replaces a loop over every atom.

---

## PW1 Lab B

- **Data Observation**: The observed data shows an exponential decay pattern over time.
- **Comparison**: The observed data points closely match the analytical decay law curve (N_0 * exp(-lambda * t)).
- **Snakemake Pipeline**: The Snakemake pipeline automates running `plot.py` to recreate `figure.png` whenever the source data or script changes.

![observed vs analytical decay](PW1/Lab%20B/figure.png)

---

## PW2 Lab A

Motion analysis via numerical methods (free fall).

### Experimental Results
- **Mean Acceleration:** -8.58 m/s²
- **Acceleration Standard Deviation (Noise):** 28.72 m/s²
- **Max Difference (Original vs Recovered Position):** 0.7846 m

The mean acceleration is -8.58 m/s² and not -9.81 m/s². The reason is the edge points: `np.gradient` uses one-sided differences at the two ends, and these points are the noisiest. Without 5 points at each end the mean is -10.03 m/s², and the slope of a straight-line fit to v(t) is -9.68 m/s². Both are close to -9.81, so the object is in free fall as expected.

### Physical Interpretation & Findings
1. **Numerical Differentiation Amplifies Noise:**
   Taking numerical derivatives relies on subtracting nearby position values and dividing by a small time step ($\Delta t$). This process severely amplifies measurement errors at each step, resulting in a highly noisy acceleration signal ($a.std \approx 28.72\text{ m/s}^2$).

2. **Numerical Integration Suppresses Noise:**
   Integrating acceleration back to velocity and position acts as a smoothing operator (summation). Despite the extreme noise in acceleration, double integration recovers the original position trajectory within a maximum deviation of less than $0.78\text{ m}$.

### Visualization
Generated motion curves saved in `motion.png`.

![free fall](PW2/Lab%20A/motion.png)
---

## PW2 Lab B

Optimization in chemistry.

### Part 2: Three Routes to a Minimum
* **Part 2A (Convex):** On $f(x) = (x - 3)^2 + 1$, Gradient descent, Newton's method, and SLSQP all converged smoothly to the global minimum at $x = 3.0$.
* **Part 2B (Harder Landscape):** On $g(x) = x^4 - 3x^2 + x + 5$:
  * **Starting at $x_0 = 0$:**
    * Gradient descent ($x \approx -1.301$) and SLSQP ($x \approx -1.301$) found the global minimum.
    * Newton's method converged to $x \approx 0.170$. Evaluating $g''(0.170) \approx -5.65 < 0$ proves Newton landed on a **local maximum**, illustrating that $g'(x) = 0$ alone does not guarantee a minimum.
  * **Starting at $x_0 = 2$:**
    * Gradient descent and Newton's method settled into the local minimum at $x \approx 1.131$ ($g'' \approx 9.35 > 0$).
    * SLSQP traversed the barrier to find the overall global minimum at $x \approx -1.301$.
* **Key Takeaway:** Optimization trajectories and outcomes depend heavily on algorithm selection, step size, and initial conditions ($x_0$).
### Part 3: Chemistry 1 — Reaction Rate Fitting
* **Model:** First-order reaction decay $C(t) = C_0 e^{-kt}$.
* **Method:** Minimised total squared error using SLSQP with $x_0 = 0.5$ and bounds $[0, 5]$.
* **Fitted Rate Constant ($k$):** $k = 0.2618$ (close to the expected 0.25)
* **Result:** The fitted exponential decay curve matches the experimental data points cleanly (saved as `kinetics.png`). The last points fall slightly below zero, which a concentration cannot do, so these are measurement noise.

![kinetics](PW2/Lab%20B/kinetics.png)

### Part 4: Chemistry 2 — Chemical Equilibrium (H2 + I2 <-> 2 HI)
* **Setup:** K = 16 (as set in my script), starting with 1 mol H2 and 1 mol I2.
* **Result:** Newton's method and SLSQP give the same extent **x = 0.6667**. This agrees with the exact answer: 2x / (1 - x) = sqrt(16) = 4 gives x = 2/3.
* **Composition at equilibrium:** H2 = I2 = 0.333 mol, HI = 1.333 mol.

![equilibrium](PW2/Lab%20B/equilibrium.png)

### Part 5 (bonus): Titration
* The slope of the pH curve (`np.gradient`) is largest at **50.00 mL** of added base, where pH = 7.00. The pH jumps from about 3 at 49 mL to about 11 at 51 mL, so the equivalence point is at 50 mL.

![titration](PW2/Lab%20B/titration.png)

---

## PW3 Data, Distributions, Testing, and Causation

Data: `heart.csv` (Cleveland heart disease, UCI Machine Learning Repository / Kaggle, 303 patients) and `chemicals_cancer.csv` (synthetic, 1000 patients, Moodle).
Scripts: `pw3_session1.py` (tasks 1–3), `pw3_session2.py` (tasks 4–7 + bonus). Run from inside `PW3/` with `python pw3_session1.py` / `python pw3_session2.py`.

### Session 1 — Characterising the data

**Shape of each variable** (`distributions.png`)
- `age`: roughly bell-shaped but slightly left-skewed (skew −0.21), with a flat/bimodal-looking top; mean 54.4, median 56.
- `chol`: right-skewed (skew 1.13, excess kurtosis 4.4) with a heavy right tail; one extreme patient at 564 mg/dl.
- `trestbps`: right-skewed (skew 0.70), a few high readings up to 200; mean ≈ median ≈ 130.
- `thalach`: left-skewed (skew −0.53) with a tail of low heart rates; mean 149.6, median 153.

![distributions](PW3/distributions.png)

**Normality verdicts** (Q-Q plots `qqplots.png` + Shapiro–Wilk and D'Agostino–Pearson tests; H0 = "data is normal")

| variable | Shapiro p | D'Agostino p | verdict | reasoning |
|---|---|---|---|---|
| age | 0.0061 | 0.0162 | not normal (mild) | Q-Q mostly on the line but tails bend away; both tests reject at 0.05. Closest to normal of the four. |
| chol | <0.0001 | <0.0001 | NOT normal | Upper tail curves sharply above the line, outlier at 564; strong skew and heavy tails. |
| trestbps | <0.0001 | <0.0001 | NOT normal | Upper tail bends above the line; right skew; visible stair-steps because values are rounded. |
| thalach | 0.0001 | 0.0012 | NOT normal | Q-Q is S-shaped, low end falls below the line (left skew). |

![qqplots](PW3/qqplots.png)

With n = 303 the tests are sensitive, so even small departures reject; the Q-Q plots show `age` is only mildly non-normal, while `chol` is clearly not normal. Conservative decision: treat all four as non-normal and use non-parametric methods.

### Session 2 — Conclusions

#### 4. Do heart-disease patients reach a different maximum heart rate?
- Groups: disease (target = 1, n = 139), healthy (target = 0, n = 164).
- Normality inside each group: Shapiro p = 0.35 (disease), p = 0.0005 (healthy). `thalach` overall failed in Session 1, and the healthy group rejects normality, so I used the non-parametric **Mann–Whitney U** test (two-sided; H0: the two groups have the same distribution).
- Result: U = 5806.5, **p = 1.9e-13** → reject H0. Medians: 142 (disease) vs 161 (healthy). (Cross-check, Welch t-test: t = −7.86, p = 9e-14 — same conclusion.)
- Means with uncertainty (SE = std/√n, 95% CI ≈ mean ± 2·SE), `thalach_means_errorbars.png`:
  - healthy: 158.4 ± 1.5 (95% CI 155.4–161.4)
  - disease: 139.3 ± 1.9 (95% CI 135.4–143.1)
- The error bars are far apart and do not overlap, which agrees with the test: patients with heart disease reach a lower max heart rate, about 19 bpm lower. The p-value says the gap is not chance; the 19 bpm is the effect size.

![errorbars](PW3/thalach_means_errorbars.png)

#### 5. age vs thalach (`age_vs_thalach.png`)
- Pearson r = −0.394 (p = 1e-12); Spearman ρ = −0.392 (p = 2e-12). Both agree, which matters because the variables are not normal.
![age vs thalach](PW3/age_vs_thalach.png)

- Interpretation: moderate negative relationship — older patients tend to have lower maximum heart rates (about −1 bpm per year of age). It is a tendency, not a rule: age explains only ~15% of the variance (r² ≈ 0.16).

#### 6. Naive analysis (chemicals)
- benzene vs malignancy: r = 0.385; cadmium vs malignancy: r = 0.880 (both p ≈ 0).
- Taken at face value, **cadmium** looks like the cause.

#### 7. Look again — controlling for `pollution_index`
- `pollution_index` is almost the same variable as cadmium (r = 0.982) and is also strongly related to malignancy (r = 0.895), while it is unrelated to benzene (r = 0.054). So it is a candidate confounder for cadmium. `age` is not (|r| < 0.1 with everything).
- Method: hold pollution fixed — split patients into narrow `pollution_index` bands and recompute each chemical's correlation with malignancy inside every band (`chemicals_within_bands.png`).

| band width | mean r benzene | mean r cadmium |
|---|---|---|
| 20 | 0.71 | 0.26 |
| 10 | 0.75 | 0.11 |
| 5 | 0.76 | 0.03 |

  Narrower bands = fairer "like with like", and cadmium's correlation melts away toward zero, while benzene's stays at ≈ 0.75 in every band. (Wide bands leave some pollution variation inside, which is why cadmium does not drop to 0 at width 20.)
- Cross-check, partial correlation (removing the linear effect of pollution): benzene r = 0.755 (p ≈ 1e-185); cadmium r = 0.013 (p = 0.69).
![within bands](PW3/chemicals_within_bands.png)

- **Conclusion: benzene is the real cause; cadmium only looked guilty** because it tracks the polluted area. The cadmium–malignancy link vanishes once pollution is held fixed (so it was never causal), whereas the benzene link survives.
- Caveat: this is still observational data. Controlling for one measured confounder supports but does not prove causation; only a randomised experiment would. Also, malignancy is capped at 100 (5.5% of rows), which slightly compresses correlations.

#### Bonus — entropy of a categorical column
H = −Σ p log₂ p. `target`: p = (0.541, 0.459), H = 0.995 bits (max 1 bit) → almost perfectly balanced, as hard to guess as a coin flip. `sex`: p = (0.68, 0.32), H = 0.905 bits → somewhat lopsided, guessing "male" is right 68% of the time.
---

## PW4 Machine Learning

Reproduce everything with one command, run inside `PW4/`: `snakemake --cores 1`

Files: `fetch_concrete.py`, `sessionA.py`, `sessionB.py`, `Snakefile`, `data/`, `results/`.

---

### Session A — Concrete strength (supervised learning)

**Data.** Yeh, I-C. (1998), *Modeling of strength of high-performance concrete using artificial neural networks*,
Cement and Concrete Research 28(12). UCI Machine Learning Repository, "Concrete Compressive Strength" (id 165).
1030 laboratory tests, 8 inputs, 1 target, no missing values.

#### A1. Variables and units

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

#### A2. Cleaning decisions

- 25 duplicate rows and 0 missing values. After `drop_duplicates()` there are **1005** rows (from 1030).
- **Why a repeated row is a problem:** if the same row lands in both the training and the test part, the model is scored on an example it has already seen. The test score is then too optimistic, because the test set is no longer new, unseen data. Removing duplicates before the split prevents this.
- **Scales:** `coarse_agg` (mean ≈ 974), `fine_agg` (≈ 773), `cement` (≈ 279) and `water` (≈ 182) have large numerical values, while `superplastic` (0–32, SD ≈ 6) is small. `age` is strongly skewed (median 28 days, maximum 365). Scaling is therefore needed for KNN (distances), for polynomial features (e.g. `coarse_agg³` ≈ 10⁹), and for comparing coefficients.
- **Plots** (`PW4/results/A2_strength_vs_cement_age.png`): strength increases with cement on average, but the scatter is very large (at about 300 kg/m³ it ranges from ≈ 8 to ≈ 80 MPa), so cement alone does not determine strength. With age, strength rises quickly during the first ≈ 28 days and then flattens; the relationship is curved, not linear.

#### A3. Split

80/20, `random_state=42`: **804** training rows, **201** test rows. Every model and scaler is fitted on the training part only.

#### A4. Linear regression

Fitted equation (coefficients in MPa per kg/m³, `age` in MPa per day):

```
strength [MPa] = -23.39 + 0.1167·cement + 0.0981·slag + 0.0846·ash - 0.1314·water
                 + 0.3315·superplastic + 0.0155·coarse_agg + 0.0206·fine_agg + 0.1106·age
```

| train RMSE | test RMSE | test MAE | train R² | train adj. R² | test R² |
|---|---|---|---|---|---|
| 10.00 | 11.19 | 8.90 | 0.610 | 0.606 | 0.580 |

Train and test errors are close, so there is no overfitting, but R² ≈ 0.6 means the model explains only about 60 % of the variation: it **underfits** (the test RMSE of 11 MPa is large compared with the SD of strength, 16.3 MPa). The signs are physically sensible (more water lowers strength, more cement raises it).

**Residuals vs age** (`PW4/results/A4_residuals_vs_age.png`, logarithmic axis): the residuals (true − predicted) are not a random cloud around zero. They are negative for young concrete (1–7 days, down to about −27 MPa), mostly positive for 56–100 days (up to about +24 MPa) and negative again at 180–365 days. The linear model therefore over-predicts the strength of young and very old concrete and under-predicts that of middle-aged concrete. A systematic pattern in the residuals means the model is missing structure: the true dependence on age is curved (fast rise, then flattening), which a straight line cannot represent, so the error is not pure noise. This is also why a polynomial model does much better (A5).

#### A5. Polynomial regression

| degree | p | train RMSE | test RMSE | train R² | train adj. R² | test R² |
|---|---|---|---|---|---|---|
| 1 | 8 | 10.00 | 11.19 | 0.610 | 0.606 | 0.580 |
| 2 | 44 | 6.99 | 8.31 | 0.809 | 0.798 | 0.769 |
| 3 | 164 | 4.40 | 5.95 | 0.925 | 0.905 | 0.881 |
| 4 | 494 | 2.33 | 39.41 | 0.979 | 0.945 | −4.206 |

- **Chosen degree: 3**, which has the lowest test RMSE (5.95 MPa) and the highest test R² (0.881). The choice is made on test error, because training error always rewards the most complex model.
- **Degree 4:** it has p = 494 features for only 804 training rows, so the model has almost as many parameters as examples and memorises the training noise. Train RMSE drops to 2.33 but test RMSE explodes to 39.4 and test R² is −4.2, worse than always predicting the mean (overfitting, high variance).
- **Adjusted R² does not protect against this:** at degree 4 it is still 0.945, higher than at degree 3. It only penalises the number of features mildly and it is computed on the training data. Only held-out data reveals overfitting.

#### A6. Classification (strength ≥ 40 MPa)

Class 1 ("reaches 40 MPa") is 35.8 % of the rows; `stratify` keeps this proportion in both parts. `strength` is never used as an input.

##### KNN (scaler + `KNeighborsClassifier`)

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

##### Decision tree (`criterion="entropy"`)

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

#### A7. Metrics (test set, positive = reaches 40 MPa; 72 positives, 129 negatives)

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

#### A8. Which ingredients matter?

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

Figure: `PW4/results/A8_importance.png` (standardised coefficients, tree importance, KNN permutation importance).

- **Raw versus standardised coefficients.** The raw coefficients are in different units (MPa per kg/m³ versus MPa per day), so their sizes cannot be compared: `superplastic` has the largest raw coefficient (0.33) but a small effect over its real range (SD ≈ 6 kg/m³), while `cement` and `slag`, whose SD is about 100 kg/m³, have small raw coefficients but large effects. After standardisation the ranking is cement, slag, age, ash, water, superplastic, fine_agg, coarse_agg.
- **Agreement.** `cement` and `age` are in the top three for all methods (the tree and KNN permutation put `age` first, then `cement`). The methods disagree on the others: `superplastic` matters a lot for the tree but little for the linear model and KNN, and `slag` is large only in the linear model. (The coefficients come from the regression on strength, the others from the classification of ≥ 40 MPa.)
- **Engineers' rule** (strength is controlled mainly by the water/cement ratio and by age): partly consistent. Age and cement are at the top; water is only in the middle, because the effect depends on the ratio, which a single variable does not capture.
- **Does high importance mean that changing the ingredient changes the strength?** No. Importance describes how the model uses a variable on observational data, which is a correlation. As in PW3, ingredients are correlated (for example superplasticizer is used together with less water, and slag and cement replace each other), so a confounder can create importance without a causal effect. Only a controlled experiment, changing one ingredient while holding the others fixed, shows causation.

(The optional bonus with `log(age)` and water/binder was not done.)

**Figures (Session A)**

![strength vs cement and age](PW4/results/A2_strength_vs_cement_age.png)
![residuals vs age](PW4/results/A4_residuals_vs_age.png)
![KNN sweep](PW4/results/A6_knn_sweep.png)
![tree sweep](PW4/results/A6_tree_sweep.png)
![importance](PW4/results/A8_importance.png)


---

### Session B: Wine PCA and K-Means

#### B1. Data
I loaded the wine data with `sklearn.datasets.load_wine`. It has 178 samples, 13 chemical measurements and 3 grape cultivars (class sizes 59 / 71 / 48). I kept the cultivar labels aside and did not give them to PCA or K-Means. I used them only at the end (B6) to check the clusters.

#### B2. PCA on raw data
On the raw features, PC1 explains 99.81% of the variance and the loading of proline on PC1 is 0.9998. So PC1 is basically just the proline column. This happens because proline is measured in hundreds or thousands, while most other features are between 0 and 10. PCA looks for directions of largest variance, so the feature with the biggest numbers wins and the other 12 features are almost ignored. This PCA is not showing chemistry, it is showing units.

#### B3. PCA on scaled data
After `StandardScaler`, every feature has mean 0 and variance 1, so no feature dominates. The variance is now spread over several components: 8 components are needed to reach 90%, and PC1 + PC2 together keep 55.4%. In the PC1–PC2 scatter plot, coloured by cultivar, I can see three groups arranged in a U/V shape, mostly separated from each other. This shows that the cultivars differ in a combination of many features, not in one. Because only 55.4% is kept, a 2D plot is a useful picture but loses almost half of the information.

#### B4. K-Means and choice of k
For k = 3 with `n_init=1`, different random seeds gave inertias between 1277.9 and 1282.5. This means a single start can end in slightly different local minimum, so I use `n_init=10` and keep the best run. For the elbow plot, inertia for k = 1, 2, 3, 4 was 2314, 1659, 1278, 1181. The big drops are up to k = 3, after that the curve becomes flatter, so I chose k = 3. The elbow is not very sharp, so I also used the fact that the data has 3 cultivars as a sanity check, but the elbow alone is only a hint.

#### B5. Cluster centres
I converted the centres back to the original units with `scaler.inverse_transform`, because centres in standardised units are hard to read. The cluster sizes are 65 / 51 / 62, which is close to the true class sizes (59 / 71 / 48).

#### B6. Agreement with the real cultivars
I compared clusters and cultivars with a cross-tabulation and computed agreement (best matching of clusters to labels):

| Version | Agreement |
|---|---|
| K-Means on scaled data | 0.966 |
| K-Means on raw data | 0.702 |
| K-Means on first 2 PCs (scaled) | 0.966 |

Scaling matters a lot: K-Means uses Euclidean distance, so on raw data proline dominates the distance, exactly like in PCA, and agreement falls from 0.966 to 0.702. Using only the first 2 PCs gives the same 0.966, so these two components keep what is needed to separate the groups, even though they keep only 55.4% of the variance. Agreement is not accuracy of a trained model, because K-Means never saw the labels.

**Bonus.** A supervised KNN gave 0.933 test accuracy with all 13 features and also 0.933 with only 2 PCs. So the 2D representation loses nothing useful here. K-Means without labels (0.966 agreement) is on a different quantity, so I do not say it "beats" KNN, the numbers are not directly comparable.

#### B7. Snakemake
1. `snakemake -n` after deleting `data/` and `PW4/results/` showed 4 jobs (`fetch`, `session_a`, `session_b`, `all`), all with reason "Missing output files".
2. `snakemake --cores 1` ran all 4 jobs and finished 4 of 4 (100%).
3. Running it again printed "Nothing to be done (all requested files are present and up to date)", because every output is newer than its inputs.
4. After changing `K_CHOSEN` from 7 to 15 in `sessionA.py`, only 2 jobs ran: `session_a` (reason: *Updated input files: sessionA.py*) and `all` (its input `PW4/results/A_metrics.csv` changed). `session_b` did not rerun because `sessionB.py` and its output did not change. `fetch` did not rerun because it has no inputs and `data/concrete.csv` already exists, so there was no reason to download again. Then I set K back to 7 and reran, so the results match this README.

Snakemake decides what to rerun by comparing file timestamps of outputs and inputs, so it redoes only what is affected by a change. This is what makes the pipeline reproducible and saves time.

**Figures (Session B)**

![scree plot](PW4/results/B3_scree.png)
![PC1-PC2](PW4/results/B3_pc1_pc2.png)
![elbow](PW4/results/B4_elbow.png)
![clusters](PW4/results/B5_clusters.png)

---

## PW5 Seismic Signal Analysis

Two three-channel seismograms (A and B), 100 Hz, 300 s. The goal is to find when the P and S waves arrive, how far away the earthquake was, and how strong it was.

```bash
cd PW5
python explore.py        # figures of steps 1-8 for record A
snakemake --cores 1      # events table and report for both records
```

Files: `explore.py`, `analyse.py` (function `analyse(csv_file)`), `report.py`, `Snakefile`, `data/`, `figures/`, `results/`.

**Method**
- Band-pass filter 0.5-10 Hz in the frequency domain (FFT, zero the other frequencies, inverse FFT).
- Envelope of each channel: moving average of |signal| over 0.5 s.
- P arrival: first time the vertical envelope is above 5 % of its maximum. S arrival: first time the horizontal envelope is above 10 % of its maximum, searched after tP + 2 s.
- Distance from the S-P gap: R = (tS - tP) / (1/vS - 1/vP), with vP = 6.2 km/s and vS = 3.6 km/s.
- Magnitude: M = (log10(PGV in cm/s) + log10(R in km) + 1.0) / 0.55, with PGV the peak horizontal velocity.

**Results**

| record | tP (s) | tS (s) | distance R (km) | origin time (s) | PGV (cm/s) | magnitude M |
|---|---|---|---|---|---|---|
| A | 108.42 | 144.08 | 306.1 | 59.04 | 1.510 | 6.66 |
| B | 84.25 | 102.43 | 156.1 | 59.08 | 0.571 | 5.36 |

- B is closer (shorter S-P gap), A is stronger even though it is farther away.
- The filter is a hard cut, so it causes ringing: the quiet part before the P wave has std 0.00225 mm/s before filtering and 0.0048 mm/s after. The P threshold (0.0928 mm/s) is still well above this ringing. A smoother filter (`butter` + `filtfilt`) would avoid it.
- A 1 s error in tS changes the distance by about 8.6 km (2.8 %), so the arrival picking is the most sensitive step.
- The distance term in the magnitude formula matters: a far quake looks weaker on the seismogram than a near one of the same size. If I leave out R, record A would get M of about 2.1 instead of 6.66.

![channels of record A](PW5/figures/fig1_channels.png)
![P and S arrivals](PW5/figures/fig5_arrivals.png)
![spectrogram](PW5/figures/fig7_spectrogram.png)

**Snakemake checks**
- (a) First run: 3 of 3 jobs ran (`analyse`, `report`, `all`).
- (b) Second run: "Nothing to be done".
- (c) After changing the wording in `report.py`: only `report` and `all` reran.
- (d) After changing the upper cut-off from 10 Hz to 8 Hz in `analyse.py`: `analyse`, `report` and `all` reran (A: R = 306.6 km, M = 6.665). After restoring 10 Hz I got the original numbers again.
