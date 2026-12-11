# CSPC - Computer Science for Physics and Chemistry

My coursework repository. Each practical is under `PW<n>/Lab <X>/`.

Contents: PW1 Lab A, PW1 Lab B, PW2 Lab A, PW2 Lab B, PW3, PW4 (Sessions A and B).

## Setup

Create the environment and install the extra packages used by the later practicals:

```bash
conda env create -f "PW1/Lab A/environment.yml"
conda activate cspc
conda install -c conda-forge matplotlib scipy pandas scikit-learn snakemake
pip install ucimlrepo   # only needed to re-download the concrete data in PW4
```

---

## PW1 --- Lab A: Reproducible Foundations

**What I built:**
- The CSPC repository on GitHub with the course structure (`PW1/Lab A/`), a conda environment `cspc` (`environment.yml`) and a root `.gitignore`.
- Tests for the provided radioactive-decay simulation (all 3 pass with `pytest -v`: initial population, `ValueError` for a negative rate, and the average over many seeds is close to N0 exp(-lambda t)), and `speed.py`, which times the pure-Python loop against the NumPy version.

**Speed comparison (loop vs NumPy, N0 = 200,000):**
- loop: 2.0147 s
- numpy: 0.0002 s (rounded)
- speed-up: about 12245 x faster (computed from the unrounded times)

**Tests:** all passing (yes).

**Conclusion:**
- Version control, a reproducible environment and automated tests work together: anyone can clone the repository, build `cspc` and run `pytest -v`.
- NumPy is about four orders of magnitude faster, because it replaces a Python loop over every atom by one vectorised binomial draw per time step.

---

## PW1 --- Lab B: Data, Plotting, and Automation

- **Data observation:** the observed counts show an exponential decay over time.
- **Comparison:** the observed points follow the analytical curve N(t) = N0 exp(-0.3 t) closely (N0 = first observed count). The points scatter a little more around the curve at late times, when only few atoms are left, which is what random counting noise looks like.
- **Snakemake pipeline:** one rule rebuilds `figure.png` from `decay_observed.csv` by running `plot.py`, and reruns only when the data or the script changes (a second run does nothing).

![observed vs analytical decay](PW1/Lab%20B/figure.png)

---

## PW2 --- Lab A: Motion Analysis via Numerical Methods

**Results**
- Mean acceleration: -8.58 m/s^2 (free fall should give about -9.81 m/s^2). The mean is very sensitive to the end points: `np.gradient` uses one-sided differences there and these points are the noisiest. Without 5 points at each end the mean is -10.03 m/s^2, and the slope of a straight-line fit to v(t) is -9.68 m/s^2, both close to -9.81 m/s^2, so the object is in free fall as expected (80 points, dt = 0.1 s).
- Acceleration standard deviation (noise): 28.72 m/s^2
- Largest difference between original and recovered position: 0.7846 m

**Why the acceleration is so noisy.** A numerical derivative subtracts nearby position values and divides by a small time step, so the measurement error of each point is amplified. Two derivatives in a row amplify it twice, which gives the very noisy acceleration (std about 28.72 m/s^2) even though the position looks smooth.

**What integrating back showed.** Integration is a sum, so random errors partly cancel: after integrating the noisy acceleration twice, the recovered position stays within 0.78 m of the measured one.

![free fall: position, velocity, acceleration](PW2/Lab%20A/motion.png)

---

## PW2 --- Lab B: Optimization in Chemistry

### Part 2: Three routes to a minimum
* **2A (convex, f(x) = (x - 3)^2 + 1):** gradient descent, Newton's method and SLSQP all converge to the global minimum x = 3.0.
* **2B (g(x) = x^4 - 3x^2 + x + 5):**
  * Start x0 = 0: gradient descent (x = -1.301) and SLSQP (x = -1.301) find the global minimum. Newton's method converges to x = 0.170, where g''(0.170) = -5.65 < 0, so it landed on a **local maximum**: g'(x) = 0 alone does not guarantee a minimum.
  * Start x0 = 2: gradient descent and Newton settle in the local minimum x = 1.131 (g'' = 9.35 > 0). SLSQP crosses the barrier and finds the global minimum x = -1.301.
* Gradient descent used a fixed step (0.1 for 2A, 0.01 for 2B, 100 and 1000 iterations), so its result depends on the step size and the starting point.
* **Lesson:** on a simple convex problem the methods agree; on a complicated landscape the algorithm and the starting point decide the result.

### Part 3: Reaction rate fitting
* Model: first-order decay C(t) = C0 exp(-k t), with C0 = first measured value.
* Method: minimise the sum of squared errors with SLSQP, x0 = 0.5, bounds [0, 5].
* Fitted rate constant: **k = 0.2618** (close to the expected 0.25). The fitted curve passes through the data (`PW2/Lab B/kinetics.png`); the points scatter around it because of measurement noise, and the last measurements even fall slightly below zero, which a concentration cannot do, so these are noise.

![kinetics fit](PW2/Lab%20B/kinetics.png)

### Part 4: Chemical equilibrium (H2 + I2 <-> 2 HI)
* K = 16 (as set in my script), start 1 mol H2 and 1 mol I2. The equilibrium extent from Newton's method and from SLSQP (minimising the squared imbalance) is the same: **x = 0.6667**. This also agrees with the exact answer: (2x)/(1 - x) = sqrt(16) = 4 gives x = 2/3.
* Equilibrium composition: H2 = I2 = **0.333 mol**, HI = **1.333 mol**.
* Newton's method (root-finding) needs the derivative but converges in a few steps; SLSQP reaches the same answer by minimising the square of the imbalance, and it also accepts bounds. Both work here because the problem is simple.

![equilibrium](PW2/Lab%20B/equilibrium.png)

### Part 5 (bonus): Titration
The slope of the pH curve (`np.gradient`) is largest at **50.00 mL** of added base, where pH = 7.00 and the slope is 4.00 pH per mL. The pH jumps from about 3 at 49 mL to about 11 at 51 mL, so the equivalence point is at 50 mL.

![titration](PW2/Lab%20B/titration.png)

---

## PW3 --- Data, Distributions, Testing, and Causation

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

## PW4 --- Machine Learning: supervised and unsupervised

Reproduce everything with one command, run inside `PW4/`: `snakemake --cores 1`

Files: `fetch_concrete.py`, `sessionA.py`, `sessionB.py`, `Snakefile`, `data/`, `PW4/results/`.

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

#### Figures (Session A)

![A2 strength vs cement and age](PW4/results/A2_strength_vs_cement_age.png)
![A4 residuals vs age](PW4/results/A4_residuals_vs_age.png)
![A6 KNN sweep](PW4/results/A6_knn_sweep.png)
![A6 tree sweep](PW4/results/A6_tree_sweep.png)
![A8 importance](PW4/results/A8_importance.png)

---

### Session B --- Wine PCA and K-Means

#### B1. Data
The data is the UCI Wine dataset, loaded with `sklearn.datasets.load_wine`: a chemical analysis of 178 wines grown in one region of Italy from three cultivars (class sizes 59 / 71 / 48), with 13 measurements per wine. I kept the cultivar labels aside and used them only in B6. The largest numerical ranges and standard deviations belong to proline (278-1680, SD about 315) and magnesium (SD about 14); the smallest to nonflavanoid phenols (SD about 0.12), hue (about 0.23) and ash (about 0.27).

#### B2. PCA on the raw data
PC1 explains 99.81% of the variance and the loading of proline on PC1 is 0.9998, so PC1 is basically the proline column. PCA looks for the direction of largest variance and does not rescale; proline is measured in hundreds and thousands while most other measurements are between 0 and 10, so it wins and the other 12 measurements are almost ignored. I would not accept this PC1 as "the main chemical difference between the wines": it shows the units, not the chemistry.

#### B3. PCA on the scaled data
After `StandardScaler` every measurement has mean 0 and SD 1. The variance is spread over many components: PC1 36.2%, PC2 19.2%, cumulative 55.4% for the first two, and 8 components are needed to keep 90%.

![scree plot](PW4/results/B3_scree.png)

Loadings (sorted by PC1; the sign of a component is arbitrary):

| measurement | PC1 | PC2 |
|---|---|---|
| nonflavanoid_phenols | -0.30 | 0.03 |
| malic_acid | -0.25 | 0.22 |
| alcalinity_of_ash | -0.24 | -0.01 |
| color_intensity | -0.09 | 0.53 |
| ash | 0.00 | 0.32 |
| magnesium | 0.14 | 0.30 |
| alcohol | 0.14 | 0.48 |
| proline | 0.29 | 0.36 |
| hue | 0.30 | -0.28 |
| proanthocyanins | 0.31 | 0.04 |
| od280/od315 | 0.38 | -0.16 |
| total_phenols | 0.39 | 0.07 |
| flavanoids | 0.42 | 0.00 |

- **PC1:** wines high in flavanoids, total phenols, OD280/OD315, proanthocyanins, hue and proline are pushed to the positive side; wines high in nonflavanoid phenols, malic acid and alcalinity of ash to the negative side. So PC1 contrasts phenol-rich wines with acidic wines rich in nonflavanoid phenols.
- **PC2:** colour intensity, alcohol, proline, ash and magnesium push to the positive side, hue (and a little OD280) to the negative side: strong, dark, alcoholic wines against lighter-hued ones.

In the PC1-PC2 scatter (one colour) I see 3 groups by eye, arranged in a U/V shape. The two components keep only 55.4%, so the picture is useful but loses almost half of the information.

![PC1-PC2 scatter](PW4/results/B3_pc1_pc2.png)

#### B4. K-Means and choice of k
- **(a)** For k = 3 and `n_init=1`, random_state 0-7 gave inertias between 1277.9 and 1282.5. The values differ because a single run starts from random centres and can end in a different local minimum. `n_init=10` repeats the whole run from 10 starts and keeps the lowest inertia.
- **(b)** With `n_init=10`, the inertia for k = 1, 2, 3, 4 is 2314, 1659, 1278, 1181 (and lower after that). The big drops stop at k = 3, so the elbow is at **k = 3**. The elbow is not very sharp, so I also note that it agrees with the 3 cultivars.
- **Why not simply minimise inertia?** Inertia always decreases when k grows and is 0 at k = 178 (every wine its own cluster), so minimising it would choose the largest k and say nothing about the structure.

![elbow](PW4/results/B4_elbow.png)

#### B5. What are the clusters?
Cluster sizes: 65 / 51 / 62. Centres in real units (`scaler.inverse_transform`), main measurements only:

| cluster | alcohol | malic_acid | flavanoids | color_intensity | hue | proline |
|---|---|---|---|---|---|---|
| 0 (65 wines) | 12.25 | 1.90 | 2.05 | 2.97 | 1.06 | 510 |
| 1 (51 wines) | 13.13 | 3.31 | 0.82 | 7.23 | 0.69 | 619 |
| 2 (62 wines) | 13.68 | 2.00 | 3.00 | 5.45 | 1.07 | 1100 |

- Cluster 0: light wines with low alcohol, pale colour and low proline.
- Cluster 1: dark, acidic wines (high malic acid, high colour intensity, low hue) that are poor in flavanoids and phenols.
- Cluster 2: rich, strong wines with the highest alcohol, proline, flavanoids and phenols.

![clusters on PC1-PC2](PW4/results/B5_clusters.png)

#### B6. The reveal
Crosstab (rows = true cultivar, columns = cluster): cultivar 0 -> [0, 0, 59]; cultivar 1 -> [65, 3, 3]; cultivar 2 -> [0, 48, 0]. Agreement = (65 + 48 + 59) / 178 = 172 / 178.

| version of K-Means (k = 3) | agreement |
|---|---|
| scaled data | 0.966 |
| raw data | 0.702 |
| first 2 PCs of the scaled data | 0.966 |

- **Raw 0.702:** on raw data the Euclidean distance is dominated by proline (as PC1 was in B2), so the clusters follow proline and not the other chemistry.
- **Scaled 0.966:** every measurement counts equally, so the clusters follow the real chemical differences.
- **First 2 PCs 0.966:** PC1 and PC2 keep only 55.4% of the variance but still contain what separates the groups.
- **What it says about the grapes:** K-Means never saw the cultivars, yet recovers them for 172 of 178 wines. So the three varieties differ clearly and systematically in their chemistry (phenols, alcohol, proline, colour). The 6 errors are cultivar-1 wines lying between groups.

#### Bonus: what do labels buy you?
Supervised KNN (test_size 0.25, random_state 42): test accuracy 0.933 with all 13 features and 0.933 with 2 PCs. This comparison with the agreement of 0.966 is not completely fair: the supervised model sees the labels and is scored on 45 held-out wines (0.933 = 42/45, so one wine is worth about 2.2 points), while the agreement is computed in-sample on all 178 wines and its cluster-to-cultivar matching is chosen after looking at the labels. Different data, different metric, different information.

#### B7. Snakemake
1. `snakemake -n` after deleting `data/` and `results/` showed 4 jobs (`fetch`, `session_a`, `session_b`, `all`), all with reason "Missing output files".
2. `snakemake --cores 1` ran all 4 jobs (4 of 4, 100%).
3. Running it again printed "Nothing to be done (all requested files are present and up to date)", because every output is newer than its inputs.
4. After changing `K_CHOSEN` from 7 to 15 in `sessionA.py`, only 2 jobs ran: `session_a` (reason: *Updated input files: sessionA.py*) and `all` (its input `results/A_metrics.csv` changed). `session_b` did not rerun because `sessionB.py` and its output did not change. `fetch` did not rerun because it has no inputs and `data/concrete.csv` already exists, so there was no reason to download it again. I then set K back to 7 and reran, so the results match this README.

Snakemake compares file timestamps of outputs and inputs, so it redoes only what a change affects. The one command that reproduces all of PW4 is `snakemake --cores 1` (run in `PW4/`).

---

## PW5 --- Signal Processing: Where Was the Earthquake, and How Strong?

Reproduce the figures with `cd PW5 && python explore.py` (seismogram A, steps 1-8) and the results table for both earthquakes with one command: `cd PW5 && snakemake --cores 1`.
Files: `explore.py`, `analyse.py`, `report.py`, `Snakefile`, `data/`, `figures/`, `results/`.
The record has three channels (Z vertical, N north-south, E east-west) of ground velocity in m/s, sampled at 100 Hz for 300 s (30000 samples). P-waves travel at 6.2 km/s and S-waves at 3.6 km/s.

### 1. The record
![three channels](PW5/figures/fig1_channels.png)

The first, weaker shaking starts at about 108 s and is clearest on Z. The later, stronger shaking starts at about 144 s and is largest on the horizontal channels N and E (up to about 14-15 mm/s, against 5.7 mm/s on Z). In the first 60 s the station is not completely still:

![first 60 s](PW5/figures/fig1_zoom60.png)

there are slow waves of about 0.005 mm/s (std 0.0022 mm/s), thousands of times smaller than the earthquake, and they look the same on all three channels. They are the background noise that step 2 explains.

### 2. The spectrum
![fft against index and against frequency](PW5/figures/fig2a_fft_index_vs_freq.png)

Against the array index the spectrum has no physical meaning: it just looks like two peaks at the two ends. `fftfreq` gives the frequency in Hz of every element: the first half goes from 0 to +50 Hz (half of the sampling rate) and the second half from -50 Hz to 0. The spectrum is mirrored around 0 Hz because the signal is real: the amplitude at -f is the same as at +f, so the negative half contains no new information.

![spectra of quiet part and whole record](PW5/figures/fig2b_spectra.png)

The quiet part (first 60 s) is strongest at about 0.1-0.3 Hz (peak at 0.15 Hz): this is the microseism from ocean waves. Above about 0.7 Hz it is a flat floor of about 1e-8 m/s. The earthquake raises the spectrum most in the band 0.5-10 Hz:

| band (Hz) | quiet | whole record | whole / quiet |
|---|---|---|---|
| 0.02-0.5 | 4.5e-07 | 4.7e-05 | 103 |
| 0.5-10 | 8.4e-09 | 7.1e-06 | 848 |
| 10-25 | 6.9e-09 | 1.2e-06 | 167 |
| 25-50 | 6.9e-09 | 2.2e-07 | 32 |

### 3. Inverse transform and band-pass filter
`np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)` is `True`. Filtering in the frequency domain relies on this: I delete some frequencies and then go back to time; if going forth and back changed the signal, the result would be damaged by the transform itself and not only by the frequencies I removed.

I used a band-pass from a = 0.5 Hz to b = 10 Hz. a = 0.5 Hz removes the microseism, which lies below about 0.4 Hz in the quiet spectrum; b = 10 Hz keeps the band where the earthquake is far above the noise and removes the high frequencies where the earthquake spectrum falls toward the noise floor.

![raw and filtered](PW5/figures/fig3b_filtered.png)

![what was removed](PW5/figures/fig3c_removed.png)

What was removed (Z minus the filtered Z): in the quiet part, the slow microseism waves and fast noise; around 108-125 s, fast shaking, which is the part of the P-wave above 10 Hz; around 145-170 s, large slow swings, which are the part of the S and surface waves below 0.5 Hz. So the filter also removes a part of the real earthquake: the maximum of |Z| falls from 5.69 to 3.45 mm/s. One side effect: in the first 60 s the filtered Z has a larger std (0.0048 mm/s) than the raw Z (0.0022 mm/s). The hard cut at 0.5 Hz is not causal, so low-frequency energy of the earthquake is smeared into the time before it starts (ringing, up to 0.026 mm/s before 100 s). The lecture mentions this and proposes a smooth filter (`butter` + `filtfilt`). It does not affect my P pick, because the threshold (0.093 mm/s) is well above the ringing.

### 4. Envelopes
![envelopes, 0.5 s window](PW5/figures/fig4_envelopes.png)

The envelope is the moving average of the absolute value (0.5 s window): the maximum is 1.856 mm/s for Z and 8.050 mm/s for the horizontal motion.

![three window lengths](PW5/figures/fig4_windows.png)

With a window of 0.05 s the envelope follows every single wiggle: it is very jagged, with hundreds of small peaks, so a threshold or a peak finder can be triggered by one random spike. With 5 s it is very smooth but blurred: the envelope starts to rise about 2 s before the real onset (already at about 106 s for P), the maximum is lower (1.15 mm/s) and the P and S bumps begin to merge, so the arrival time would be too early. 0.5 s is a compromise.

### 5. Arrival times
tP is the first time the Z envelope exceeds 5% of its maximum (level 0.093 mm/s) and tS the first time after tP + 2 s that the horizontal envelope exceeds 10% of its maximum (level 0.805 mm/s):

![arrival times](PW5/figures/fig5_arrivals.png)

tP = 108.42 s and tS = 144.08 s. `find_peaks` on the horizontal envelope puts the maximum at 152.03 s, which is 7.95 s after tS. An arrival is the moment the shaking starts, not when it is largest. S-wave shaking grows for several seconds, so using the maximum would make tS - tP about 8 s too long and the distance far too large (every second of error in tS is about 8.6 km, so about 68 km here).

### 6. Distance
R = (tS - tP) / (1/vS - 1/vP) = 35.66 s x 8.585 km/s = **306.1 km**. If tS is uncertain by 1 s, R changes by 8.6 km (2.8%). The origin time is tP - R/vP = **59.04 s** (the same from S).

### 7. Spectrogram
![spectrogram of Z](PW5/figures/fig7_spectrogram.png)

The P-wave (from 108 s) spreads over the whole 0-10 Hz range and has the highest frequencies. The S-wave (from 144 s) is stronger and concentrated at lower frequencies, mostly 0-3 Hz. The later surface waves (after about 170 s) keep only the lowest frequencies, below about 1 Hz. The spectrogram shows when each frequency is present, which the single spectrum of step 2 cannot show: that spectrum contains the same frequencies but loses their order in time.

### 8. Magnitude
PGV = max of sqrt(N^2 + E^2) of the raw record = **1.5105 cm/s**, and M = (log10 PGV + log10 R + 1.0) / 0.55 = **6.66**.
`log10 R` is in the formula because ground motion becomes smaller with distance. Without it the same earthquake would get a different magnitude depending on where the station is: in my check, PGV half as large (twice the distance) gives M = 1.60 instead of 2.14 without the R term (and both far too small), while with the R term the estimate stays 6.66 at both distances. From the formula, log10 PGV = 0.55 M - 1 - log10 R, so for one magnitude unit more at the same distance PGV is 10^0.55, about 3.5 times larger (the text says "about 10 times", which is the rule of thumb for the classical scale; with this formula it is 3.5).

### 9. The whole system
`analyse(csv_file)` (steps 3-8) is the same function for both records:

| record | tP (s) | tS (s) | R (km) | origin (s) | PGV (cm/s) | M |
|---|---|---|---|---|---|---|
| A | 108.42 | 144.08 | 306.1 | 59.04 | 1.510 | 6.66 |
| B | 84.25 | 102.43 | 156.1 | 59.08 | 0.571 | 5.36 |

Earthquake B was closer (156 km against 306 km, shorter S-P gap) and earthquake A was stronger (M 6.66 against 5.36). A has the larger PGV even though it was farther away, and the distance term in the magnitude formula makes the difference even bigger.

### 10. Snakemake
Rules: `analyse` (both data files and `analyse.py` -> `results/events.csv`), `report` (`results/events.csv` and `report.py` -> `results/report.txt`) and `all`.
- **(a)** After deleting `results/` the dry run showed 3 jobs (reason: missing output files) and `snakemake --cores 1` ran `analyse`, `report` and `all`.
- **(b)** The second run printed "Nothing to be done (all requested files are present and up to date)", because every output is newer than its inputs.
- **(c)** After changing only the wording in `report.py`, only `report` and `all` ran (reason: *Updated input files: report.py*). `analyse` did not rerun, because none of its inputs changed.
- **(d)** After changing the cut-off b in `analyse.py` (10 to 8 Hz), `analyse`, `report` and `all` all ran: `analyse` because `analyse.py` is its input, and `report` because its input `results/events.csv` was rebuilt. The numbers changed a little (for example R of A from 306.1 to 306.6 km), so the result is not sensitive to this cut-off. After that I put b back to 10 Hz and reran, so the table above matches the files.
- The difference between (c) and (d) is what I want from a pipeline: a change that cannot affect the numbers (wording) rebuilds only the last step, and a change in the analysis rebuilds everything that depends on it, so I never redo work needlessly and never keep an old, out-of-date result.
