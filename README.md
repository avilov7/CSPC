# CSPC - Computer Science for Physics and Chemistry

Five practicals in Python, from simulating radioactive decay to locating earthquakes from seismograms. Each practical has its own folder with code, figures and results. Step-by-step notes are in [docs/DETAILS.md](docs/DETAILS.md).

| Jump to | What it covers |
| --- | --- |
| [PW1 Foundations and decay](#pw1-foundations-and-decay) | Git, tests, a fast decay simulation, a plotting pipeline |
| [PW2 Numerical methods](#pw2-numerical-methods) | Derivatives of noisy data, optimizers, fitting chemical data |
| [PW3 Statistical inference](#pw3-statistical-inference) | Normality, group comparison, a hidden confounder |
| [PW4 Machine learning](#pw4-machine-learning) | Concrete strength prediction, wine clustering |
| [PW5 Seismic signal analysis](#pw5-seismic-signal-analysis) | Wave arrivals, earthquake distance and magnitude |

To reproduce a result, follow the [environment setup](#environment-setup) and run the commands under each practical from the repository root.

## PW1 Foundations and decay

**Lab A.** I set up the repository, the conda environment `cspc` and three tests for the decay simulation (initial population, negative rate raises `ValueError`, average over many seeds close to the analytical law). With 200,000 atoms the Python loop took 2.0147 s and the NumPy version 0.0002 s, about 12,000 times faster, because one binomial draw replaces a loop over every atom.

**Lab B.** The observed counts follow N(t) = N0 exp(-0.3 t) and scatter more at late times, when few atoms are left. A one-rule Snakemake pipeline rebuilds the figure only when the data or `plot.py` changes. [Observed vs analytical decay](PW1/Lab%20B/figure.png)

![Observed vs analytical decay](PW1/Lab%20B/figure.png)

```bash
(cd "PW1/Lab A" && python -m pytest -q && python speed.py)
(cd "PW1/Lab B" && snakemake --cores 1)
```

## PW2 Numerical methods

**Lab A.** Differentiating the free-fall positions twice gives a mean acceleration of -8.58 m/s² instead of -9.81. The one-sided derivatives at the two ends are the noisiest points: without 5 points at each end the mean is -10.03, and the slope of v(t) is -9.68. The acceleration noise is large (std 28.72 m/s²), but integrating twice recovers the position within 0.78 m. [Free fall](PW2/Lab%20A/motion.png)

![Free fall: position, velocity, acceleration](PW2/Lab%20A/motion.png)

**Lab B.** All three optimizers find the minimum x = 3 of (x-3)² + 1. For x⁴ - 3x² + x + 5 the start matters: from 0 Newton lands on a local maximum (x = 0.170); from 2 gradient descent and Newton stop in a local minimum (x = 1.131) and only SLSQP finds the global one (x = -1.301).

- Reaction kinetics: k = 0.2618. [Fit](PW2/Lab%20B/kinetics.png)
- Equilibrium with K = 16: x = 0.6667, so H₂ = I₂ = 0.333 mol and HI = 1.333 mol. [Plot](PW2/Lab%20B/equilibrium.png)
- Titration: steepest slope at 50.00 mL, pH 7.00. [Curve](PW2/Lab%20B/titration.png)

![Kinetics fit](PW2/Lab%20B/kinetics.png)
![Equilibrium](PW2/Lab%20B/equilibrium.png)
![Titration](PW2/Lab%20B/titration.png)

```bash
(cd "PW2/Lab A" && python analysis.py)
(cd "PW2/Lab B" && python warmup.py && python kinetics.py && python equilibrium.py && python titration.py)
```

## PW3 Statistical inference

On the 303 Cleveland patients, `chol` is the most skewed variable (long tail up to 564). Shapiro-Wilk and Q-Q plots reject normality for all four variables, so I used non-parametric tests. [Histograms](PW3/distributions.png) · [Q-Q plots](PW3/qqplots.png)

![Distributions](PW3/distributions.png)
![Q-Q plots](PW3/qqplots.png)

Patients with heart disease reach a lower maximum heart rate: median 142 vs 161 bpm (Mann-Whitney p = 1.9e-13, about 19 bpm lower). Age and maximum heart rate are negatively correlated (r = -0.39). [Group means](PW3/thalach_means_errorbars.png) · [Age vs heart rate](PW3/age_vs_thalach.png)

![Group means with error bars](PW3/thalach_means_errorbars.png)
![Age vs max heart rate](PW3/age_vs_thalach.png)

In the synthetic chemical data cadmium looks like the cause (r = 0.880 vs 0.385 for benzene), but it follows the pollution index. After removing pollution the partial correlation of cadmium falls to 0.013 and benzene keeps 0.755. This is observational data, so it supports causation but does not prove it. [Bands of equal pollution](PW3/chemicals_within_bands.png)

![Chemicals within bands of equal pollution](PW3/chemicals_within_bands.png)

```bash
(cd PW3 && python pw3_session1.py && python pw3_session2.py)
```

## PW4 Machine learning

**Session A, concrete.** After removing 25 duplicates (1005 rows, 804 train / 201 test) a linear model has test RMSE 11.19 MPa and underfits. A degree-3 polynomial lowers it to 5.95 MPa (R² 0.881). Degree 4 has 494 features for 804 rows and overfits: test RMSE 39.4 MPa, and adjusted R² does not warn about it. For "strength ≥ 40 MPa", KNN (K = 7) and a depth-5 tree reach about 0.84 accuracy. Raising the KNN threshold from 0.5 to 0.9 cuts false accepts from 15 to 1 but raises missed good mixes from 18 to 54. Cement and age are the most important inputs. [Importance](PW4/results/A8_importance.png)

![Feature importance](PW4/results/A8_importance.png)

**Session B, wine.** On raw data PC1 is just proline (99.8 % of the variance) because PCA ignores units. After scaling, K-Means with k = 3 (elbow) puts 172 of 178 wines with their cultivar (0.966, against 0.702 on raw data). [Clusters](PW4/results/B5_clusters.png)

![Wine clusters on PC1-PC2](PW4/results/B5_clusters.png)

```bash
(cd PW4 && snakemake --cores 1)
```

## PW5 Seismic signal analysis

Each seismogram has three channels. I band-pass filter to 0.5-10 Hz, pick the P arrival from the vertical channel and the S arrival from the horizontal ones, get the distance from the S-P gap (vP = 6.2, vS = 3.6 km/s), then the magnitude from distance and peak horizontal velocity.

| Record | tP (s) | tS (s) | Distance (km) | PGV (cm/s) | Magnitude |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 108.42 | 144.08 | 306.1 | 1.510 | 6.66 |
| B | 84.25 | 102.43 | 156.1 | 0.571 | 5.36 |

B is closer because its S-P gap is shorter. A is stronger even though it is farther away. A 1 s error in tS moves the distance by about 8.6 km. [Arrival picks](PW5/figures/fig5_arrivals.png) · [Spectrogram](PW5/figures/fig7_spectrogram.png) · [Report](PW5/results/report.txt)

![Seismogram channels](PW5/figures/fig1_channels.png)
![Arrival picks](PW5/figures/fig5_arrivals.png)
![Spectrogram](PW5/figures/fig7_spectrogram.png)

```bash
(cd PW5 && snakemake --cores 1)   # events table and report for A and B
(cd PW5 && python explore.py)     # figures for record A
```

## Environment setup

```bash
conda env create -f "PW1/Lab A/environment.yml"
conda activate cspc
conda install -c conda-forge matplotlib scipy pandas scikit-learn snakemake
pip install ucimlrepo   # only to re-download the concrete data in PW4
```
