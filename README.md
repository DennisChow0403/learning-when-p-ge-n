# Learning when p ≥ n

A simulation study of regression with more candidate features than observations. It asks two questions:

1. **Which learner predicts best** when $p \ge n$, depending on sample size, sparsity, feature correlation, nonlinearity and heavy tails?
2. **How much does a common validation shortcut overstate accuracy?** The shortcut is to choose the features on all observations and only then cross-validate the chosen model.

The study compares nine learners, from best-subset selection and penalized regression to kernel ridge and random forests, over 144 simulated scenarios. Each fitted model is scored on 10,000 fresh test draws, so its true accuracy is known.

## Background

The project grew out of a credit-scoring internship. The team fit a separate model for each industry, and the industries large enough to model had only 19 to 41 rated firms but 30 to 42 financial features. Their model-selection rule was:

1. fit every three-feature OLS model on all firms of an industry;
2. keep the model with the highest adjusted $R^2$, among those whose variance inflation factors are all below 10;
3. report that model's leave-one-out cross-validated $R^2$.

Every held-out firm in step 3 already took part in the search of step 1, so the reported $R^2$ is biased upward. This repository measures how large that bias is and compares the alternatives. The credit data are proprietary and are not included; everything here runs on simulated data.

![Where the feature search sits](figures/fig1_validation.png)

## Main results

**Choosing features before cross-validating makes noise look predictive.** The demo draws 20 rows and 50 features with a response that is pure noise:

```
$ python examples/selection_bias_demo.py
Pure noise, n = 20, p = 50 (19,600 candidate triples), 20 data sets

                                               median R^2             range
1. choose features on all rows, then LOO CV          0.44      0.08 to 0.61
2. nested LOO CV                                    -1.46     -4.68 to 0.14
3. true test R^2 of the chosen model                -0.98    -3.88 to -0.69
```

The first estimate reports signal that is not there. The nested estimate is noisy and somewhat pessimistic, because each fit uses 19 rows instead of 20, but it no longer finds signal in noise.

Over the full optimism experiment (Fig. 4), selecting on all rows overstates $R^2$ by a median of 0.43 to 1.74 at $n = 20$ and by 0.12 to 0.67 at $n = 50$. Nested cross-validation, which redoes the search inside every training set, removes the bias. For the nested lasso, the median gap between CV and true $R^2$ lies between −0.22 and −0.04 in all 18 cells.

![Optimism of cross-validation](figures/fig4_optimism.png)

**At n = 20, almost nothing can be learned once p ≥ 50.** The best median test $R^2$ in those cells is 0.12, against an achievable 0.67, and the best-subset rule is the worst of the nine learners in every one of them. With more data the answer depends on the signal:

- **Sparse signals:** the lasso and elastic net win. At $n = 50$, $p = 500$ the lasso reaches 0.23 while ridge stays at 0.01.
- **Dense signals:** ridge and kernel ridge lead. At $n = p = 100$ ridge reaches 0.38 and the lasso 0.29.
- **Nonlinear signals:** nonlinear learners gain little.

Averaged over all 144 cells, the mean ranks are:

| Learner | Mean rank |
| --- | --- |
| Kernel ridge | 2.7 |
| Ridge | 3.2 |
| Elastic net | 3.7 |
| Random forest | 4.1 |
| Lasso | 4.3 |
| PLS | 5.3 |
| Training mean | 6.8 |
| Best subset | 7.2 |
| Minimum-norm OLS | 7.7 |

![Median test R^2 by scenario](figures/fig3_method_heatmap.png)

**Minimum-norm least squares shows double descent; tuned ridge does not.** With $n = 40$, the test $R^2$ of minimum-norm OLS falls to −4.5 at $p = 38$, then recovers to 0.24 at $p = 80$. This matches the asymptotic theory of Hastie et al. (2022). Ridge with a cross-validated penalty declines smoothly through $p = n$.

A practical detail mattered here. The first version tuned ridge with scikit-learn's efficient leave-one-out formula. Near $p = n$ that formula favored the smallest penalty, so the fit interpolated, and 13% of fits at $n = p = 20$ had a test $R^2$ below −0.5. Tuning by 5-fold CV cut this to 5%.

![Double descent](figures/fig2_double_descent.png)

**Preprocessing matters as much as the model once there is signal to find.** At $n = 50$, $p = 100$, log-normal features cut the lasso from 0.42 to 0.02. A signed log transform with 5/95 winsorizing brings it back to 0.32, but the same transform costs 0.01 to 0.06 when the features are already Gaussian (Fig. 5).

![Stress tests](figures/fig5_stress.png)

## Quick start

Python 3.10 or later; tested with Python 3.12.

```bash
pip install -r requirements.txt
python -m unittest -v                     # 22 tests, about 10 s
python examples/selection_bias_demo.py    # the table above, about 20 s
python make_figures.py                    # all figures from the shipped results, about 10 s
```

The same commands are available as `make test`, `make demo` and `make figures`.

## Reproducing the study

`results/` ships the raw output of every experiment as `.csv.gz` files, one row per data set and method. To rerun an experiment:

```bash
python run_simulation.py all --list       # sizes only, runs nothing
python run_simulation.py all --quick      # smoke test of every experiment, under a minute
python run_simulation.py methods          # one full experiment, using all cores
python run_simulation.py methods --resume # continue after an interruption
```

A fresh run writes `results/<experiment>.csv`. `make_figures.py` uses that file when it exists and the shipped `.csv.gz` otherwise.

Every (experiment, cell, replication) gets its own random seed, derived from `--seed` (default 2026). Results therefore do not depend on the number of cores or on the order in which tasks finish.

| Experiment | Question | Cells | Replications | Time on 8 cores |
| --- | --- | --- | --- | --- |
| `methods` | Which learner predicts best (Fig. 3) | 144: $n$ ∈ {20, 50, 100} × $p$ ∈ {20, 50, 100, 500} × $\rho$ ∈ {0, 0.5, 0.9} × sparse/dense × linear/nonlinear | 100 | about 1 h |
| `optimism` | CV $R^2$ vs true $R^2$, selecting first vs nested (Fig. 4) | 18: $n$ ∈ {20, 50} × $p$ ∈ {20, 50, 100} × no/sparse/dense signal | 50 | 10–15 min |
| `double_descent` | Minimum-norm OLS vs ridge through $p = n$ (Fig. 2) | 21 values of $p$, $n = 40$, SNR 5 | 100 | about 5 min |
| `stress` | Heavy tails, missing values, low SNR, with and without robust preprocessing (Fig. 5) | 10: two baselines × (baseline + 4 one-factor changes) | 100 | 5–10 min |

## Repository layout

| Path | Contents |
| --- | --- |
| `hdsim/simulate.py` | Data-generating process |
| `hdsim/preprocess.py` | Median imputation and scaling, optionally a signed log and winsorizing first |
| `hdsim/best_subset.py` | The best-subset rule above as a vectorized scikit-learn estimator; $p = 100$ (161,700 triples) takes a fraction of a second |
| `hdsim/methods.py` | The nine learners, each one `Pipeline(preprocessing → model)` with its tuning inside |
| `hdsim/evaluate.py` | Nested cross-validation, the select-first pipeline, permutation tests, selection metrics |
| `hdsim/experiments.py` | The four experiments and the parallel runner |
| `hdsim/theory.py` | Asymptotic test $R^2$ of minimum-norm OLS, for Fig. 2 |
| `run_simulation.py` | Command-line entry point for the experiments |
| `make_figures.py` | Figures (PDF and PNG) and the summary tables behind them |
| `examples/selection_bias_demo.py` | The demo above |
| `tests/test_hdsim.py` | Unit tests (standard library `unittest`) |
| `results/` | Raw experiment output |
| `figures/`, `figures/tables/` | Figures and the numbers each figure shows |

## Learners

Every learner is a single scikit-learn pipeline: median imputation, standardization, then the model. Tuning parameters are chosen by 5-fold CV on the training rows only, so wrapping a pipeline in an outer CV gives nested CV automatically.

| Learner | Specification |
| --- | --- |
| Training mean | Predicts the mean of the training response |
| Minimum-norm OLS | Least squares; the pseudo-inverse solution when $p > n$ |
| Best subset | Best 3-feature OLS by adjusted $R^2$ among subsets with all VIF < 10 (2 features if none passes); exhaustive for $p \le 100$, forward stepwise above |
| Ridge | 50 penalties log-spaced in $[10^{-3}, 10^{4}]$, chosen by 5-fold CV |
| Lasso | 100-value path from $\lambda_{\max}$ down to $10^{-3}\lambda_{\max}$ |
| Elastic net | As the lasso, with $L_1$ share ∈ {0.2, 0.5, 0.8} |
| PLS | 1 to 5 components |
| Kernel ridge | RBF kernel with $\gamma = c/p$, $c$ ∈ {0.1, 1, 10}; penalty ∈ {0.01, 0.1, 1, 10} |
| Random forest | 300 trees, a third of the features per split, at least 2 observations per leaf; not tuned |

## Simulation design

- **Features.** Latent features $Z$ are standard normal in four blocks, with correlation $\rho^{|j-k|}$ inside a block. This mimics financial ratios that cluster into leverage, profitability, liquidity and size.
- **Signal.** A sparse signal has five coefficients of ±1 spread across the blocks; a dense signal draws all $p$ coefficients from $N(0, 1)$. The nonlinear form adds $\mathbf{1}\{z_a > 1\} - \mathbf{1}\{z_b < -1\} + z_a z_c$ on the strongest features, scaled to the variance of the linear part.
- **Noise.** It is set so that SNR = Var(signal) / Var(noise) = 2, so the best achievable test $R^2$ is 2/3.
- **Stress tests.** The signal always lives on $Z$; only what the learner sees changes. The learner gets $\exp(Z)$ (log-normal, like dollar amounts), $Z\sqrt{3/\chi^2_3}$ ($t_3$, like ratio blow-ups) or $Z$ with 15% of the values missing at random.
- **True accuracy.** Each fitted model is scored on 10,000 new draws from the same distribution.
- **Optimism** is the CV $R^2$ minus the true test $R^2$ of the same final model. CV $R^2$ is computed from the pooled out-of-fold predictions, not averaged over folds.
- **Outer CV** is leave-one-out when $n < 30$, otherwise 5-fold. The optimism experiment repeats the 5-fold split twice.

Each output row holds the scenario (`n, p, rho, signal, form, tails, missing, snr`, …), the `method` (with `+robust` when the robust preprocessing is used), the `validation` (`none`, `nested` or `naive`) and the measured columns: `true_r2, test_rmse, oracle_r2, cv_r2, optimism, n_selected, tpr, fdr, fit_seconds, cv_seconds`.

## References

- Hastie, T., Montanari, A., Rosset, S. and Tibshirani, R. J. (2022). Surprises in high-dimensional ridgeless least squares interpolation. *The Annals of Statistics* 50(2), 949–986.
- Varma, S. and Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 7, 91.
- Freedman, D. A. (1983). A note on screening regression equations. *The American Statistician* 37(2), 152–155.
- Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer.

## License

MIT
