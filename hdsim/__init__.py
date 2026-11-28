"""hdsim: a small simulation framework for regression when p >= n.

Modules
  simulate     data-generating process: block-correlated features, sparse / dense / nonlinear
               signals, heavy tails, missing values, a chosen signal-to-noise ratio
  preprocess   median imputation + scaling, optionally signed log + winsorizing first
  best_subset  best-subset OLS with a VIF filter (the selection rule under study), vectorized
  methods      the nine learners, each one scikit-learn Pipeline with its tuning inside
  evaluate     nested CV, the naive "select on all rows, then cross-validate" pipeline,
               permutation tests
  experiments  the four experiments and the parallel engine that writes results to CSV
  theory       asymptotic test R^2 of minimum-norm least squares (double descent)
"""
from .evaluate import OuterCV, cv_r2, naive_best_subset_cv_r2, permutation_test
from .experiments import EXPERIMENTS, Experiment, MethodSpec, run_experiment, run_task
from .methods import METHODS, make_method
from .simulate import Draw, Scenario, draw

__all__ = ["Draw", "EXPERIMENTS", "Experiment", "METHODS", "MethodSpec", "OuterCV", "Scenario",
           "cv_r2", "draw", "make_method", "naive_best_subset_cv_r2", "permutation_test",
           "run_experiment", "run_task"]
