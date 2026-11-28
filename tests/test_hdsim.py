"""Unit tests. Run from the repository root:  python -m unittest -v"""
import unittest
from itertools import combinations

import numpy as np

from hdsim.best_subset import BestSubsetOLS
from hdsim.evaluate import OuterCV, cv_r2, naive_best_subset_cv_r2, permutation_test, selection_metrics
from hdsim.experiments import COLUMNS, EXPERIMENTS, quick_version, run_task
from hdsim.methods import METHODS, make_method
from hdsim.preprocess import SignedLogWinsorizer
from hdsim.simulate import Scenario, block_slices, draw


class TestSimulate(unittest.TestCase):
    def test_shapes_and_reproducible(self):
        sc = Scenario(n=20, p=50, n_test=500)
        a, b = draw(sc, 7), draw(sc, 7)
        self.assertEqual(a.X.shape, (20, 50))
        self.assertEqual(a.X_test.shape, (500, 50))
        np.testing.assert_array_equal(a.X, b.X)
        np.testing.assert_array_equal(a.y_test, b.y_test)
        self.assertFalse(np.array_equal(a.X, draw(sc, 8).X))

    def test_block_correlation(self):
        sc = Scenario(n=10, p=8, n_blocks=2, rho=0.6, n_test=40_000)
        C = np.corrcoef(draw(sc, 1).X_test, rowvar=False)
        self.assertAlmostEqual(C[0, 1], 0.6, delta=0.02)      # neighbours in block 1
        self.assertAlmostEqual(C[0, 2], 0.36, delta=0.02)     # rho^2
        self.assertAlmostEqual(C[3, 4], 0.0, delta=0.02)      # across blocks
        self.assertEqual(block_slices(10, 4), [slice(0, 2), slice(2, 5), slice(5, 8), slice(8, 10)])

    def test_snr_sets_oracle_r2(self):
        for snr in (0.5, 2.0):
            for form in ("linear", "nonlinear"):
                d = draw(Scenario(p=30, snr=snr, form=form, n_test=40_000), 3)
                self.assertAlmostEqual(d.oracle_r2, snr / (1 + snr), delta=0.02, msg=(snr, form))

    def test_signal_variants(self):
        d = draw(Scenario(p=40, signal="sparse", n_active=5), 0)
        self.assertEqual(d.support.sum(), 5)
        self.assertEqual(draw(Scenario(p=40, signal="dense"), 0).support.sum(), 40)
        self.assertAlmostEqual(draw(Scenario(signal="none", n_test=20_000), 0).oracle_r2, 0.0, delta=0.01)

    def test_tails_and_missing(self):
        d = draw(Scenario(p=20, tails="lognormal", missing=0.15, n_test=20_000), 0)
        self.assertTrue(np.nanmin(d.X_test) > 0)
        self.assertAlmostEqual(np.isnan(d.X_test).mean(), 0.15, delta=0.01)
        t3 = draw(Scenario(p=20, tails="t3", n_test=20_000), 0).X_test
        self.assertGreater(np.abs(t3).max(), 15)              # heavy tails show up

    def test_signed_log_winsorizer(self):
        X = np.array([[-1000.0, np.nan], [0.0, 1.0], [10.0, 2.0], [1e6, 3.0]])
        Z = SignedLogWinsorizer(0, 100).fit(X).transform(X)
        self.assertTrue(np.isnan(Z[0, 1]))
        self.assertAlmostEqual(Z[2, 0], np.log1p(10.0))


def brute_force_best(X, y, k, max_vif=10.0):
    n = len(y)
    Xc, yc = X - X.mean(0), y - y.mean()
    best, best_rss = None, np.inf
    for S in combinations(range(X.shape[1]), k):
        Z = Xc[:, S]
        R = np.corrcoef(Z, rowvar=False)
        if np.linalg.det(R) <= 1e-10 or np.diag(np.linalg.inv(R)).max() >= max_vif:
            continue
        b = np.linalg.lstsq(Z, yc, rcond=None)[0]
        rss = np.sum((yc - Z @ b) ** 2)
        if rss < best_rss:
            best, best_rss = S, rss
    return best


class TestBestSubset(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for trial in range(5):
            X, y = rng.standard_normal((15, 9)), rng.standard_normal(15)
            self.assertEqual(BestSubsetOLS().fit(X, y).support_, brute_force_best(X, y, 3), msg=trial)

    def test_recovers_truth_and_predicts(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((30, 20))
        y = 5 + 3 * X[:, 0] - 2 * X[:, 3] + X[:, 5] + 0.05 * rng.standard_normal(30)
        m = BestSubsetOLS().fit(X, y)
        self.assertEqual(m.support_, (0, 3, 5))
        self.assertEqual(m.search_, "exhaustive")
        self.assertAlmostEqual(m.intercept_, 5, delta=0.1)
        np.testing.assert_allclose(m.predict(X), y, atol=0.3)

    def test_vif_filter_blocks_collinear_pair(self):
        rng = np.random.default_rng(2)
        X = rng.standard_normal((40, 6))
        X[:, 1] = X[:, 0] + 0.01 * rng.standard_normal(40)    # near copy of x0
        y = X[:, 0] + 2 * X[:, 1] + X[:, 4] + 0.1 * rng.standard_normal(40)
        S = BestSubsetOLS().fit(X, y).support_
        self.assertFalse({0, 1} <= set(S))

    def test_forward_fallback_for_large_p(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((25, 30))
        y = 3 * X[:, 2] - 2 * X[:, 7] + X[:, 11] + 0.05 * rng.standard_normal(25)
        m = BestSubsetOLS(max_exhaustive_p=10).fit(X, y)
        self.assertEqual(m.search_, "forward")
        self.assertEqual(set(m.support_), {2, 7, 11})


class TestMethods(unittest.TestCase):
    def test_every_method_fits_p_greater_than_n_with_missing(self):
        d = draw(Scenario(n=20, p=40, missing=0.1, n_test=200), 4)
        for name in METHODS:
            for prep in ("standard", "robust"):
                pred = make_method(name, prep).fit(d.X, d.y).predict(d.X_test)
                self.assertEqual(pred.shape, (200,), msg=(name, prep))
                self.assertTrue(np.all(np.isfinite(pred)), msg=(name, prep))


class TestEvaluate(unittest.TestCase):
    def test_loo_r2_of_mean_model_is_exact(self):
        # LOO residual of the mean model is n/(n-1) * (y_i - ybar), so R^2 = 1 - (n/(n-1))^2
        n = 12
        X, y = np.zeros((n, 1)), np.random.default_rng(0).standard_normal(n)
        self.assertAlmostEqual(cv_r2(make_method("mean"), X, y, OuterCV(kind="loo")), 1 - (n / (n - 1)) ** 2)

    def test_kfold_repeats(self):
        o = OuterCV(n_splits=5, n_repeats=3)
        reps = o.repeats(50)
        self.assertEqual((len(reps), len(reps[0]), o.n_fits(50), o.n_fits(20)), (3, 5, 15, 20))
        self.assertEqual(sorted(np.concatenate([te for _, te in reps[0]])), list(range(50)))

    def test_naive_validation_is_optimistic_on_pure_noise(self):
        naive, nested = [], []
        for seed in range(4):
            d = draw(Scenario(n=20, p=30, signal="none", n_test=100), seed)
            naive.append(naive_best_subset_cv_r2(d.X, d.y, OuterCV())[0])
            nested.append(cv_r2(make_method("best_subset"), d.X, d.y, OuterCV()))
        self.assertGreater(np.mean(naive), 0.0)
        self.assertGreater(np.mean(naive) - np.mean(nested), 0.3)

    def test_permutation_test(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((25, 3))
        y = 2 * X[:, 0] + 0.1 * rng.standard_normal(25)
        res = permutation_test(lambda A, b: cv_r2(make_method("ridge"), A, b, OuterCV()), X, y, n_perm=19)
        self.assertEqual(len(res["null"]), 19)
        self.assertAlmostEqual(res["p_value"], 0.05)            # nothing beats the real signal

    def test_selection_metrics(self):
        truth = np.array([1, 1, 0, 0, 0], bool)
        m = selection_metrics(np.array([1, 0, 1, 0, 0], bool), truth)
        self.assertEqual((m["n_selected"], m["tpr"], m["fdr"]), (2, 0.5, 0.5))

    def test_cv_predictions_match_cv_r2(self):
        from hdsim.evaluate import cv_predictions, r2
        d = draw(Scenario(n=30, p=10, n_test=50), 0)
        outer = OuterCV(n_repeats=2)
        preds = cv_predictions(make_method("ridge"), d.X, d.y, outer)
        self.assertEqual(len(preds), 2)
        self.assertAlmostEqual(np.mean([r2(d.y, p) for p in preds]), cv_r2(make_method("ridge"), d.X, d.y, outer))


class TestRidge(unittest.TestCase):
    def test_matches_sklearn_ridge_at_chosen_alpha(self):
        from sklearn.linear_model import Ridge
        from hdsim.methods import RidgeKFoldCV
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 15))
        y = X[:, 0] + rng.normal(size=40)
        m = RidgeKFoldCV(seed=1).fit(X, y)
        ref = Ridge(alpha=m.alpha_).fit(X, y)
        np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-8)
        np.testing.assert_allclose(m.predict(X), ref.predict(X), rtol=1e-8)

    def test_does_not_interpolate_noise_at_p_equal_n(self):
        from hdsim.methods import RidgeKFoldCV
        tiny = 0
        for s in range(50):
            rng = np.random.default_rng(s)
            tiny += RidgeKFoldCV(seed=s).fit(rng.normal(size=(19, 20)), rng.normal(size=19)).alpha_ < 0.01
        self.assertLessEqual(tiny, 1)


class TestTheory(unittest.TestCase):
    def test_min_norm_ols_matches_asymptotic_r2(self):
        from hdsim.evaluate import r2
        from hdsim.theory import best_overparameterized_gamma, min_norm_test_r2
        n, snr = 40, 5.0
        self.assertAlmostEqual(best_overparameterized_gamma(snr), 1.809, places=3)
        for p in (12, 72):          # one point on each side of the p = n spike
            sims = [r2(d.y_test, make_method("min_norm_ols").fit(d.X, d.y).predict(d.X_test))
                    for d in (draw(Scenario(n=n, p=p, rho=0.0, signal="dense", snr=snr, n_test=5000), s)
                              for s in range(20))]
            self.assertAlmostEqual(np.mean(sims), float(min_norm_test_r2(p / n, snr)), delta=0.08, msg=p)


class TestExperiments(unittest.TestCase):
    def test_one_task_per_experiment(self):
        for name, make in EXPERIMENTS.items():
            exp = quick_version(make(), max_cells=1, reps=1, n_test=300)
            rows = run_task(exp, 0, 0)
            n_expected = len(exp.methods) + (1 if exp.mode == "optimism" else 0)
            self.assertEqual(len(rows), n_expected, msg=name)
            for row in rows:
                self.assertTrue(set(row) <= set(COLUMNS), msg=set(row) - set(COLUMNS))
                self.assertTrue(np.isfinite(row["true_r2"]), msg=(name, row["method"]))
            if exp.mode == "optimism":
                self.assertEqual({r["validation"] for r in rows}, {"nested", "naive"})

    def test_sizes(self):
        self.assertEqual(len(EXPERIMENTS["methods"]().cells), 144)
        self.assertEqual(len(EXPERIMENTS["optimism"]().cells), 18)
        stress = EXPERIMENTS["stress"]().cells
        self.assertEqual(len(stress), 10)
        self.assertEqual((stress[0].n, stress[0].p, stress[1].tails), (20, 50, "lognormal"))   # old cells keep their index
        self.assertEqual((stress[5].n, stress[5].p, stress[9].snr), (50, 100, 0.5))


if __name__ == "__main__":
    unittest.main()
