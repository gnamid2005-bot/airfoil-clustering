"""Small checks of the research calculations and the saved results they produced."""
import csv
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gabriel_pinned_registration as gabriel

SAVED = ROOT / "outputs/gabriel_globalmean_field_pca_gmm"


def load_script(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreprocessingTest(unittest.TestCase):
    def test_resampling_pins_trailing_and_leading_edges(self):
        angle = np.linspace(0, 2 * np.pi, 401)[:-1]
        ellipse = np.column_stack([(1 + np.cos(angle)) / 2, 0.1 * np.sin(angle)])
        contour, leading_index = gabriel.resample_pinned(ellipse, 200)
        self.assertEqual(contour.shape, (200, 2))
        np.testing.assert_allclose(contour[0], ellipse[0], atol=1e-12)
        np.testing.assert_allclose(contour[100], ellipse[leading_index], atol=1e-12)
        self.assertGreater(contour[1:100, 1].min(), 0)
        self.assertLess(contour[101:, 1].max(), 0)


class DeformationMetricsTest(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-0.05, 1.05, 30)
        self.y = np.linspace(-0.35, 0.35, 30)

    def metrics(self, coefficients):
        return gabriel.diagnostic_grid(coefficients, self.x, self.y, rk_steps=5, resolution=41)

    def test_zero_field_has_no_deformation(self):
        result = self.metrics(np.zeros((30, 30, 2)))
        self.assertEqual(result["physical_dirichlet_integral"], 0)
        self.assertEqual(result["velocity_mean_magnitude"], 0)
        self.assertAlmostEqual(result["jacobian_minimum"], 1, places=10)

    def test_energy_is_quadratic_and_magnitude_is_linear(self):
        field = np.random.default_rng(0).normal(scale=1e-3, size=(30, 30, 2))
        one, two = self.metrics(field), self.metrics(2 * field)
        self.assertGreater(one["physical_dirichlet_integral"], 0)
        self.assertAlmostEqual(two["physical_dirichlet_integral"] / one["physical_dirichlet_integral"], 4, places=10)
        self.assertAlmostEqual(two["velocity_mean_magnitude"] / one["velocity_mean_magnitude"], 2, places=10)

    def test_bspline_reproduces_a_linear_field_away_from_the_boundary(self):
        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        coefficients = torch.from_numpy(np.stack([0.3 * xx - 0.2 * yy, 0.1 * yy], axis=2))
        points = torch.tensor([[0.2, -0.1], [0.5, 0.0], [0.8, 0.15]], dtype=torch.float64)
        actual = gabriel.velocity(points, coefficients, torch.from_numpy(self.x), torch.from_numpy(self.y))
        expected = torch.stack([0.3 * points[:, 0] - 0.2 * points[:, 1], 0.1 * points[:, 1]], dim=1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)


class ModelSelectionTest(unittest.TestCase):
    def test_bic_and_icl_match_their_definitions(self):
        script = load_script("scripts/03_registration_pca_gmm/run_gabriel_globalmean_field_pca_gmm.py")
        rng = np.random.default_rng(1)
        train = np.vstack([rng.normal(-1, 1, (80, 2)), rng.normal(1, 1, (80, 2))])
        row = script.fit_cell(train, train[:20], q=2, k=2)
        model = GaussianMixture(
            n_components=2, covariance_type="full", n_init=script.N_INIT, reg_covar=script.REG_COVAR,
            max_iter=script.MAX_ITER, tol=script.TOL, init_params="kmeans", random_state=script.SEED,
        ).fit(train)
        posterior = model.predict_proba(train)
        entropy = -np.sum(posterior * np.log(np.clip(posterior, np.finfo(float).tiny, 1)))
        parameters = 1 + 2 * 2 + 2 * 3  # weights, means, and full covariances
        bic = -2 * model.score_samples(train).sum() + parameters * np.log(len(train))
        self.assertGreater(entropy, 0)
        self.assertAlmostEqual(row["BIC"], bic, places=6)
        self.assertAlmostEqual(row["ICL"], bic + 2 * entropy, places=6)


class SavedResultsTest(unittest.TestCase):
    def test_coefficient_matrix_and_split_sizes(self):
        with np.load(SAVED / "coefficients/registration_coefficients.npz", allow_pickle=False) as saved:
            self.assertEqual(saved["X_field"].shape, (1651, 1800))
            self.assertNotIn("fx79w660a.dat", saved["filenames"].astype(str))
        with np.load(SAVED / "pca/pca_q100.npz", allow_pickle=False) as saved:
            train = set(saved["train_target_indices"].tolist())
            heldout = set(saved["heldout_target_indices"].tolist())
        self.assertEqual((len(train), len(heldout)), (1322, 329))
        self.assertFalse(train & heldout)

    def test_documented_q_selection_rules_match_the_saved_grid(self):
        with (SAVED / "gmm/preferred_k_by_q.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))

        def leftmost(k, above=0):
            return min(int(r["q"]) for r in rows if int(r["q"]) > above
                       and k in (int(r["preferred_k_bic"]), int(r["preferred_k_icl"])))

        self.assertEqual([leftmost(k) for k in range(2, 8)], [1, 89, 5, 3, 2, 5])
        self.assertEqual([leftmost(k, above=10) for k in range(8, 12)], [27, 14, 17, 15])


if __name__ == "__main__":
    unittest.main()
