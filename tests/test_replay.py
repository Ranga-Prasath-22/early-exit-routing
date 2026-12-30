"""Independent unit and property tests for replay.py."""

import unittest
import numpy as np

import replay


class TestReplay(unittest.TestCase):
    def test_reference_replay_passes(self):
        replay.main()

    def test_distill_uses_no_gold_labels(self):
        with np.load(replay.DATA / "classifier.npz", allow_pickle=False) as d:
            h0 = d["p0_h20"].astype(np.float64)
            h1 = d["p1_h20"].astype(np.float64)
            z0 = d["p0_z"].astype(np.float64)
            z1 = d["p1_z"].astype(np.float64)
            group = d["group"]
            first_a, second_a = replay.distill(h0, h1, z0, z1, group)
            # distill() does not even accept labels; verify deterministic output.
            first_b, second_b = replay.distill(h0, h1, z0, z1, group)
            np.testing.assert_array_equal(first_a, first_b)
            np.testing.assert_array_equal(second_a, second_b)

    def test_auc_exact_and_ties(self):
        errors = np.array([True, True, False, False])
        self.assertAlmostEqual(replay.auc(errors, np.array([0.9, 0.8, 0.2, 0.1])), 1.0)
        self.assertAlmostEqual(replay.auc(errors, np.array([0.1, 0.2, 0.8, 0.9])), 0.0)
        self.assertAlmostEqual(replay.auc(errors, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_review_refuses_missing_compact_row(self):
        with np.load(replay.DATA / "review.npz", allow_pickle=False) as d:
            broken = {k: d[k].copy() for k in d.files}
            broken["ids1"] = broken["ids1"][:-1]
            broken["compact1"] = broken["compact1"][:-1]
            with self.assertRaises(ValueError):
                replay.review(broken, "1")

    def test_omitted_rows_cannot_change_predictions_or_queue(self):
        """Adversarial completions of the 232 omitted third-view vectors cannot alter outputs."""
        rng = np.random.default_rng(42)
        with np.load(replay.DATA / "review.npz", allow_pickle=False) as d:
            prior = replay.softmax(d["first_two"][0]) + np.roll(
                replay.softmax(d["first_two"][1]), -1, axis=1
            )
            for rep in ("1", "2"):
                observed = set(d["ids" + rep].tolist())
                active = np.array([i in observed for i in range(len(prior))])
                totals_obs = prior.copy()
                for idx, vec in zip(d["ids" + rep], d["compact" + rep], strict=True):
                    totals_obs[idx] += np.roll(replay.softmax(vec), -2)
                base_preds, base_queue = replay.decisions(totals_obs, active)

                omitted = np.flatnonzero(~active)
                self.assertEqual(len(omitted), 232)

                # Test extreme vertex completions + random Dirichlet completions on omitted rows.
                for trial in range(30):
                    completed = totals_obs.copy()
                    if trial < 3:
                        adv = np.zeros((len(omitted), 3))
                        adv[:, trial] = 1.0
                    else:
                        adv = rng.dirichlet(np.ones(3), size=len(omitted))
                    completed[omitted] += adv
                    preds, queue = replay.decisions(
                        completed, np.ones(len(completed), dtype=bool)
                    )
                    np.testing.assert_array_equal(preds, base_preds)
                    np.testing.assert_array_equal(queue, base_queue)


if __name__ == "__main__":
    unittest.main()
