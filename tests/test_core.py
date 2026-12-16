"""Run with python -m unittest discover -s tests -v from the repository root."""
import csv
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from example import load_example
from history import POINT_COLUMNS, observations
from inputs import CFG, ROOT, SCHEMA, config, encode_environment, grouped_quality
from metrics import SHARED_YEARS, ensemble, paired_bootstrap, score, summarize
from qdve_net import QDVENet, objective, predict
from rfa import mask_points, replay, sample_rows, windows
from training import optimizer_and_schedule, training_batch, train_step


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.record, cls.images, cls.env, cls.views, _ = load_example()

    def test_protocols(self):
        folder = ROOT / "dataset" / "splits"
        with (folder / "counts.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 7)
        cohort = None
        for row in rows:
            path = folder / row.pop("protocol")
            ids = set()
            for role, count in row.items():
                entries = (path / (role + ".txt")).read_text().splitlines() if int(count) else []
                self.assertEqual(len(entries), int(count))
                self.assertFalse(ids.intersection(entries))
                ids.update(entries)
            self.assertEqual(len(ids), 16126)
            if cohort is not None:
                self.assertEqual(cohort, ids)
            cohort = ids
        self.assertIn(self.record["sample_id"], (folder / "R0/train.txt").read_text().splitlines())

    def test_example(self):
        self.assertEqual(self.images.shape, (1, 2, 224, 392, 3))
        for x, y, right, bottom in CFG["mask_rectangles_xyxy"]:
            self.assertTrue((self.images[:, :, y:bottom, x:right] == CFG["mask_value_rgb"]).all())
        self.assertEqual(self.env.shape, (1, 564))
        self.assertTrue(np.isfinite(self.env).all())
        raw = np.array([list(self.record["environment"].values())])
        self.assertEqual(list(self.record["environment"]), SCHEMA["columns"])
        masked, _ = encode_environment(raw, config("r0_scaler"), quality=False)
        np.testing.assert_array_equal(self.env[:, :284], masked[:, :284])
        self.assertFalse(masked[:, 284:].any())

    def test_quality_and_availability(self):
        raw = np.full((2, 340), np.nan)
        raw[0, SCHEMA["groups"][0]["coverage_indices"][0]] = 0
        q = grouped_quality(raw)
        self.assertEqual(q.shape, (2, 40, 7))
        np.testing.assert_array_equal(q[:, 0, 3], [1, 0])
        _, available = encode_environment(raw, config("r0_scaler"))
        self.assertFalse(available.any())

    def test_routes(self):
        model = QDVENet().eval()
        pixels = torch.from_numpy(self.images).repeat(4, 1, 1, 1, 1)
        env = torch.from_numpy(self.env).repeat(4, 1)
        env[[1, 3], 142:284] = 1
        views = torch.tensor([[1, 1], [0, 1], [0, 0], [0, 0]], dtype=torch.bool)
        with torch.no_grad():
            outputs = model(pixels, env, views)
            p, labels = predict(outputs)
        torch.testing.assert_close(outputs["logits"][1], outputs["image_logits"][1])
        torch.testing.assert_close(outputs["logits"][2], outputs["environment_logits"][2])
        self.assertEqual(labels[-1].item(), -1)
        torch.testing.assert_close(p.sum(1), torch.tensor([1., 1., 1., 0.]))
        none = {k: v[-1:] for k, v in outputs.items()}
        self.assertEqual(objective(none, torch.tensor([4])).item(), 0)

    def test_raw_mask_and_history(self):
        idx = pd.date_range("2024-06-01", periods=721, freq="30s", tz="Asia/Shanghai")
        # Synthetic fixture with a controlled temperature step, separate from the field sample.
        raw = pd.DataFrame(np.tile([20, 20, 60, 60, 450, 450, 5000, 5000, 21, 21],
                                   (len(idx), 1)), index=idx, columns=POINT_COLUMNS, dtype=float)
        raw.loc[idx[240]:, ["air_temp_p1", "air_temp_p2"]] = 23
        end = idx[480]
        masked = mask_points(observations(raw), [end], 120, "point1")
        self.assertTrue(np.isfinite(masked.air_temp_p1.iloc[240]))
        self.assertTrue(np.isnan(masked.air_temp_p1.iloc[480]))
        self.assertFalse(masked.air_temp_p2.isna().any())
        times = [end, idx[-1]]
        normal = replay(raw, times, "GH1", "normal", 120, [end])
        fault = replay(raw, times, "GH1", "both_points", 120, [end])
        self.assertTrue(np.isnan(fault[0, 0]))
        self.assertEqual(fault[1, 0], normal[1, 0])
        k = SCHEMA["columns"].index("air_temp_mean_1d_partial")
        self.assertNotAlmostEqual(fault[1, k], normal[1, k])
        raw.loc[raw.index > end, "air_temp_p1"] = 5
        np.testing.assert_allclose(replay(raw, times, "GH1", "normal", 120, [end])[0],
                                   normal[0], equal_nan=True)

    def test_recovery_windows(self):
        end = pd.Timestamp("2025-06-10 13:00:00+08:00")
        times = [end + pd.Timedelta(hours=i) for i in [0, 1, 24, 25, 168, 169, 720, 721]]
        self.assertEqual(windows(times, [end], 1440).tolist(),
                         ["interruption", "recovery_0_24h", "recovery_0_24h", "recovery_1_7d",
                          "recovery_1_7d", "recovery_7_30d", "recovery_7_30d", "unaffected"])
        self.assertEqual(windows([times[2]], [end, times[3]], 1440)[0], "interruption")

    def test_scoring(self):
        y = score([0, 4, 8], [8, 4, -1])
        self.assertAlmostEqual(y["Coverage"], 2/3)
        self.assertAlmostEqual(y["Accuracy"], 1/3)
        self.assertEqual(y["cFar"], 0)
        self.assertEqual(y["Recall"][8], 0)
        self.assertIsNone(y["Recall"][1])
        self.assertEqual(y["cMAE"], .5)
        self.assertAlmostEqual(score([2], [2], SHARED_YEARS)["macro-F1"], .2)
        self.assertEqual(score([8], [0], SHARED_YEARS)["cMAE"], 1)
        self.assertEqual(summarize([1., 2., 3.]), (2., 1.))
        p = np.zeros((3, 2, 9))
        p[:, 0, 2] = 1
        np.testing.assert_array_equal(ensemble(p), [2, -1])

    def test_paired_bootstrap(self):
        dates = pd.date_range("2024-05-01", periods=14).repeat(2)
        records = pd.DataFrame(dict(sample_id=range(28), shelter=["GH1", "GH2"] * 14,
                                    date=dates, batch_id=range(28), stage=np.arange(28) % 9))
        labels = records.stage.to_numpy()
        reference = labels.copy()
        reference[::3] = -1
        for days in (2, 7):
            delta = paired_bootstrap(records, reference, labels, days)
            reverse = paired_bootstrap(records, labels, reference, days)
            self.assertEqual(delta["dates"], 14)
            self.assertEqual(delta["replicates"], 2000)
            self.assertGreater(delta["gain"], 0)
            np.testing.assert_allclose(delta["interval"], -np.array(reverse["interval"][::-1]))
        small = paired_bootstrap(records.iloc[:12], reference[:12], labels[:12])
        self.assertIsNone(small["interval"])

    def test_optimizer_step(self):
        rng = np.random.default_rng(17)
        raw = np.array([list(self.record["environment"].values())], dtype=np.float32)
        bank = np.tile(raw, (4, 2, 1))
        bank[1:, :, :3] = np.nan
        np.testing.assert_array_equal(sample_rows(bank, rng, enabled=False), bank[0])
        batch = training_batch(torch.tensor(self.images).repeat(2, 1, 1, 1, 1),
                               torch.ones(2, 2, dtype=torch.bool), bank, config("r0_scaler"),
                               rng=rng, generator=torch.Generator().manual_seed(12))
        model = QDVENet()
        opt, _ = optimizer_and_schedule(model)
        before = model.visual[0].weight.detach().clone()
        loss = train_step(model, opt, batch, torch.tensor([4, 4]))
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, model.visual[0].weight))


if __name__ == "__main__":
    unittest.main()
