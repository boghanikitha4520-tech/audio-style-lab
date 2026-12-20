import tempfile
from pathlib import Path
import unittest

import audio_style_lab as lab


class AudioLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.root = Path(workspace.name)
        cls.rows = lab.make_dataset(cls.root / "clips")
        cls.train = [r for r in cls.rows if r["split"] == "train"]
        cls.test = [r for r in cls.rows if r["split"] == "test"]
        cls.model = lab.fit(cls.train)
        cls.result = lab.evaluate(cls.train, cls.test, cls.model)

    def test_dataset(self):
        self.assertEqual((len(self.train), len(self.test)), (54, 27))
        self.assertFalse({r["group"] for r in self.train} & {r["group"] for r in self.test})
        self.assertEqual(len(lab.read_wav(self.root / "clips" / self.train[0]["file"])), 16000)

    def test_silent_clip(self):
        with self.assertRaisesRegex(ValueError, "silent"):
            lab.extract([0.0] * lab.RATE)

    def test_rejects_leakage(self):
        with self.assertRaisesRegex(ValueError, "source group"):
            lab.evaluate(self.train, [self.train[0]], self.model)

    def test_evaluation(self):
        matrix, acc, baseline, _, predictions = self.result
        self.assertEqual(len(predictions), 27)
        self.assertEqual(sum(sum(x.values()) for x in matrix.values()), 27)
        self.assertAlmostEqual(baseline, 1/3)
        self.assertGreater(acc, baseline)

    def test_report(self):
        out = self.root / "results"
        lab.write_report(out, self.train, self.test, self.result)
        doc = (out / "report.html").read_text(encoding="utf-8")
        self.assertIn("Confusion matrix", doc)
        self.assertIn("not genres validated on real music", doc)
        self.assertEqual(len((out / "test_predictions.csv").read_text().splitlines()), 28)


if __name__ == "__main__":
    unittest.main()

