import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "app"))
from logic import StableAlert, count_eggs, tray_status  # noqa: E402


class TestCount(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(count_eggs([0.9, 0.5, 0.25, 0.1], 0.25), 3)
        self.assertEqual(count_eggs([], 0.25), 0)
        self.assertEqual(count_eggs([0.1, 0.2], 0.5), 0)


class TestStatus(unittest.TestCase):
    def test_du_thieu(self):
        self.assertEqual(tray_status(30, 30), ("ĐỦ", 0))
        self.assertEqual(tray_status(32, 30), ("ĐỦ", 0))
        self.assertEqual(tray_status(27, 30), ("THIẾU", 3))
        self.assertEqual(tray_status(0, 5), ("THIẾU", 5))


class TestStableAlert(unittest.TestCase):
    def test_first_state_needs_n_frames(self):
        a = StableAlert(3)
        self.assertIsNone(a.update("THIẾU"))
        self.assertIsNone(a.update("THIẾU"))
        self.assertEqual(a.update("THIẾU"), "THIẾU")

    def test_flicker_does_not_change(self):
        a = StableAlert(3)
        for _ in range(3):
            a.update("ĐỦ")
        for s in ["THIẾU", "ĐỦ", "THIẾU", "THIẾU", "ĐỦ"]:
            self.assertEqual(a.update(s), "ĐỦ")

    def test_change_after_n_consecutive(self):
        a = StableAlert(3)
        for _ in range(3):
            a.update("ĐỦ")
        a.update("THIẾU"); a.update("THIẾU")
        self.assertEqual(a.state, "ĐỦ")
        self.assertEqual(a.update("THIẾU"), "THIẾU")

    def test_interrupted_streak_resets(self):
        a = StableAlert(3)
        for _ in range(3):
            a.update("ĐỦ")
        a.update("THIẾU"); a.update("THIẾU"); a.update("ĐỦ"); a.update("THIẾU"); a.update("THIẾU")
        self.assertEqual(a.state, "ĐỦ")

    def test_default_n_is_5_and_invalid(self):
        self.assertEqual(StableAlert().n_frames, 5)
        with self.assertRaises(ValueError):
            StableAlert(0)


if __name__ == "__main__":
    unittest.main()
