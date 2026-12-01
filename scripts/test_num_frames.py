"""秒数 → フレーム数(17n+5、5〜15 秒)の変換の検査。重みは読まない。
15 秒は 360 フレームだが 17n+5 に切り上げると 362(15.083 秒)になり、diffusers の上限検査に落ちていた(2026-12-01)。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import runner as r


class NumFrames(unittest.TestCase):
    def test_every_second_in_range_is_valid(self):
        for tenths in range(50, 151):
            n = r.seconds_to_num_frames(tenths / 10)
            self.assertEqual(n % 17, 5, tenths)
            self.assertLessEqual(n, int(r.MAX_SECONDS * r.FPS), tenths)
            self.assertGreaterEqual(n, int(r.MIN_SECONDS * r.FPS) - 1, tenths)

    def test_fifteen_seconds_rounds_down_to_the_largest_valid_count(self):
        self.assertEqual(r.MAX_NUM_FRAMES, 345)
        self.assertEqual(r.seconds_to_num_frames(15), 345)
        self.assertEqual(r.seconds_to_num_frames(14.4), 345)
        self.assertEqual(r.seconds_to_num_frames(30), 345)          # 上限で止める
        self.assertEqual(r.seconds_to_num_frames(5), 124)
        self.assertEqual(r.seconds_to_num_frames(10), 243)

    def test_clamp_num_frames(self):
        self.assertEqual(r.clamp_num_frames(360), 345)
        self.assertEqual(r.clamp_num_frames(345), 345)
        self.assertEqual(r.clamp_num_frames(346), 345)
        self.assertEqual(r.clamp_num_frames(120), 124)


if __name__ == "__main__":
    unittest.main()
