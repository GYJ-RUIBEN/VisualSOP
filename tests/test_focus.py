"""专项回归，确保统计不把重复帧当成有效检出。"""
import unittest
from tools.verify_focus import longest
from tools.project import load_config


class FocusTests(unittest.TestCase):
    def test_longest(self):
        # 连续失败是最长的一段，成功帧会打断计数。
        self.assertEqual(longest([True, True, False, True, True, True]), 3)
        self.assertEqual(longest([False, False]), 0)
        self.assertEqual(longest([]), 0)

    def test_limits(self):
        # 专项配置不得覆盖资源保护和数据加载限制。
        base, focus = load_config("Train"), load_config("Focus")
        self.assertIn(focus["batch"], (1, 2, 4, 8))
        self.assertFalse(base["cache"])
        self.assertEqual(base["workers"], 0)
        for key in ("minimum_free_ram_mib", "minimum_running_ram_mib",
                    "minimum_running_vram_mib", "maximum_gpu_temperature_c", "workers", "cache"):
            self.assertNotIn(key, focus)
            self.assertIn(key, base)
