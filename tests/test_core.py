"""test_core.py｜用已知坐标和隔离 SQLite 验证算法、状态机、归档及异常。"""
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools.project import CLASSES, ROOT, configure_process, load_config

configure_process()
from src.database import Database, Evidence
from src.inspection import PositionTrigger, StateMachine, expected_displacement, fit_dpi
from src.ui import deployment_approved
from src.vision import Observation, blue_corners, green_position, make_plane, mouse_inside, screen_corners


class Algorithms(unittest.TestCase):
    def setUp(self):
        self.config = load_config("Inspection")
        self.station = load_config("Station")

    def test_dim_screen_markers_and_purple_background(self):
        """暗屏四角、低饱和指针和无亮度反差的紫色干扰。"""
        hsv = np.full((720, 1280, 3), (0, 0, 45), dtype=np.uint8)
        points = [(547, 39), (1166, 125), (1058, 459), (538, 328)]
        colors = [(141, 88, 96), (144, 147, 135), (145, 76, 111), (130, 80, 92)]
        for point, color in zip(points, colors):
            cv2.circle(hsv, point, 3, color, -1)
        hsv[80:120, 100:140] = (0, 0, 90)
        cv2.circle(hsv, (120, 100), 4, (146, 100, 91), -1)
        cv2.circle(hsv, (870, 339), 3, (62, 112, 141), -1)
        screen = screen_corners(hsv, self.station)
        np.testing.assert_allclose(screen, points)
        self.assertEqual(green_position(hsv, screen, self.station), (870., 339.))
        cv2.circle(hsv, points[0], 5, (0, 0, 45), -1)
        self.assertIsNone(screen_corners(hsv, self.station))

    def test_blue_screen_and_pointer_and_edge(self):
        image = np.zeros((500, 800, 3), np.uint8)
        cv2.rectangle(image, (24, 220), (354, 465), (255, 0, 0), 8)
        for point in [(420, 50), (750, 50), (750, 250), (420, 250)]:
            cv2.circle(image, point, 6, (255, 0, 255), -1)
        cv2.circle(image, (495, 115), 8, (0, 255, 0), -1)
        cv2.circle(image, (130, 350), 8, (0, 255, 0), -1)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        blue = blue_corners(hsv, self.station)
        self.assertIsNotNone(blue)
        self.assertTrue(mouse_inside((28., 236., 102., 301.), blue, 0) is False)
        self.assertTrue(mouse_inside((36., 236., 102., 301.), blue, 2))
        screen = screen_corners(hsv, self.station)
        self.assertEqual(green_position(hsv, screen, self.station), (495.0, 115.0))
        plane = make_plane(screen, 1920, 1080, 24)
        np.testing.assert_allclose(plane.to_plane((420, 50)), [24, 24], atol=.001)
        image[210:234, 100:166] = 0
        self.assertIsNone(blue_corners(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), self.station))

    def test_perspective_projection_and_invalid(self):
        corners = np.array([[60, 80], [390, 102], [369, 300], [100, 275]], np.float32)
        plane = make_plane(corners, 300, 220)
        np.testing.assert_allclose(plane.to_plane(corners[2]), [300, 220], atol=.001)
        with self.assertRaises(ValueError):
            plane.to_plane((float("nan"), 80))

    def test_dpi_800_1600_and_invalid(self):
        for dpi, expected in [(800, "PASS"), (1600, "NG")]:
            points = [(x, expected_displacement(x, dpi, 1)) for x in [0, 5.2, 10.3, 15.1, 20.1]]
            fit = fit_dpi(points, self.config)
            self.assertAlmostEqual(fit.dpi, dpi)
            self.assertEqual(fit.result, expected)
        with self.assertRaises(ValueError):
            fit_dpi([(0, 0), (5, 20)], self.config)
        with self.assertRaises(ValueError):
            fit_dpi([(x, 0) for x in [0, 5, 10, 15, 20]], self.config)

    def test_position_trigger_once_and_overspeed(self):
        trigger = PositionTrigger(self.config, 50, 100, 0)
        self.assertIsNone(trigger.update(55.2, 250, .1))
        self.assertEqual(trigger.update(55.4, 260, .2).index, 1)
        self.assertIsNone(trigger.update(55.6, 265, .3))
        with self.assertRaisesRegex(ValueError, "采样点跳过"):
            trigger.update(65, 450, .4)

    def test_reverse_frame_gap(self):
        for x, timestamp, reason in [(46, .1, "反向"), (55, .7, "中断")]:
            trigger = PositionTrigger(self.config, 50, 100, 0)
            with self.assertRaisesRegex(ValueError, reason):
                trigger.update(x, 100, timestamp)


class SOPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".cache")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.database = Database(self.root / "inspect.db")
        self.evidence = Evidence(self.database, self.root)
        self.config = load_config("Inspection")
        self.station = load_config("Station")
        self.machine = StateMachine(self.config, self.station, self.evidence, "test", "test")
        self.clock = 0
        self.image = np.zeros((330, 680, 3), np.uint8)
        self.observation = Observation(
            0, self.image, self.image.copy(),
            np.array([[20, 70], [320, 70], [320, 290], [20, 290]], np.float32),
            np.array([[350, 30], [650, 30], [650, 200], [350, 200]], np.float32),
            (367., 100.), None, False, None, (328., 130.), (330., 190.), None, None, True,
        )

    def feed(self, count=1, **updates):
        for _ in range(count):
            self.clock += .12
            self.machine.process(replace(self.observation, time=self.clock, **updates))

    def cursor(self, delta):
        return (367 + delta * 300 / (self.station["screen_width_px"] - 48), 100.)

    def prepare(self):
        self.feed(6)
        self.assertEqual(self.machine.step, 1)
        self.feed(6, mouse=(60., 135.), mouse_visible=True)
        self.assertEqual(self.machine.step, 2)
        # 插接先于 S02 确认时拒绝跳过工序。
        self.feed(6, mouse=(60., 135.), mouse_visible=True, free=None, inserted=(326., 130.))
        self.assertEqual(self.machine.step, 2)
        self.feed(6, mouse=(60., 135.), mouse_visible=True)
        self.assertEqual(self.machine.step, 3)
        self.feed(6, mouse=(60., 135.), mouse_visible=True, free=None, inserted=(460., 180.))
        self.assertEqual(self.machine.step, 3)
        self.feed(12, mouse=(60., 135.), mouse_visible=True, free=None, inserted=(328., 130.))
        self.assertEqual(self.machine.step, 5)

    def motion(self, dpi):
        for delta in (5.3, 10.3, 15.3, 20.3):
            self.feed(2, mouse=(60. + delta, 135.), mouse_visible=True, free=None, inserted=(328., 130.),
                      cursor=self.cursor(expected_displacement(delta, dpi, 1)))

    def test_preview_calibration_and_placement_without_product(self):
        self.machine = StateMachine(self.config, self.station, None, "pilot", "test")
        self.feed(6, blue=None, screen=None)
        self.assertIn("蓝框四边", self.machine.message)
        self.assertIn("品红", self.machine.message)
        self.feed(6, mouse_visible=True)
        self.assertEqual(self.machine.step, 0)
        self.feed(6)
        self.assertEqual(self.machine.step, 1)
        self.feed(6, mouse=(60., 135.), mouse_visible=True)
        self.assertEqual(self.machine.completed, {0, 1})
        self.assertIsNone(self.machine.product)
        self.assertIsNone(self.machine.inspection)
        self.feed(1, blue=None)
        self.assertEqual(self.machine.completed, {0})
        self.machine.command("calibrate")
        self.assertEqual(self.machine.step, 0)

    def test_outside_mouse_and_duplicate_laptop(self):
        from src.detector import Detection
        from src.vision import outside_station, select_laptop

        mouse = Detection("mouse", (1, 10, 70, 55), .8)
        self.assertTrue(outside_station(mouse, self.observation.blue, 3))
        touching = replace(mouse, box=(1, 10, 70, 69))
        self.assertFalse(outside_station(touching, self.observation.blue, 3))
        self.feed(6, mouse_visible=True, mouse_outside=True)
        self.assertEqual(self.machine.step, 1)
        wide = Detection("laptop", (200, 0, 680, 320), .57)
        tight = Detection("laptop", (310, 5, 675, 320), .32)
        self.assertEqual(select_laptop([wide, tight, mouse], self.observation.screen, .6), [tight, mouse])
        self.assertEqual(select_laptop([wide, tight], None, .6), [wide, tight])

    def test_inserted_candidate_requires_nearby_laptop(self):
        from src.detector import Detection
        from src.vision import station_candidates

        shirt = Detection("receiver_inserted", (880, 318, 1021, 458), .33)
        laptop = Detection("laptop", (0, 155, 385, 692), .64)
        receiver = Detection("receiver_inserted", (380, 400, 398, 420), .56)
        self.assertEqual(station_candidates([shirt], 32), [])
        self.assertEqual(station_candidates([shirt, laptop, receiver], 32), [laptop, receiver])

    def test_two_products_and_history(self):
        self.prepare()
        self.motion(800)
        self.assertEqual(self.machine.result, "PASS")
        self.assertAlmostEqual(self.machine.fit["dpi"], 800, places=2)
        self.assertEqual(self.database.stats(), {"PASS": 1})
        self.feed(11, usb_port=None)
        self.assertEqual(self.machine.step, 8)
        self.feed(11)
        self.assertEqual(self.machine.step, 1)
        captures = [row for row in self.database.history(1) if row["capture_point"] and row["capture_point"].startswith("P")]
        self.assertEqual([row["capture_point"] for row in captures], [f"P{i:02d}" for i in range(5)])
        self.assertTrue(all((self.root / row["original_image_path"]).is_file() for row in captures))
        self.feed(6, mouse=(60., 135.), mouse_visible=True)
        self.assertEqual(self.machine.product, 2)

    def test_1600_ng_and_retry_keeps_id(self):
        self.prepare()
        self.motion(1600)
        self.assertEqual(self.machine.result, "NG")
        self.machine.command("retry")
        self.feed(6, mouse=(60., 135.), mouse_visible=True)
        self.assertEqual(self.machine.product, 1)
        self.assertEqual(self.machine.inspection, 2)
        self.assertEqual(self.database.stats(), {})
        recovered = StateMachine(self.config, self.station, self.evidence, "test", "test")
        self.assertEqual((recovered.product, recovered.inspection), (1, 2))
        self.assertTrue(recovered.pause)

    def test_no_response_review_then_ng(self):
        self.prepare()
        for attempt in (0, 1):
            self.machine.retries = attempt
            self.feed(2, mouse=(63., 135.), mouse_visible=True, free=None, inserted=(328., 130.))
            self.feed(20, mouse=(63., 135.), mouse_visible=True, free=None, inserted=(328., 130.))
            self.assertEqual(self.machine.result, "REVIEW" if attempt == 0 else "NG")
            if attempt == 0:
                self.machine.command("retry")
                self.prepare_again()

    def prepare_again(self):
        self.feed(12, mouse=(60., 135.), mouse_visible=True)
        self.feed(12, mouse=(60., 135.), mouse_visible=True, free=None, inserted=(328., 130.))
        self.assertEqual(self.machine.step, 5)

    def test_lost_or_external_pointer_goes_to_review(self):
        self.prepare()
        self.feed(1, mouse=(60., 135.), mouse_visible=True, free=None, inserted=(328., 130.), cursor=(370., 100.))
        self.assertEqual(self.machine.result, "REVIEW")

    def test_border_causes_review(self):
        self.prepare()
        self.feed(1, mouse=(60., 135.), mouse_visible=True, free=None, inserted=(328., 130.), cursor=(650., 100.))
        self.assertEqual(self.machine.result, "REVIEW")

    def test_recalibration_preserves_locked_result(self):
        self.prepare()
        self.motion(800)
        self.assertEqual(self.machine.result, "PASS")
        self.machine.command("calibrate")
        self.assertEqual(self.machine.step, 0)
        self.feed(16)
        self.assertEqual(self.machine.step, 1)
        self.assertEqual(self.database.stats(), {"PASS": 1})

    def test_deployment_gate(self):
        weight = self.root / "candidate.pt"
        weight.write_bytes(b"fixture")
        digest = hashlib.sha256(weight.read_bytes()).hexdigest()
        self.assertFalse(deployment_approved(weight, digest))
        approval = weight.with_suffix(".qualification.json")
        record = {"sha256": digest, "site_accepted": False,
                  "test_instances": {name: 1 for name in CLASSES}}
        approval.write_text(json.dumps(record), encoding="utf-8")
        self.assertTrue(deployment_approved(weight, digest, commissioning=True))
        self.assertFalse(deployment_approved(weight, digest))
        record["site_accepted"] = True
        record["test_instances"]["receiver_inserted"] = 0
        approval.write_text(json.dumps(record), encoding="utf-8")
        self.assertFalse(deployment_approved(weight, digest, commissioning=True))
        record["test_instances"]["receiver_inserted"] = 3
        approval.write_text(json.dumps(record), encoding="utf-8")
        self.assertTrue(deployment_approved(weight, digest))
        self.assertFalse(deployment_approved(weight, "wrong_digest"))

    def test_archive_failure_never_counts_pass(self):
        self.prepare()
        original = self.evidence.archive

        def fail_archive(*args, **kwargs):
            if kwargs.get("final"):
                raise OSError("simulated disk failure")
            return original(*args, **kwargs)

        with patch.object(self.evidence, "archive", side_effect=fail_archive):
            self.motion(800)
        self.assertEqual(self.machine.step, 7)
        self.assertEqual(self.database.stats(), {})
        self.assertTrue(self.machine.storage_error)
        self.machine.command("resume")
        self.feed(1, mouse=(80.3, 135.), mouse_visible=True, free=None, inserted=(328., 130.))
        self.assertEqual(self.database.stats(), {"PASS": 1})


class DetectionConfig(unittest.TestCase):
    """守住检测入口的类别覆盖和阈值契约。"""

    def test_one_five_class_model_per_camera_session(self):
        """每帧只做一次全图检测，蓝框缺失时仍画出接收器和鼠标。"""
        from src.detector import Detector
        from src.vision import gather

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        config = load_config("Camera")
        with patch("src.detector.active_weight"), patch("src.detector.load_yolo26s") as load:
            net = load.return_value
            net.names = dict(enumerate(CLASSES))
            boxes = net.predict.return_value[0].boxes.data[:, :6]
            boxes.cpu.return_value.tolist.return_value = [
                [10, 100, 100, 200, .85, 1], [600, 100, 630, 130, .62, 2]
            ]
            detector = Detector(config)
            for timestamp in range(3):
                found = detector.detect(frame, False, timestamp)
            load.assert_called_once()
            self.assertEqual(net.predict.call_count, 3)
        observation = gather(frame, found, 1., load_config("Station"))
        self.assertIsNone(observation.blue)
        self.assertTrue(observation.mouse_visible)
        self.assertTrue(observation.annotated[200, 10].any())
        self.assertTrue(observation.annotated[130, 600].any())
        self.assertFalse(frame.any())

    def test_other_weights_cannot_override_active_model(self):
        from src.detector import active_weight

        with self.assertRaises(ValueError):
            active_weight(requested="weights/yolo26m.pt")
        with self.assertRaises(ValueError):
            active_weight({"weight": "weights/preview_v1.pt"})
        self.assertNotIn("detectors", load_config("Preview"))

    def test_station_threshold_validation(self):
        from src.ui import validate_station

        camera, station = load_config("Camera"), load_config("Station")
        validate_station(camera, station)
        self.assertTrue(0 < camera["iou"] <= 1)
        with self.assertRaises(ValueError):
            validate_station({**camera, "iou": 1.5}, station)
