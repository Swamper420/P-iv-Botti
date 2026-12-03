from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
import unittest
from typing import Any

import numpy as np
from PIL import Image

from bot.commands.naama_logic import (
    _axis_from_face,
    _axis_from_keypoints,
    _assign_keypoints,
    _detect_faces,
    _fit_midline,
    _Instance,
    compose_naama_image,
)


def _png_bytes_from_rgb(array: np.ndarray) -> bytes:
    output = BytesIO()
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(output, format="PNG")
    return output.getvalue()


class _MaskWrapper:
    def __init__(self, value: np.ndarray) -> None:
        self._value = value

    def cpu(self) -> "_MaskWrapper":
        return self

    def numpy(self) -> np.ndarray:
        return self._value


class _DummyResult:
    def __init__(
        self,
        masks: list[np.ndarray],
        classes: list[float],
        keypoints: np.ndarray | None = None,
    ) -> None:
        if masks:
            self.masks = type("_DummyMasks", (), {"data": type("_DummyMasksData", (), {"cpu": lambda self: type("_DummyMasksCPU", (), {"numpy": lambda self: np.array([m.numpy() for m in self_outer._masks_wrapper])})()})()})()
            self._masks_wrapper = [_MaskWrapper(mask) for mask in masks]
            self_outer = self
        else:
            self.masks = None
            
        self.boxes = type(
            "_DummyBoxes",
            (),
            {
                "cls": type("_DummyCls", (), {"cpu": lambda self: type("_DummyClsCPU", (), {"numpy": lambda self: np.array(classes, dtype=np.float32)})()})()
            },
        )()
        
        if keypoints is not None:
            self.keypoints = type(
                "_DummyKeypoints", (), {"data": type("_DummyKptsData", (), {"cpu": lambda self: type("_DummyKptsCPU", (), {"numpy": lambda self: np.asarray(keypoints, dtype=np.float32)})()})()}
            )()
        else:
            self.keypoints = None


class _DummyModel:
    def __init__(
        self,
        masks: list[np.ndarray] | None = None,
        classes: list[float] | None = None,
        keypoints: np.ndarray | None = None,
    ) -> None:
        self._masks = masks
        self._classes = classes
        self._keypoints = keypoints

    def predict(self, **kwargs: object) -> list[_DummyResult]:
        task = str(kwargs.get("task", "segment"))
        if task == "pose":
            return [_DummyResult([], [], keypoints=self._keypoints)]
        return [_DummyResult(self._masks or [], self._classes or [])]


class NaamaLogicTests(unittest.TestCase):
    def test_compose_naama_image_mirrors_person(self) -> None:
        source = np.zeros((80, 80, 3), dtype=np.uint8)
        source[..., 0] = np.arange(80) * 3
        source_bytes = _png_bytes_from_rgb(source)
        
        mask = np.zeros((80, 80), dtype=np.float32)
        mask[10:70, 20:60] = 1.0  # person mask
        
        segment_model = _DummyModel([mask], [0.0])
        pose_model = _DummyModel(keypoints=None)

        def model_loader(model_name: str) -> _DummyModel:
            if "pose" in model_name:
                return pose_model
            return segment_model

        output = compose_naama_image(
            source_bytes,
            model_name="yolo26n-seg.pt",
            model_loader=model_loader,
            action="mirror",
            side="auto",
        )

        self.assertIsNotNone(output)
        with Image.open(BytesIO(output or b"")) as image:
            self.assertEqual(image.size, (80, 80))
            output_rgb = np.asarray(image.convert("RGB"))
            self.assertFalse(np.array_equal(output_rgb, source))
            # The box is mirrored around its middle (x = 40)
            row = output_rgb[40, :, 0].astype(int)
            np.testing.assert_allclose(row[25:40], row[41:56][::-1], atol=2)

    def test_compose_naama_image_sticker(self) -> None:
        source = np.full((100, 100, 3), 30, dtype=np.uint8)
        source_bytes = _png_bytes_from_rgb(source)
        
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[20:80, 20:80] = 1.0  # person mask
        
        segment_model = _DummyModel([mask], [0.0])
        pose_model = _DummyModel(keypoints=None)

        def model_loader(model_name: str) -> _DummyModel:
            return pose_model if "pose" in model_name else segment_model

        output = compose_naama_image(
            source_bytes,
            model_name="yolo26n-seg.pt",
            model_loader=model_loader,
            action="sticker",
            side="auto",
        )

        self.assertIsNotNone(output)
        with Image.open(BytesIO(output or b"")) as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertLessEqual(image.width, 512)
            self.assertLessEqual(image.height, 512)

    def test_compose_naama_image_side_left(self) -> None:
        source = np.full((80, 80, 3), 30, dtype=np.uint8)
        source_bytes = _png_bytes_from_rgb(source)
        mask = np.zeros((80, 80), dtype=np.float32)
        mask[10:70, 20:60] = 1.0
        segment_model = _DummyModel([mask], [0.0])
        pose_model = _DummyModel(keypoints=None)

        def model_loader(model_name: str) -> _DummyModel:
            return pose_model if "pose" in model_name else segment_model

        output = compose_naama_image(
            source_bytes,
            model_name="yolo26n-seg.pt",
            model_loader=model_loader,
            action="mirror",
            side="left",
        )

        self.assertIsNotNone(output)

    def test_compose_naama_image_side_up(self) -> None:
        source = np.full((80, 80, 3), 30, dtype=np.uint8)
        source_bytes = _png_bytes_from_rgb(source)
        mask = np.zeros((80, 80), dtype=np.float32)
        mask[10:70, 20:60] = 1.0
        segment_model = _DummyModel([mask], [0.0])
        pose_model = _DummyModel(keypoints=None)

        def model_loader(model_name: str) -> _DummyModel:
            return pose_model if "pose" in model_name else segment_model

        output = compose_naama_image(
            source_bytes,
            model_name="yolo26n-seg.pt",
            model_loader=model_loader,
            action="mirror",
            side="up",
        )

        self.assertIsNotNone(output)

    def test_compose_naama_image_side_down(self) -> None:
        source = np.full((80, 80, 3), 30, dtype=np.uint8)
        source_bytes = _png_bytes_from_rgb(source)
        mask = np.zeros((80, 80), dtype=np.float32)
        mask[10:70, 20:60] = 1.0
        segment_model = _DummyModel([mask], [0.0])
        pose_model = _DummyModel(keypoints=None)

        def model_loader(model_name: str) -> _DummyModel:
            return pose_model if "pose" in model_name else segment_model

        output = compose_naama_image(
            source_bytes,
            model_name="yolo26n-seg.pt",
            model_loader=model_loader,
            action="mirror",
            side="down",
        )

        self.assertIsNotNone(output)


def _rotation(yaw: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Head turn (yaw) followed by an in-image clockwise turn (roll), in degrees."""
    y, r = np.radians(yaw), np.radians(roll)
    turn = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    tilt = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return tilt @ turn


def _synthetic_landmarks(
    center: tuple[float, float], *, yaw: float = 0.0, roll: float = 0.0
) -> np.ndarray:
    """Left-right symmetric 68-point face; x right, y down, z away from the viewer."""
    points = np.zeros((68, 3))

    def pair(left: int, right: int, x: float, y: float, z: float) -> None:
        points[left], points[right] = (-x, y, z), (x, y, z)

    for i in range(8):
        pair(i, 16 - i, 35 - i * 4, i * 7.0, 40 - i * 3)
    for i in range(5):
        pair(17 + i, 26 - i, 28 - i * 5, -8, 8)
    for left, right, x in ((36, 45, 24), (37, 44, 20), (38, 43, 15), (39, 42, 9), (40, 47, 15), (41, 46, 20)):
        pair(left, right, x, 2, 10)
    pair(31, 35, 7, 24, 2)
    pair(32, 34, 4, 25, 1)
    for left, right, x in ((48, 54, 14), (49, 53, 9), (50, 52, 4), (58, 56, 4), (59, 55, 9), (60, 64, 12), (61, 63, 5), (67, 65, 5)):
        pair(left, right, x, 38, 4)
    for index, y, z in (
        (27, 0, 4), (28, 6, 1), (29, 12, -3), (30, 18, -8), (33, 25, 0),
        (51, 35, 0), (62, 38, 1), (66, 39, 1), (57, 42, 1), (8, 56, 6),
    ):
        points[index] = (0, y, z)
    points = points @ _rotation(yaw, roll).T
    points[:, 0] += center[0]
    points[:, 1] += center[1]
    return points


class _FakeFaceAnalyzer:
    def __init__(self, *faces: np.ndarray) -> None:
        self._faces = faces

    def get(self, image: np.ndarray) -> list[SimpleNamespace]:
        return [SimpleNamespace(landmark_3d_68=f, det_score=0.9) for f in self._faces]


class NaamaAxisTests(unittest.TestCase):
    def test_axis_follows_tilted_face(self) -> None:
        for roll in (-75, -30, 0, 30, 75, 150):
            with self.subTest(roll=roll):
                axis = _axis_from_face(_synthetic_landmarks((200, 200), roll=roll))
                assert axis is not None
                expected = _rotation(roll=roll)[:2, 1]
                np.testing.assert_allclose(axis.down, expected, atol=1e-6)
                self.assertAlmostEqual(axis.yaw_degrees, 0.0, places=4)
                self.assertAlmostEqual(axis.shift, 0.0, places=4)

    def test_turned_face_keeps_visible_side_and_curves_midline(self) -> None:
        for yaw in (-45, 45):
            with self.subTest(yaw=yaw):
                landmarks = _synthetic_landmarks((200, 200), yaw=yaw)
                axis = _axis_from_face(landmarks)
                assert axis is not None
                self.assertAlmostEqual(axis.yaw_degrees, 45.0, places=4)
                # The nose points away from the half that is better visible
                nose_offset = landmarks[30, 0] - landmarks[27, 0]
                self.assertEqual(axis.visible_side, -np.sign(nose_offset))
                nose_s, nose_d = axis.to_axis(*landmarks[30, :2])
                self.assertAlmostEqual(axis.midline_at(nose_s), nose_d, delta=2.0)

    def test_turned_face_gets_frontal_proportions(self) -> None:
        landmarks = _synthetic_landmarks((200, 200), yaw=45)
        axis = _axis_from_face(landmarks)
        assert axis is not None
        side = axis.visible_side
        outer_eye = landmarks[45 if side == 1 else 36]
        s, d = axis.to_axis(*outer_eye[:2])
        source = axis.source_distance(np.array([s]), np.array([24.0]), side)[0]
        self.assertAlmostEqual(source, side * (d - axis.midline_at(s)), delta=1.0)

    def test_hidden_half_of_near_profile_folds_across_visible_head(self) -> None:
        mask = np.ones((400, 400), dtype=bool)
        axis = _axis_from_face(_synthetic_landmarks((200, 200), yaw=60))
        assert axis is not None
        _fit_midline(axis, mask, -axis.visible_side)
        self.assertGreater(axis.visible_side * axis.midline_at(0.0), 10.0)
        self.assertEqual(axis.width_maps, {})

    def test_keypoint_axis_uses_eye_line_and_handles_back_view(self) -> None:
        keypoints = np.zeros((17, 3))
        keypoints[1] = (120, 100, 0.9)  # left eye (image right)
        keypoints[2] = (80, 100, 0.9)
        axis = _axis_from_keypoints(keypoints)
        assert axis is not None
        np.testing.assert_allclose(axis.down, (0, 1), atol=1e-6)

        # From behind the sides swap; shoulders tell which way is down
        keypoints[[1, 2], 2] = 0
        keypoints[3], keypoints[4] = (80, 100, 0.9), (120, 100, 0.9)
        keypoints[5], keypoints[6] = (50, 180, 0.9), (150, 180, 0.9)
        axis = _axis_from_keypoints(keypoints)
        assert axis is not None
        np.testing.assert_allclose(axis.down, (0, 1), atol=1e-6)

    def test_keypoints_are_matched_by_position_not_index(self) -> None:
        left, right = np.zeros((50, 100), bool), np.zeros((50, 100), bool)
        left[:, :50], right[:, 50:] = True, True
        instances = [
            _Instance(0, left, 2500, (0, 0, 50, 50)),
            _Instance(0, right, 2500, (50, 0, 100, 50)),
        ]
        people = np.zeros((2, 17, 3), dtype=np.float32)
        people[0] = (75, 25, 0.9)
        people[1] = (25, 25, 0.9)
        _assign_keypoints(instances, [_DummyResult([], [], keypoints=people)])
        assert instances[0].keypoints is not None and instances[1].keypoints is not None
        self.assertEqual(instances[0].keypoints[0, 0], 25)
        self.assertEqual(instances[1].keypoints[0, 0], 75)

    def test_landmarks_from_turned_copies_map_back(self) -> None:
        image = np.zeros((60, 100, 3), dtype=np.uint8)
        image[20, 70] = 255

        class _BrightSpotAnalyzer:
            def get(self, turned: np.ndarray) -> list[SimpleNamespace]:
                y, x = np.argwhere(turned[..., 0] == 255)[0]
                landmarks = np.tile([float(x), float(y), 0.0], (68, 1))
                return [SimpleNamespace(landmark_3d_68=landmarks, det_score=0.9)]

        for turns in range(4):
            for padding in (0.0, 0.25):
                with self.subTest(turns=turns, padding=padding):
                    faces = _detect_faces(
                        _BrightSpotAnalyzer(), image, quarter_turns=turns, padding=padding
                    )
                    np.testing.assert_allclose(faces[0].landmarks[0, :2], (70, 20))


class NaamaFaceMirrorTests(unittest.TestCase):
    def test_tilted_face_is_symmetric_about_its_own_axis(self) -> None:
        size, center = 301, (150.0, 150.0)
        ys, xs = np.mgrid[0:size, 0:size]
        source = np.stack([xs * 0.8, ys * 0.8, (xs + ys) * 0.4], axis=2)
        mask = ((xs - 150) ** 2 + (ys - 150) ** 2 < 110**2).astype(np.float32)
        landmarks = _synthetic_landmarks(center, roll=30)
        segment, pose = _DummyModel([mask], [0.0]), _DummyModel()

        for side in ("auto", "left", "right"):
            with self.subTest(side=side):
                output = compose_naama_image(
                    _png_bytes_from_rgb(source),
                    model_name="yolo26n-seg.pt",
                    model_loader=lambda name: pose if "pose" in name else segment,
                    face_analyzer_loader=lambda: _FakeFaceAnalyzer(landmarks),
                    side=side,
                )
                result = np.asarray(Image.open(BytesIO(output or b""))).astype(int)
                axis = _axis_from_face(landmarks)
                assert axis is not None
                for s, d in ((0, 20), (30, 40), (-40, 30), (50, 10)):
                    a = np.round(axis.origin + s * axis.down + d * axis.right).astype(int)
                    b = np.round(axis.origin + s * axis.down - d * axis.right).astype(int)
                    difference = np.abs(result[a[1], a[0]] - result[b[1], b[0]])
                    self.assertLessEqual(difference.max(), 4)

    def test_face_detector_failure_falls_back_to_pose(self) -> None:
        mask = np.zeros((80, 80), dtype=np.float32)
        mask[10:70, 20:60] = 1.0
        segment, pose = _DummyModel([mask], [0.0]), _DummyModel()

        def broken_loader() -> None:
            raise RuntimeError("no model")

        with self.assertLogs("bot.commands.naama_logic", level="ERROR"):
            output = compose_naama_image(
                _png_bytes_from_rgb(np.full((80, 80, 3), 30)),
                model_name="yolo26n-seg.pt",
                model_loader=lambda name: pose if "pose" in name else segment,
                face_analyzer_loader=broken_loader,
            )
        self.assertIsNotNone(output)

    def test_returns_none_when_nothing_is_found(self) -> None:
        empty = _DummyModel()
        self.assertIsNone(
            compose_naama_image(
                _png_bytes_from_rgb(np.full((40, 60, 3), 30)),
                model_name="yolo26n-seg.pt",
                model_loader=lambda name: empty,
            )
        )


if __name__ == "__main__":
    unittest.main()
