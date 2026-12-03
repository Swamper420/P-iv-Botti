from __future__ import annotations

import math
import shutil
import subprocess
import unittest
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image

from bot.commands.message_utils import REPLY_TO_IMAGE
from bot.commands.puhekuva import _extract_request
from bot.commands.puhekuva_logic import (
    FaceAnimator,
    FramePose,
    SpeechTrack,
    analyze_speech,
    build_body_rig,
    build_face_rig,
    find_body_keypoints,
    plan_poses,
    render_talking_face,
    speech_cues,
)

_SR = 16_000
_FPS = 25


def _landmarks(center: tuple[float, float], scale: float = 2.0, roll: float = 0.0) -> np.ndarray:
    """Symmetric upright 68-point face (nasion at the origin, chin 56 units below)."""
    points = np.zeros((68, 3))

    def pair(left: int, right: int, x: float, y: float) -> None:
        points[left, :2], points[right, :2] = (-x, y), (x, y)

    for i in range(8):
        pair(i, 16 - i, 35 - i * 4, i * 7.0)
    for i in range(5):
        pair(17 + i, 26 - i, 28 - i * 5, -8)
    for left, right, x, y in (
        (36, 45, 24, 2), (37, 44, 20, 0), (38, 43, 15, 0),
        (39, 42, 9, 2), (40, 47, 15, 4), (41, 46, 20, 4),
    ):
        pair(left, right, x, y)
    pair(31, 35, 7, 24)
    pair(32, 34, 4, 25)
    for left, right, x, y in (
        (48, 54, 14, 38), (49, 53, 9, 36), (50, 52, 4, 35), (58, 56, 4, 41),
        (59, 55, 9, 40), (60, 64, 12, 38), (61, 63, 5, 38), (67, 65, 5, 38),
    ):
        pair(left, right, x, y)
    for index, y in ((27, 0), (28, 6), (29, 12), (30, 18), (33, 25), (51, 35),
                     (62, 38), (66, 38), (57, 42), (8, 56)):
        points[index, :2] = (0, y)
    angle = math.radians(roll)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    points[:, :2] = points[:, :2] @ rotation.T * scale + np.array(center)
    return points


def _face_image(size: int = 300) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    image = np.stack([120 + xs * 0.3, 140 + ys * 0.2, 160 - xs * 0.1], axis=2)
    face = ((xs - 150) / 80) ** 2 + ((ys - 170) / 100) ** 2 < 1
    image[face] = (210, 170, 150)
    lips = (np.abs(ys - 246) < 4) & (np.abs(xs - 150) < 28)
    image[lips] = (170, 80, 80)
    return image.astype(np.uint8)


def _png(image: np.ndarray) -> bytes:
    out = BytesIO()
    Image.fromarray(image).save(out, format="PNG")
    return out.getvalue()


class _FakeAnalyzer:
    def __init__(self, *faces: np.ndarray) -> None:
        self.faces = faces

    def get(self, image: np.ndarray) -> list[SimpleNamespace]:
        return [SimpleNamespace(landmark_3d_68=f, det_score=0.9) for f in self.faces]


def _tone(freqs: tuple[float, ...], seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * _SR)) / _SR
    return sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs) * 0.5


class SpeechAnalysisTests(unittest.TestCase):
    def test_silence_keeps_the_mouth_closed(self) -> None:
        track = analyze_speech(np.zeros(_SR), _SR, _FPS)
        self.assertEqual(len(track.openness), _FPS)
        self.assertEqual(float(track.openness.max()), 0.0)
        self.assertEqual(float(track.rounding.max()), 0.0)

    def test_mouth_opens_on_syllables_and_closes_between(self) -> None:
        syllable = _tone((220.0, 660.0), 0.4)
        audio = np.concatenate([syllable, np.zeros(int(0.4 * _SR)), syllable])
        track = analyze_speech(audio, _SR, _FPS)
        self.assertEqual(len(track.openness), 30)
        self.assertGreater(track.openness[5:9].mean(), 0.6)
        self.assertLess(track.openness[16], 0.15)
        self.assertGreater(track.openness[25:29].mean(), 0.6)
        self.assertGreater(track.emphasis[:6].max(), 0.5)

    def test_dark_vowels_round_and_bright_vowels_spread_the_lips(self) -> None:
        audio = np.concatenate([_tone((250.0, 600.0), 0.6), _tone((2400.0, 3000.0), 0.6)])
        track = analyze_speech(audio, _SR, _FPS)
        self.assertGreater(track.rounding[5:12].mean(), 0.2)
        self.assertLess(track.rounding[20:27].mean(), -0.2)


class PosePlanTests(unittest.TestCase):
    def test_poses_follow_the_track_and_close_after_it(self) -> None:
        openness = np.concatenate([np.ones(10), np.zeros(5)])
        zeros = np.zeros(15)
        track = SpeechTrack(openness, zeros, zeros, 0.6)
        poses = plan_poses(track, face_length=100.0, fps=_FPS, tail_seconds=0.4)
        self.assertEqual(len(poses), 25)
        self.assertGreater(poses[8].jaw, 10.0)
        self.assertGreater(poses[8].lip_lift, 1.0)
        self.assertLess(poses[-1].jaw, 0.5)
        # The same seed gives the same video
        again = plan_poses(track, face_length=100.0, fps=_FPS, tail_seconds=0.4)
        self.assertEqual([p.key() for p in poses], [p.key() for p in again])

    def test_eyes_blink_and_head_sways_while_silent(self) -> None:
        zeros = np.zeros(6 * _FPS)
        poses = plan_poses(SpeechTrack(zeros, zeros, zeros, 6.0), 100.0, _FPS, seed=3)
        self.assertEqual(max(p.blink for p in poses), 1.0)
        self.assertGreater(max(abs(p.angle) for p in poses), 0.0)
        self.assertEqual(max(p.jaw for p in poses), 0.0)

    def test_mouth_scale_sizes_the_jaw(self) -> None:
        ones = np.ones(10)
        track = SpeechTrack(ones, np.zeros(10), np.zeros(10), 0.4)
        normal = plan_poses(track, 100.0, _FPS, tail_seconds=0)
        double = plan_poses(track, 100.0, _FPS, mouth_scale=2.0, tail_seconds=0)
        self.assertAlmostEqual(double[5].jaw, 2 * normal[5].jaw)


class FaceRigTests(unittest.TestCase):
    def test_rig_follows_the_face_axis(self) -> None:
        image = _face_image()
        for roll in (0.0, 90.0, -30.0):
            with self.subTest(roll=roll):
                rig = build_face_rig(_landmarks((150, 170), roll=roll), image)
                assert rig is not None
                expected = (-math.sin(math.radians(roll)), math.cos(math.radians(roll)))
                np.testing.assert_allclose(rig.down, expected, atol=1e-9)
                self.assertAlmostEqual(rig.length, 112.0)
                self.assertAlmostEqual(rig.mouth_half_width, 28.0)
                self.assertGreater(rig.chin_below_seam, 30.0)

    def test_degenerate_landmarks_have_no_rig(self) -> None:
        self.assertIsNone(build_face_rig(np.zeros((68, 3)), _face_image()))

    def test_teeth_are_darker_in_darker_photos(self) -> None:
        landmarks = _landmarks((150, 170))
        bright = build_face_rig(landmarks, _face_image())
        dark = build_face_rig(landmarks, (_face_image() * 0.3).astype(np.uint8))
        assert bright is not None and dark is not None
        self.assertLess(dark.teeth_rgb.sum(), bright.teeth_rgb.sum())


class FaceAnimatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = _face_image()

    def test_rest_pose_leaves_the_photo_untouched(self) -> None:
        rig = build_face_rig(_landmarks((150, 170)), self.image)
        assert rig is not None
        frame = FaceAnimator(self.image, rig).render(FramePose())
        np.testing.assert_array_equal(frame, self.image)

    def test_open_jaw_shows_a_mouth_along_the_face_axis(self) -> None:
        for roll in (0.0, 90.0):
            with self.subTest(roll=roll):
                rig = build_face_rig(_landmarks((150, 170), roll=roll), self.image)
                assert rig is not None
                frame = FaceAnimator(self.image, rig).render(FramePose(jaw=20.0, lip_lift=3.0))
                # Middle of the opened gap, half way between the lips
                x, y = np.round(rig.origin + rig.down * 10.0).astype(int)
                gap_color = frame[y, x].astype(int)
                self.assertLess(gap_color.sum(), self.image[y, x].astype(int).sum() - 100)
                # Far away from the face nothing moves
                np.testing.assert_array_equal(frame[:10, :10], self.image[:10, :10])
                # Pixels beside the mouth, on the line of the lips, keep their skin
                bx, by = np.round(rig.origin + rig.right * 55.0).astype(int)
                np.testing.assert_allclose(frame[by, bx], self.image[by, bx], atol=12)

    def test_chin_moves_down_with_the_jaw(self) -> None:
        image = self.image.copy()
        image[280:284, 140:160] = (0, 0, 255)  # a mark just below the chin
        rig = build_face_rig(_landmarks((150, 170)), image)
        assert rig is not None
        frame = FaceAnimator(image, rig).render(FramePose(jaw=12.0))
        blue_rows = np.nonzero(np.all(frame[:, 150] == (0, 0, 255), axis=1))[0]
        self.assertGreater(blue_rows.mean(), 284)

    def test_blink_covers_the_eye_with_the_lid(self) -> None:
        image = self.image.copy()
        image[171:177, 112:122] = (20, 60, 200)  # iris of the image-left eye, below its lid
        rig = build_face_rig(_landmarks((150, 170)), image)
        assert rig is not None
        animator = FaceAnimator(image, rig)
        iris = np.all(image == (20, 60, 200), axis=2).sum()
        open_iris = np.all(animator.render(FramePose(blink=0.0)) == (20, 60, 200), axis=2).sum()
        closed = animator.render(FramePose(blink=1.0))
        self.assertEqual(open_iris, iris)
        self.assertLess(np.all(closed == (20, 60, 200), axis=2).sum(), iris * 0.3)


class _FakeKeypoints:
    def __init__(self, people: np.ndarray) -> None:
        self._people = people

    def cpu(self) -> "_FakeKeypoints":
        return self

    def numpy(self) -> np.ndarray:
        return self._people


class _FakePoseModel:
    def __init__(self, *people: np.ndarray) -> None:
        self.people = np.array(people)

    def predict(self, **kwargs: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(keypoints=SimpleNamespace(data=_FakeKeypoints(self.people)))]


def _skeleton(nose: tuple[float, float], shoulder_y: float, half_width: float) -> np.ndarray:
    person = np.zeros((17, 3))
    person[0:3] = (*nose, 0.9)
    person[1, 0] -= 10
    person[2, 0] += 10
    person[5] = (nose[0] + half_width, shoulder_y, 0.9)  # subject's left: image right
    person[6] = (nose[0] - half_width, shoulder_y, 0.9)
    person[11] = (nose[0] + 30, shoulder_y + 150, 0.9)
    person[12] = (nose[0] - 30, shoulder_y + 150, 0.9)
    return person


def _full_skeleton(
    nose: tuple[float, float], shoulder_y: float, half_width: float
) -> np.ndarray:
    """Full 17-keypoint front-facing COCO skeleton with arms and legs."""
    person = _skeleton(nose, shoulder_y, half_width)
    # Subject-left arm (image-right): shoulder 5 -> elbow 7 -> wrist 9
    person[7] = (nose[0] + half_width + 15, shoulder_y + 70, 0.9)
    person[9] = (nose[0] + half_width + 20, shoulder_y + 140, 0.9)
    # Subject-right arm (image-left): shoulder 6 -> elbow 8 -> wrist 10
    person[8] = (nose[0] - half_width - 15, shoulder_y + 70, 0.9)
    person[10] = (nose[0] - half_width - 20, shoulder_y + 140, 0.9)
    # Subject-left leg (image-right): hip 11 -> knee 13 -> ankle 15
    person[13] = (nose[0] + 35, shoulder_y + 250, 0.9)
    person[15] = (nose[0] + 35, shoulder_y + 350, 0.9)
    # Subject-right leg (image-left): hip 12 -> knee 14 -> ankle 16
    person[14] = (nose[0] - 35, shoulder_y + 250, 0.9)
    person[16] = (nose[0] - 35, shoulder_y + 350, 0.9)
    return person


class BodyMotionTests(unittest.TestCase):
    def test_speech_cues(self) -> None:
        self.assertEqual(speech_cues("Mitä kuuluu?"), (True, False))
        self.assertEqual(speech_cues('Onko näin?" '), (True, False))
        self.assertEqual(speech_cues("Hei! Moi."), (False, True))
        self.assertEqual(speech_cues("Kysyisinkö? En."), (False, False))

    def test_breath_is_drawn_before_each_phrase(self) -> None:
        openness = np.concatenate([np.zeros(10), np.ones(15), np.zeros(15), np.ones(15)])
        zeros = np.zeros(len(openness))
        poses = plan_poses(SpeechTrack(openness, zeros, zeros, 2.2), 100.0, _FPS, seed=1)
        breath = np.array([p.breath for p in poses])
        # Lungs fill up to the first word, empty while speaking, refill in the pause
        self.assertGreater(breath[10], breath[0] + 0.5)
        self.assertGreater(breath[10], breath[24])
        self.assertGreater(breath[40], breath[30] + 0.3)

    def test_question_ends_in_a_shrug_and_a_tilt(self) -> None:
        openness = np.concatenate([np.ones(20), np.zeros(2)])
        zeros = np.zeros(len(openness))
        track = SpeechTrack(openness, zeros, zeros, 0.88)
        plain = plan_poses(track, 100.0, _FPS, seed=2)
        asked = plan_poses(track, 100.0, _FPS, question=True, seed=2)
        self.assertGreater(len(asked), len(plain))
        end = [p for p in asked[20:]]
        self.assertEqual(max(p.shrug_left for p in end), 1.0)
        self.assertEqual(max(p.shrug_right for p in end), 1.0)
        self.assertLess(asked[-1].shrug_left, 0.1)
        tilt = max(abs(a.angle - b.angle) for a, b in zip(asked[20:], plain[20:]))
        self.assertGreater(math.degrees(tilt), 2.5)

    def test_body_scale_zero_keeps_the_body_still_and_the_face_unchanged(self) -> None:
        rng = np.random.default_rng(0)
        track = SpeechTrack(rng.uniform(0, 1, 50), rng.uniform(-1, 1, 50), rng.uniform(0, 1, 50), 2.0)
        still = plan_poses(track, 100.0, _FPS, body_scale=0.0, seed=5)
        moving = plan_poses(track, 100.0, _FPS, seed=5)
        self.assertFalse(any(p.moves_body for p in still))
        self.assertTrue(any(p.moves_body for p in moving))
        for a, b in zip(still, moving):
            self.assertEqual((a.jaw, a.blink, a.angle, a.brow), (b.jaw, b.blink, b.angle, b.brow))

    def test_body_is_estimated_below_the_face(self) -> None:
        rig = build_face_rig(_landmarks((150, 170), roll=90.0), _face_image())
        assert rig is not None
        body = build_body_rig(rig)
        self.assertFalse(body.from_pose)
        np.testing.assert_allclose(body.down, rig.down, atol=1e-9)
        self.assertGreater(float((body.neck - rig.chin) @ rig.down), 0.0)
        self.assertAlmostEqual(body.width, 2.6 * rig.length)

    def test_body_follows_the_matching_skeleton(self) -> None:
        image = _face_image()
        rig = build_face_rig(_landmarks((150, 170)), image)
        assert rig is not None
        stranger = _skeleton((40, 60), 120, 80)
        owner = _skeleton((150, 200), 300, 110)
        keypoints = find_body_keypoints(_FakePoseModel(stranger, owner), image, rig, 0.25)
        assert keypoints is not None
        np.testing.assert_array_equal(keypoints, owner)

        body = build_body_rig(rig, keypoints)
        self.assertTrue(body.from_pose)
        np.testing.assert_allclose(body.neck, (150, 300))
        np.testing.assert_allclose(body.right, (1, 0), atol=1e-9)
        np.testing.assert_allclose(body.shoulders[0], (40, 300))
        np.testing.assert_allclose(body.pivot, (150, 450))
        self.assertAlmostEqual(body.width, 220.0)

    def test_unbelievable_skeletons_are_ignored(self) -> None:
        rig = build_face_rig(_landmarks((150, 170)), _face_image())
        assert rig is not None
        narrow = _skeleton((150, 200), 300, 10)
        unsure = _skeleton((150, 200), 300, 110)
        unsure[5, 2] = 0.1
        above_the_chin = _skeleton((150, 200), 100, 110)
        for keypoints in (narrow, unsure, above_the_chin):
            self.assertFalse(build_body_rig(rig, keypoints).from_pose)
        self.assertIsNone(find_body_keypoints(
            _FakePoseModel(_skeleton((40, 60), 120, 80)), _face_image(), rig, 0.25
        ))

    def test_shrug_lifts_the_shoulder_and_leaves_the_background(self) -> None:
        image = np.zeros((420, 300, 3), dtype=np.uint8)
        image[:300] = _face_image()
        image[300:] = (60, 90, 160)
        image[318:322, 60:80] = (255, 255, 0)  # a mark on the image-left shoulder
        rig = build_face_rig(_landmarks((150, 170)), image)
        assert rig is not None
        body = build_body_rig(rig, _skeleton((150, 200), 320, 85))
        animator = FaceAnimator(image, rig, body)
        np.testing.assert_array_equal(animator.render(FramePose()), image)

        def mark_rows(frame: np.ndarray, column: int) -> float:
            return float(np.nonzero(np.all(frame[:, column] == (255, 255, 0), axis=1))[0].mean())

        shrugged = animator.render(FramePose(shrug_left=1.0))
        self.assertLess(mark_rows(shrugged, 70), 319.5 - 5)
        # The other shoulder's side and far corners stay
        np.testing.assert_array_equal(shrugged[:, 280:], image[:, 280:])
        np.testing.assert_array_equal(shrugged[:20], image[:20])

        breathing = animator.render(FramePose(breath=1.0))
        self.assertLess(mark_rows(breathing, 70), 319.5)

        still = FaceAnimator(image, rig).render(FramePose(shrug_left=1.0, breath=1.0))
        np.testing.assert_array_equal(still, image)

    def test_full_skeleton_extracts_arms_and_legs(self) -> None:
        rig = build_face_rig(_landmarks((150, 170)), _face_image())
        assert rig is not None
        kp = _full_skeleton((150, 200), 300, 90)
        body = build_body_rig(rig, kp)
        self.assertTrue(body.from_pose)
        limbs = {limb.name: limb for limb in body.limbs}
        self.assertEqual(set(limbs), {"arm_left", "arm_right", "leg_left", "leg_right"})
        # Front-facing: image-left arm comes from COCO right arm (6, 8, 10)
        np.testing.assert_allclose(limbs["arm_left"].root, kp[6, :2])
        np.testing.assert_allclose(limbs["arm_left"].mid, kp[8, :2])
        assert limbs["arm_left"].end is not None
        np.testing.assert_allclose(limbs["arm_left"].end, kp[10, :2])
        self.assertFalse(limbs["arm_left"].is_leg)
        self.assertTrue(limbs["leg_right"].is_leg)

        # Low-confidence wrist drops only the forearm segment, keeping the upper arm
        partial = kp.copy()
        partial[10, 2] = 0.05
        partial[13, 2] = 0.05  # missing knee drops the whole right leg
        partial_limbs = {limb.name: limb for limb in build_body_rig(rig, partial).limbs}
        self.assertIn("arm_left", partial_limbs)
        self.assertIsNone(partial_limbs["arm_left"].end)
        self.assertNotIn("leg_right", partial_limbs)

    def test_limb_scale_controls_limb_curves_and_keeps_motion_smooth(self) -> None:
        rng = np.random.default_rng(7)
        track = SpeechTrack(rng.uniform(0, 1, 50), np.zeros(50), rng.uniform(0, 1, 50), 2.0)
        no_limbs = plan_poses(track, 100.0, _FPS, limb_scale=0.0, seed=4)
        self.assertFalse(any(p.moves_limbs for p in no_limbs))
        self.assertTrue(any(p.moves_body for p in no_limbs))

        normal = plan_poses(track, 100.0, _FPS, limb_scale=1.0, exclaim=True, seed=4)
        self.assertTrue(any(p.moves_limbs for p in normal))
        max_arm = max(abs(p.arm_left[0]) + abs(p.arm_left[1]) for p in normal)
        # Noticeable gesture, but controlled (not wild 90+ degree flailing)
        self.assertGreater(math.degrees(max_arm), 5.0)
        self.assertLess(math.degrees(max_arm), 35.0)

    def test_limb_warp_moves_hand_and_foot_without_duplicates_or_head_cloning(self) -> None:
        image = np.zeros((720, 420, 3), dtype=np.uint8)
        image[:300, 60:360] = _face_image()
        image[300:] = (50, 70, 90)
        rig = build_face_rig(_landmarks((210, 170)), image)
        assert rig is not None
        kp = _full_skeleton((210, 200), 300, 85)
        # Paint a bright marker on the image-left wrist (105, 440) and image-right ankle (245, 650)
        wx, wy = int(kp[10, 0]), int(kp[10, 1])
        ax, ay = int(kp[15, 0]), int(kp[15, 1])
        image[wy - 4:wy + 5, wx - 4:wx + 5] = (0, 255, 0)
        image[ay - 4:ay + 5, ax - 4:ax + 5] = (255, 0, 255)
        orig_green_count = int(((image[:, :, 1] > 200) & (image[:, :, 0] < 60)).sum())

        body = build_body_rig(rig, kp)
        animator = FaceAnimator(image, rig, body)
        np.testing.assert_array_equal(animator.render(FramePose()), image)

        # Move image-left arm and image-right leg (even with large angles, gradient clamp keeps it bijective)
        warped = animator.render(
            FramePose(arm_left=(0.25, 0.35), leg_right=(-0.18, -0.25))
        )
        green_mask = (warped[:, :, 1] > 200) & (warped[:, :, 0] < 60)
        magenta_mask = (warped[:, :, 0] > 200) & (warped[:, :, 2] > 200)
        green = np.argwhere(green_mask)
        magenta = np.argwhere(magenta_mask)
        self.assertGreater(len(green), 5)
        self.assertGreater(len(magenta), 5)
        # Both markers moved noticeably away from their rest positions
        self.assertGreater(np.hypot(green[:, 1].mean() - wx, green[:, 0].mean() - wy), 15.0)
        self.assertGreater(np.hypot(magenta[:, 1].mean() - ax, magenta[:, 0].mean() - ay), 10.0)
        # No duplicate hand left behind at the original rest wrist location
        self.assertFalse(bool(green_mask[wy, wx]))
        # Green area is preserved (not duplicated into two hands)
        self.assertLess(len(green), orig_green_count * 1.4)
        # Head/face stays completely untouched (zero duplicate head)
        np.testing.assert_array_equal(warped[120:260, 150:270], image[120:260, 150:270])


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required")
class RenderTalkingFaceTests(unittest.TestCase):
    def _wav(self, seconds: float) -> bytes:
        audio = np.concatenate([_tone((220.0, 660.0), seconds / 2), np.zeros(int(_SR * seconds / 2))])
        pcm = (audio * 32767).astype("<i2").tobytes()
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(_SR), "-ac", "1",
             "-i", "pipe:0", "-f", "wav", "pipe:1"],
            input=pcm, capture_output=True, check=True,
        )
        return result.stdout

    def test_renders_a_lip_synced_mp4(self) -> None:
        image = np.zeros((301, 321, 3), dtype=np.uint8)
        image[:300, :300] = _face_image()
        video = render_talking_face(
            _png(image),
            self._wav(1.0),
            face_analyzer_loader=lambda: _FakeAnalyzer(_landmarks((150, 170))),
            fps=_FPS,
            max_output_dimension=400,
        )
        assert video is not None
        self.assertEqual(video.data[4:8], b"ftyp")
        self.assertEqual((video.width, video.height), (320, 300))
        # 0.36 s breath before the speech, 1 s of speech, 0.4 s to close the mouth
        self.assertAlmostEqual(video.duration_seconds, 1.76)

    def test_renders_mp4_with_full_skeleton_limbs(self) -> None:
        image = np.zeros((700, 400, 3), dtype=np.uint8)
        image[:300, 50:350] = _face_image()
        image[300:] = (60, 80, 100)
        video = render_talking_face(
            _png(image),
            self._wav(0.6),
            face_analyzer_loader=lambda: _FakeAnalyzer(_landmarks((200, 170))),
            pose_model_loader=lambda: _FakePoseModel(_full_skeleton((200, 200), 300, 80)),
            text="Apua!",
            fps=12,
            max_output_dimension=720,
        )
        assert video is not None
        self.assertEqual(video.data[4:8], b"ftyp")

    def test_long_speech_is_cut_to_the_maximum_duration(self) -> None:
        video = render_talking_face(
            _png(_face_image()),
            self._wav(3.0),
            face_analyzer_loader=lambda: _FakeAnalyzer(_landmarks((150, 170))),
            fps=10,
            max_duration_seconds=1.0,
            body_scale=0.0,
        )
        assert video is not None
        # A still body needs no breath before the speech
        self.assertAlmostEqual(video.duration_seconds, 1.4)

    def test_failing_pose_model_falls_back_to_the_face(self) -> None:
        def broken_pose_model() -> object:
            raise RuntimeError("no torch here")

        with self.assertLogs("bot.commands.puhekuva_logic", level="ERROR"):
            video = render_talking_face(
                _png(_face_image()),
                self._wav(0.5),
                face_analyzer_loader=lambda: _FakeAnalyzer(_landmarks((150, 170))),
                pose_model_loader=broken_pose_model,
                text="Mitä?",
                fps=10,
            )
        assert video is not None
        self.assertEqual(video.data[4:8], b"ftyp")

    def test_no_face_or_no_image_gives_nothing(self) -> None:
        wav = self._wav(0.5)
        self.assertIsNone(render_talking_face(
            _png(_face_image()), wav, face_analyzer_loader=lambda: _FakeAnalyzer()
        ))
        self.assertIsNone(render_talking_face(
            b"not an image", wav,
            face_analyzer_loader=lambda: _FakeAnalyzer(_landmarks((150, 170))),
        ))


class PuhekuvaRequestTests(unittest.TestCase):
    def test_caption_on_a_photo(self) -> None:
        photo = SimpleNamespace(file_id="big")
        message = SimpleNamespace(
            photo=[SimpleNamespace(file_id="small"), photo], caption="Matti puhuu: Hei!",
        )
        self.assertEqual(_extract_request(message), (photo, "Matti puhuu: Hei!"))

    def test_reply_to_a_photo_or_an_image_file(self) -> None:
        photo = SimpleNamespace(file_id="p")
        document = SimpleNamespace(file_id="d", mime_type="image/jpeg")
        for target, picture in (
            (SimpleNamespace(photo=[photo]), photo),
            (SimpleNamespace(photo=None, document=document), document),
        ):
            message = SimpleNamespace(text="puhuu: Moi", reply_to_message=target)
            self.assertEqual(_extract_request(message), (picture, "puhuu: Moi"))
            self.assertTrue(REPLY_TO_IMAGE.filter(message))

    def test_other_messages_are_not_requests(self) -> None:
        text_reply = SimpleNamespace(
            text="puhuu: Moi", reply_to_message=SimpleNamespace(text="hei")
        )
        pdf_reply = SimpleNamespace(
            text="puhuu: Moi",
            reply_to_message=SimpleNamespace(
                document=SimpleNamespace(file_id="x", mime_type="application/pdf")
            ),
        )
        plain_photo = SimpleNamespace(photo=[SimpleNamespace(file_id="p")], caption="kiva kuva")
        for message in (text_reply, pdf_reply, plain_photo, SimpleNamespace(text="puhuu: Moi")):
            self.assertIsNone(_extract_request(message))
        self.assertFalse(REPLY_TO_IMAGE.filter(text_reply))
        self.assertFalse(REPLY_TO_IMAGE.filter(SimpleNamespace(reply_to_message=None)))


if __name__ == "__main__":
    unittest.main()
