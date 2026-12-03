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
    build_face_rig,
    plan_poses,
    render_talking_face,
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
        self.assertAlmostEqual(video.duration_seconds, 1.4)

    def test_long_speech_is_cut_to_the_maximum_duration(self) -> None:
        video = render_talking_face(
            _png(_face_image()),
            self._wav(3.0),
            face_analyzer_loader=lambda: _FakeAnalyzer(_landmarks((150, 170))),
            fps=10,
            max_duration_seconds=1.0,
        )
        assert video is not None
        self.assertAlmostEqual(video.duration_seconds, 1.4)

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
