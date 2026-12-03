from __future__ import annotations

import math
import unittest

from bot.rendering import Card, Theme
from bot.rendering.animator import _prepare_performance
from bot.rendering.waifu_actor import POSES, WaifuActor, plan_walk
from bot.rendering.waifu_rig import SHIN, THIGH, RigPose, draw_rig, solve_leg

HEIGHT = 270


def _actor(x: float = 700.0, **kwargs: object) -> WaifuActor:
    return WaifuActor(x, height=HEIGHT, bottom_y=613, **kwargs)


class WaifuActorTests(unittest.TestCase):
    def test_planted_feet_never_slide_and_feet_alternate(self) -> None:
        actor = _actor()
        swings: list[int] = []
        for x in plan_walk(700, 250, height=HEIGHT):
            before = [(f.x, f.swing) for f in actor.feet]
            actor.step(x=x, facing="left", pose="walk")
            for idx, ((old_x, old_swing), foot) in enumerate(zip(before, actor.feet)):
                if old_swing is None and foot.swing is None:
                    self.assertEqual(old_x, foot.x)
                elif old_swing is None:
                    swings.append(idx)
        self.assertGreaterEqual(len(swings), 5)
        self.assertTrue(all(a != b for a, b in zip(swings, swings[1:])), swings)

    def test_settles_with_both_feet_under_her_after_walking(self) -> None:
        actor = _actor()
        for x in plan_walk(700, 400) + [400.0] * 36:
            actor.step(x=x, facing="left", pose="idle")
        self.assertTrue(all(f.swing is None and abs(f.x - 400) < 14 for f in actor.feet))
        self.assertFalse(abs(actor.rig.lean) > 3)

    def test_walk_plan_is_smooth_and_exact(self) -> None:
        for target in (690.0, 560.0, 120.0):
            path = [700.0, *plan_walk(700, target)]
            steps = [abs(b - a) for a, b in zip(path, path[1:])]
            self.assertEqual(path[-1], target)
            self.assertLess(max(steps), 17.0)
            self.assertLess(steps[0], max(steps))
            self.assertLess(steps[-1], max(steps))

    def test_alive_while_standing_still(self) -> None:
        actor = _actor()
        rigs = [actor.step(x=700, facing="left", pose="idle", look_at=(100, 100)) for _ in range(24 * 6)]
        self.assertLess(min(r.eyes for r in rigs), 0.2, "blinks")
        self.assertGreater(max(r.breath for r in rigs) - min(r.breath for r in rigs), 0.8, "breathes")
        self.assertLess(rigs[-1].look_x, -0.8, "eyes follow the cursor to her front")

    def test_speech_moves_mouth_and_hop_leaves_ground(self) -> None:
        actor = _actor()
        rigs = [actor.step(x=700, facing="left", pose="happy", speech="Valmis!") for _ in range(30)]
        self.assertGreater(max(r.mouth for r in rigs), 0.4)
        self.assertEqual(rigs[-1].mouth, 0.0)
        self.assertGreater(max(min(r.far_foot.lift, r.near_foot.lift) for r in rigs), 12)
        self.assertEqual(min(rigs[-1].far_foot.lift, rigs[-1].near_foot.lift), 0)

    def test_leg_ik_keeps_bone_lengths_and_bends_knee_forward(self) -> None:
        hip = (80.0, 176.0)
        for ankle in ((80.0, 300.0), (50.0, 295.0), (112.0, 290.0), (80.0, 400.0)):
            knee, reached = solve_leg(hip, ankle)
            self.assertAlmostEqual(math.dist(hip, knee), THIGH, places=3)
            self.assertAlmostEqual(math.dist(knee, reached), SHIN, places=3)
            mid_x = (hip[0] + reached[0]) / 2
            self.assertLessEqual(knee[0], mid_x + 1e-6)

    def test_every_pose_draws_in_both_directions(self) -> None:
        for pose in POSES:
            for facing in ("left", "right"):
                actor = _actor(pose=pose, facing=facing)
                img, (ax, ay) = draw_rig(actor.rig, 160)
                self.assertIsNotNone(img.getchannel("A").getbbox(), pose)
                self.assertTrue(0 < ax < img.width and 0 < ay <= img.height)
        self.assertNotEqual(draw_rig(RigPose(eyes=0), 160)[0].tobytes(), draw_rig(RigPose(), 160)[0].tobytes())

    def test_storyboard_never_teleports_her(self) -> None:
        card = Card(title="Mumble").add_text("\n".join(str(i) for i in range(40)))
        _r, scene, kfs, _p = _prepare_performance(card, Theme(), smooth_video=True, desktop_state=None)
        xs = [k.waifu_x if k.waifu_x is not None else scene.waifu_anchor_x for k in kfs]
        self.assertGreater(xs[0], scene.screen_w, "walks in from outside on a fresh desktop")
        self.assertLess(max(abs(b - a) for a, b in zip(xs, xs[1:])), 18)


if __name__ == "__main__":
    unittest.main()
