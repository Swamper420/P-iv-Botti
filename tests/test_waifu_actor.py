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

    def test_acrobatic_moves_rotate_airborne_and_land_cleanly(self) -> None:
        # Backflip: full backward 360° rotation, high airborne arc, clean upright settle
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        bf_rigs = [actor.step(x=700, facing="left", pose="backflip") for _ in range(28)]
        self.assertLessEqual(min(r.body_rot for r in bf_rigs), -300.0)
        self.assertGreater(max(min(r.far_foot.lift, r.near_foot.lift) for r in bf_rigs), 55.0)
        self.assertEqual(bf_rigs[-1].body_rot, 0.0)
        self.assertEqual(min(bf_rigs[-1].far_foot.lift, bf_rigs[-1].near_foot.lift), 0.0)

        # Cartwheel: full forward 360° rotation and clean landing
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        cw_rigs = [actor.step(x=700 - i * 4.0, facing="left", pose="cartwheel") for i in range(22)]
        self.assertGreaterEqual(max(r.body_rot for r in cw_rigs), 300.0)
        self.assertEqual(cw_rigs[-1].body_rot, 0.0)

        # Handstand: inverts to ~180° and returns upright
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        hs_rigs = [actor.step(x=700, facing="left", pose="handstand") for _ in range(32)]
        self.assertGreaterEqual(max(r.body_rot for r in hs_rigs), 175.0)
        self.assertEqual(hs_rigs[-1].body_rot, 0.0)

        # Twirl: spins horizontally through opposite facing and back while airborne
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        tw_rigs = [actor.step(x=700, facing="left", pose="twirl") for _ in range(24)]
        self.assertLess(min(r.turn for r in tw_rigs), -0.7)
        self.assertGreater(tw_rigs[-1].turn, 0.9)

    def test_jiggle_physics_oscillate_on_landing_and_affect_rendered_pixels(self) -> None:
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        rigs = [actor.step(x=700, facing="left", pose="backflip") for _ in range(36)]
        # Landing triggers noticeable underdamped oscillation in both chest and thighs
        post_landing = rigs[15:]
        self.assertGreater(max(r.bust_y for r in post_landing), 2.5)
        self.assertLess(min(r.bust_y for r in post_landing), -1.0)
        self.assertIsNotNone(post_landing[0].bust_y_r)
        self.assertGreater(max(r.bust_y_r or 0.0 for r in post_landing), 2.5)
        self.assertGreater(max(r.thigh_jiggle for r in post_landing), 1.2)
        self.assertGreater(max(r.skirt_flare for r in rigs), 0.15)
        # Jiggle and rotation visually change rendered pixels
        neutral = draw_rig(RigPose(), 160)[0].tobytes()
        jiggled = draw_rig(RigPose(bust_y=5.0, thigh_jiggle=2.8, skirt_flare=0.18), 160)[0].tobytes()
        flipped = draw_rig(RigPose(body_rot=-150.0, body_drop=-50.0), 160)[0]
        self.assertNotEqual(neutral, jiggled)
        self.assertIsNotNone(flipped.getchannel("A").getbbox())

    def test_hop_landing_and_walking_produce_lively_bounce_and_thick_thighs(self) -> None:
        from bot.rendering.waifu_rig import _thick_leg_chains

        # Thigh profile is plush and significantly thicker than knee/ankle
        full, _sock, _cuff = _thick_leg_chains((61.5, 176.0), (54.0, 241.0), (61.5, 307.0))
        max_thigh_w = max(w for _pt, w in full[:8])
        self.assertGreater(max_thigh_w, 45.0)

        # Happy hop landing triggers strong underdamped bust & thigh bounce
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        hop_rigs = [actor.step(x=700, facing="left", pose="happy") for _ in range(32)]
        post_land = hop_rigs[11:]
        self.assertGreater(max(r.bust_y for r in post_land), 4.5)
        self.assertLess(min(r.bust_y for r in post_land), -2.0)
        self.assertGreater(max(r.thigh_jiggle for r in post_land), 2.0)

        # Walking footsteps drive noticeable chest & thigh bounce
        walker = _actor()
        walk_rigs = [walker.step(x=x, facing="left", pose="walk") for x in plan_walk(700, 320, height=HEIGHT)]
        self.assertGreater(max(abs(r.bust_y) for r in walk_rigs), 2.5)
        self.assertGreater(max(abs(r.thigh_jiggle) for r in walk_rigs), 1.2)

    def test_gravity_reactive_skirt_physics_and_handstand_polish(self) -> None:
        # Stationary backflip drives gravity sway, inversion droop, and pleat ripple
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        bf_rigs = [actor.step(x=700, facing="left", pose="backflip") for _ in range(32)]
        self.assertGreater(max(abs(r.skirt) for r in bf_rigs), 6.0)
        self.assertGreater(max(r.skirt_gravity for r in bf_rigs), 0.7)
        self.assertGreater(max(abs(r.skirt_wave) for r in bf_rigs), 0.5)

        # Handstand reaches full inversion with head tuck, alternating kicks, and clean dismount
        actor = _actor()
        actor.step(x=700, facing="left", pose="idle")
        hs_rigs = [actor.step(x=700, facing="left", pose="handstand") for _ in range(44)]
        self.assertGreater(max(r.skirt_gravity for r in hs_rigs), 0.9)
        self.assertGreater(max(abs(r.skirt) for r in hs_rigs), 6.0)
        self.assertGreater(max(r.head_drop for r in hs_rigs), 3.5)
        # Legs alternate during handstand hold and settle cleanly after dismount
        hold_deltas = [r.far_foot.x - r.near_foot.x for r in hs_rigs[7:21]]
        self.assertGreater(max(hold_deltas), 10.0)
        self.assertLess(min(hold_deltas), -25.0)
        self.assertEqual(hs_rigs[-1].body_rot, 0.0)
        self.assertLess(hs_rigs[-1].skirt_gravity, 0.05)

        # Gravity droop and hem ripple visibly affect rendered pixels in both facings
        for turn in (1.0, -1.0):
            base = draw_rig(RigPose(turn=turn), 160)[0].tobytes()
            draped = draw_rig(
                RigPose(turn=turn, skirt=9.0, skirt_flare=0.35, skirt_gravity=0.95, skirt_wave=2.0),
                160,
            )[0].tobytes()
            self.assertNotEqual(base, draped)


if __name__ == "__main__":
    unittest.main()
