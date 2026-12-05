from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from bot.commands.kuse_logic import build_kuse_card, parse_kuse_command
from bot.commands.pasko_logic import build_pasko_card, parse_pasko_command
from bot.commands.syota_logic import build_syota_card, parse_syota_command
from bot.rendering.animator import (
    _prepare_performance,
    render_card_animation,
    render_card_still,
    render_card_video,
)
from bot.rendering.desktop_state import (
    FEED_FATNESS_GAIN,
    MAX_POOP_PILE,
    MAX_WAIFU_FATNESS,
    PEE_PILE_CLEAR,
    POOP_FATNESS_LOSS,
    POOP_PILE_GAIN,
    DesktopState,
    compute_waifu_action_outcome,
    load_desktop_state,
    save_desktop_state,
)
from bot.rendering.models import XP_THEME, Card
from bot.rendering.sound import extract_sound_events, synthesize_xp_soundtrack
from bot.rendering.waifu_actor import WaifuActor, static_rig_pose
from bot.rendering.waifu_props import (
    draw_food_prop,
    draw_piss_stream,
    draw_poop_drop,
    draw_poop_pile,
    poop_pile_anchor,
    resolve_food_kind,
)
from bot.rendering.waifu_rig import draw_rig, rig_available


class WaifuCareCommandParsingTests(unittest.TestCase):
    def test_parse_syota(self) -> None:
        self.assertEqual(parse_syota_command("!syötä"), (True, None))
        self.assertEqual(parse_syota_command("!SYÖTÄ   pitsa "), (True, "pitsa"))
        self.assertEqual(parse_syota_command("!syota burgeri"), (True, "burgeri"))
        self.assertEqual(parse_syota_command("!pasko"), (False, None))

    def test_parse_pasko(self) -> None:
        self.assertTrue(parse_pasko_command("!pasko"))
        self.assertTrue(parse_pasko_command("  !PASKO  "))
        self.assertFalse(parse_pasko_command("!kuse"))

    def test_parse_kuse(self) -> None:
        self.assertTrue(parse_kuse_command("!kuse"))
        self.assertTrue(parse_kuse_command("  !KUSE  "))
        self.assertFalse(parse_kuse_command("!syötä"))


class WaifuCareStateTransitionTests(unittest.TestCase):
    def test_feed_poop_pee_progression_and_clamping(self) -> None:
        fat, pile = 0.0, 0.0
        for _ in range(15):
            fat, pile = compute_waifu_action_outcome("feed", fatness=fat, poop_pile=pile)
        self.assertEqual(fat, MAX_WAIFU_FATNESS)
        self.assertEqual(pile, 0.0)

        # Taking a dump makes her skinnier and grows the poop pile
        fat2, pile2 = compute_waifu_action_outcome("poop", fatness=fat, poop_pile=pile)
        self.assertAlmostEqual(fat2, MAX_WAIFU_FATNESS - POOP_FATNESS_LOSS, places=3)
        self.assertAlmostEqual(pile2, POOP_PILE_GAIN, places=3)

        # Repeated poops keep growing the pile up to MAX_POOP_PILE
        for _ in range(20):
            fat2, pile2 = compute_waifu_action_outcome("poop", fatness=fat2, poop_pile=pile2)
        self.assertEqual(fat2, 0.0)
        self.assertEqual(pile2, MAX_POOP_PILE)

        # Pissing clears a bit of the pile without changing fatness
        fat3, pile3 = compute_waifu_action_outcome("pee", fatness=2.0, poop_pile=pile2)
        self.assertEqual(fat3, 2.0)
        self.assertAlmostEqual(pile3, MAX_POOP_PILE - PEE_PILE_CLEAR, places=3)

        # Pissing on an empty corner stays at 0.0
        _, pile_zero = compute_waifu_action_outcome("pee", fatness=1.0, poop_pile=0.2)
        self.assertEqual(pile_zero, 0.0)

    def test_desktop_state_roundtrip_and_backward_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "desktop_state.json"
            state = DesktopState(waifu_x=720, waifu_fatness=2.75, poop_pile=3.5)
            save_desktop_state("chat-42", state, state_path=state_path)
            loaded = load_desktop_state("chat-42", state_path=state_path)
            self.assertAlmostEqual(loaded.waifu_fatness, 2.75, places=3)
            self.assertAlmostEqual(loaded.poop_pile, 3.5, places=3)

        # Missing keys in legacy JSON default cleanly to 0.0
        legacy = DesktopState.from_dict({"waifu_x": 600, "action_counter": 5})
        self.assertEqual(legacy.waifu_fatness, 0.0)
        self.assertEqual(legacy.poop_pile, 0.0)

    def test_cards_reflect_state_and_action(self) -> None:
        st = DesktopState(waifu_fatness=1.0, poop_pile=2.0)
        syota_card, syota_text = build_syota_card(st, food="pitsa")
        self.assertEqual(syota_card.waifu_action, "feed")
        self.assertEqual(syota_card.waifu_action_arg, "pitsa")
        self.assertIn("pitsa", syota_text)

        pasko_card, pasko_text = build_pasko_card(st)
        self.assertEqual(pasko_card.waifu_action, "poop")
        self.assertIn("!kuse", pasko_text)

        kuse_card, kuse_text = build_kuse_card(st)
        self.assertEqual(kuse_card.waifu_action, "pee")
        self.assertIn("1.5", kuse_text)


class WaifuCareVisualAndRenderTests(unittest.TestCase):
    def test_fatter_waifu_has_wider_opaque_silhouette(self) -> None:
        if not rig_available():
            self.skipTest("Waifu sprite assets unavailable")
        slim_img, _ = draw_rig(static_rig_pose("idle", fatness=0.0), height=260)
        fat_img, _ = draw_rig(static_rig_pose("idle", fatness=4.5), height=260)

        slim_alpha = np.asarray(slim_img.getchannel("A")) > 64
        fat_alpha = np.asarray(fat_img.getchannel("A")) > 64
        # Measure horizontal pixel area in the torso/belly band (40%..70% height)
        h = slim_alpha.shape[0]
        band_slim = int(slim_alpha[int(h * 0.40) : int(h * 0.70), :].sum())
        band_fat = int(fat_alpha[int(h * 0.40) : int(h * 0.70), :].sum())
        self.assertGreater(band_fat, int(band_slim * 1.18))

    def test_actor_care_poses_and_fatness_spring(self) -> None:
        actor = WaifuActor(500.0, height=260, bottom_y=540.0, fatness=0.0)
        for _ in range(18):
            rig = actor.step(x=500.0, facing="left", pose="eat", fatness=2.5)
        self.assertGreater(rig.fatness, 1.5)
        self.assertGreater(rig.mouth, 0.0)

        for _ in range(18):
            rig_poop = actor.step(x=100.0, facing="right", pose="poop", fatness=1.6)
        self.assertGreater(rig_poop.body_drop, 24.0)

        for _ in range(18):
            rig_pee = actor.step(x=160.0, facing="left", pose="pee", fatness=1.6)
        self.assertGreater(rig_pee.body_drop, 14.0)

    def test_props_render_and_poop_pile_grows(self) -> None:
        self.assertEqual(resolve_food_kind("pitsa"), "pizza")
        self.assertEqual(resolve_food_kind("donitsi"), "donut")
        self.assertEqual(resolve_food_kind("kakku"), "cake")
        self.assertEqual(resolve_food_kind("burgeri"), "burger")

        img_small = Image.new("RGB", (858, 644), (100, 180, 90))
        img_big = Image.new("RGB", (858, 644), (100, 180, 90))
        box_small = draw_poop_pile(img_small, 0.8, screen_w=858, screen_h=644, taskbar_h=30)
        box_big = draw_poop_pile(img_big, 7.0, screen_w=858, screen_h=644, taskbar_h=30, time_s=1.2)
        self.assertIsNotNone(box_small)
        self.assertIsNotNone(box_big)
        assert box_small is not None and box_big is not None
        self.assertGreater(box_big[2] - box_big[0], box_small[2] - box_small[0])
        self.assertGreater(box_big[3] - box_big[1], box_small[3] - box_small[1])

        cx, floor_y = poop_pile_anchor(858, 644, 30)
        self.assertIsNotNone(
            draw_piss_stream(
                img_big, waifu_x=cx + 66, bottom_y=floor_y, waifu_height=260,
                facing="left", target_x=cx, target_y=floor_y - 10, time_s=0.5,
            )
        )
        self.assertIsNotNone(
            draw_poop_drop(img_big, x=cx, start_y=floor_y - 70, end_y=floor_y - 6, progress=0.5)
        )
        self.assertIsNotNone(
            draw_food_prop(
                img_big, waifu_x=720, bottom_y=floor_y, waifu_height=260,
                facing="left", food_kind="burger", bite_progress=0.3, time_s=0.4,
            )
        )

    def test_still_and_gif_persist_fatness_and_poop_pile_across_commands(self) -> None:
        state0 = DesktopState(waifu_x=720, waifu_fatness=0.0, poop_pile=0.0)
        feed_card, _ = build_syota_card(state0, food="burgeri")
        still1 = render_card_still(feed_card, XP_THEME, desktop_state=state0)
        self.assertIsNotNone(still1.next_desktop_state)
        assert still1.next_desktop_state is not None
        self.assertAlmostEqual(still1.next_desktop_state.waifu_fatness, FEED_FATNESS_GAIN, places=3)

        # Normal command preserves waifu_fatness and poop_pile
        normal_card = Card(title="Sää", subtitle="Tampere").add_text("Aurinkoista!")
        still2 = render_card_still(normal_card, XP_THEME, desktop_state=still1.next_desktop_state)
        assert still2.next_desktop_state is not None
        self.assertAlmostEqual(still2.next_desktop_state.waifu_fatness, FEED_FATNESS_GAIN, places=3)

        # Poop command reduces fatness and creates poop pile
        poop_card, _ = build_pasko_card(still2.next_desktop_state)
        gif_poop = render_card_animation(poop_card, XP_THEME, desktop_state=still2.next_desktop_state)
        assert gif_poop.next_desktop_state is not None
        self.assertEqual(gif_poop.next_desktop_state.waifu_fatness, 0.0)
        self.assertAlmostEqual(gif_poop.next_desktop_state.poop_pile, POOP_PILE_GAIN, places=3)

        # Pee command clears bit of the poop pile
        pee_card, _ = build_kuse_card(gif_poop.next_desktop_state)
        still_pee = render_card_still(pee_card, XP_THEME, desktop_state=gif_poop.next_desktop_state)
        assert still_pee.next_desktop_state is not None
        self.assertAlmostEqual(
            still_pee.next_desktop_state.poop_pile, POOP_PILE_GAIN - PEE_PILE_CLEAR, places=3
        )

    def test_storyboard_and_sound_cues_for_care_actions(self) -> None:
        state = DesktopState(waifu_x=720, waifu_fatness=2.0, poop_pile=2.0)
        for builder, expected_pose, expected_sfx in (
            (lambda s: build_syota_card(s, food="pitsa")[0], "eat", "eat_chomp"),
            (lambda s: build_pasko_card(s)[0], "poop", "poop_plop"),
            (lambda s: build_kuse_card(s)[0], "pee", "pee_stream"),
        ):
            card = builder(state)
            _renderer, _scene, keyframes, _painter = _prepare_performance(
                card, XP_THEME, smooth_video=True, desktop_state=state
            )
            poses = {kf.waifu_pose for kf in keyframes}
            self.assertIn(expected_pose, poses)
            starts: list[float] = []
            t = 0.0
            for kf in keyframes:
                starts.append(t)
                t += kf.duration_ms / 1000.0
            events = extract_sound_events(keyframes, starts, t)
            kinds = {ev.kind for ev in events}
            self.assertIn(expected_sfx, kinds)
            stereo, _ = synthesize_xp_soundtrack(keyframes, starts, t)
            self.assertEqual(stereo.ndim, 2)
            self.assertGreater(float(np.max(np.abs(stereo))), 0.05)

    def test_mp4_video_render_for_pasko(self) -> None:
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg not available")
        state = DesktopState(waifu_x=720, waifu_fatness=2.5, poop_pile=1.5)
        card, _ = build_pasko_card(state)
        vid = render_card_video(card, XP_THEME, desktop_state=state)
        self.assertEqual(vid.mime_type, "video/mp4")
        self.assertGreater(len(vid.data), 4096)
        assert vid.next_desktop_state is not None
        self.assertAlmostEqual(vid.next_desktop_state.waifu_fatness, 2.5 - POOP_FATNESS_LOSS, places=3)
        self.assertAlmostEqual(vid.next_desktop_state.poop_pile, 1.5 + POOP_PILE_GAIN, places=3)


if __name__ == "__main__":
    unittest.main()
