from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from bot.rendering import (
    Card,
    DesktopState,
    DesktopWindowState,
    Theme,
    draw_desktop_waifu,
    load_desktop_state,
    render_card_video,
    save_desktop_state,
)
from bot.rendering.animator import _render_rgb_keyframes_with_renderer
from bot.rendering.desktop_state import (
    extract_card_summary_lines,
    plan_desktop_transition,
    resolve_app_id,
)


class DesktopPersistenceTests(unittest.TestCase):
    def test_resolve_app_id_and_summary_extraction(self) -> None:
        self.assertEqual(resolve_app_id("weather"), "weather")
        self.assertEqual(resolve_app_id("mine"), "mine")
        self.assertEqual(resolve_app_id("mumble"), "mumble")
        self.assertEqual(resolve_app_id("tv"), "tv")
        self.assertEqual(resolve_app_id("error"), "app")
        self.assertEqual(resolve_app_id("unknown"), "app")

        card = (
            Card(title="Helsinki, FI", subtitle="Kaisaniemi", footer="Sää")
            .add_hero("-4.2°C", "Lumisadetta", subtext="Tuntuu -9°C")
            .add_key_value("Tuuli", "5.4 m/s")
            .add_text("Lisätietoja")
        )
        lines = extract_card_summary_lines(card)
        self.assertTrue(any("-4.2°C" in ln for ln in lines))
        self.assertTrue(any("Tuuli: 5.4 m/s" in ln for ln in lines))

    def test_plan_desktop_transition_cascade_and_close(self) -> None:
        # 1. Fresh desktop
        bg, to_close, cascade = plan_desktop_transition(None, "weather")
        self.assertEqual(bg, [])
        self.assertIsNone(to_close)
        self.assertFalse(cascade)

        w_weather = DesktopWindowState(app_id="weather", title="Helsinki", icon_kind="weather")
        w_mine = DesktopWindowState(app_id="mine", title="Minecraft", icon_kind="mine")

        # 2. One different window open -> cascade new window on top!
        s1 = DesktopState(open_windows=[w_weather], waifu_x=780, action_counter=1)
        bg, to_close, cascade = plan_desktop_transition(s1, "mine")
        self.assertEqual([w.app_id for w in bg], ["weather"])
        self.assertIsNone(to_close)
        self.assertTrue(cascade)

        # 3. Same app already open -> close old window first!
        bg, to_close, cascade = plan_desktop_transition(s1, "weather")
        self.assertEqual(bg, [])
        self.assertIsNotNone(to_close)
        assert to_close is not None
        self.assertEqual(to_close.app_id, "weather")
        self.assertFalse(cascade)

        # 4. Two windows open -> close top-most window before opening new one
        s2 = DesktopState(open_windows=[w_weather, w_mine], waifu_x=780, action_counter=2)
        bg, to_close, cascade = plan_desktop_transition(s2, "mumble")
        self.assertEqual([w.app_id for w in bg], ["weather"])
        self.assertIsNotNone(to_close)
        assert to_close is not None
        self.assertEqual(to_close.app_id, "mine")
        self.assertTrue(cascade)

    def test_save_and_load_desktop_state_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "desktop_state.json"
            state = DesktopState(
                open_windows=[
                    DesktopWindowState(
                        app_id="weather",
                        title="Tampere",
                        icon_kind="weather",
                        summary_lines=["-2°C — Pilvistä"],
                        win_x=74,
                        win_y=20,
                        win_w=640,
                        win_h=300,
                    )
                ],
                waifu_x=742,
                action_counter=3,
            )
            save_desktop_state(12345, state, state_path=path)
            loaded = load_desktop_state(12345, state_path=path)
            self.assertEqual(loaded.waifu_x, 742)
            self.assertEqual(loaded.action_counter, 3)
            self.assertEqual(len(loaded.open_windows), 1)
            self.assertEqual(loaded.open_windows[0].app_id, "weather")
            self.assertEqual(loaded.open_windows[0].summary_lines, ["-2°C — Pilvistä"])

            # Separate chat_id starts fresh
            other = load_desktop_state(99999, state_path=path)
            self.assertEqual(other.open_windows, [])

    def test_waifu_movement_facing_and_tilt(self) -> None:
        canvas = Image.new("RGB", (858, 643), "#3b6ea5")
        ok_left = draw_desktop_waifu(
            canvas, pose="point", anchor_x=220, bottom_y=613, bob_y=-4, facing="left", tilt_deg=-2.0
        )
        ok_right = draw_desktop_waifu(
            canvas, pose="work", anchor_x=520, bottom_y=613, bob_y=-2, facing="right", tilt_deg=2.2
        )
        self.assertTrue(ok_left)
        self.assertTrue(ok_right)

    def test_multi_command_desktop_lifecycle_and_waifu_motion(self) -> None:
        weather_card = Card(title="Helsinki, FI", subtitle="Sää", footer="Sääasema").add_text("-1°C")
        mine_card = Card(title="Minecraft Palvelimet", subtitle="crafty.lan", footer="Minecraft").add_text("5/20")
        mumble_card = Card(title="Mumble", subtitle="VoIP", footer="Mumble").add_text("2 käyttäjää")

        # Step 1: Fresh desktop -> opens Sääasema from desktop icon
        vid1 = render_card_video(weather_card, Theme(sound_enabled=False))
        self.assertIsNotNone(vid1.next_desktop_state)
        state1 = vid1.next_desktop_state
        assert state1 is not None
        self.assertEqual([w.app_id for w in state1.open_windows], ["weather"])

        # Step 2: Send !mine -> Sääasema stays open behind, Minecraft cascades on top, waifu walks!
        renderer2, scene2, kfs2, _frames2, _durs2 = _render_rgb_keyframes_with_renderer(
            mine_card, Theme(sound_enabled=False), smooth_video=False, desktop_state=state1
        )
        self.assertEqual([w.app_id for w in scene2.background_windows], ["weather"])
        self.assertIsNone(scene2.window_to_close)
        self.assertGreater(renderer2.cascade_dx, 0)
        waifu_xs = {kf.waifu_x for kf in kfs2 if kf.waifu_x is not None}
        self.assertGreater(len(waifu_xs), 4, "Waifu should walk smoothly across multiple X positions")
        self.assertIn("right", {kf.waifu_facing for kf in kfs2})
        self.assertIn("left", {kf.waifu_facing for kf in kfs2})
        self.assertIn("mine", {kf.selected_icon_id for kf in kfs2 if kf.selected_icon_id})

        state2 = renderer2.build_next_desktop_state(scene2, final_waifu_x=kfs2[-1].waifu_x)
        self.assertEqual([w.app_id for w in state2.open_windows], ["weather", "mine"])

        # Step 3: Send !mumble -> closes top-most window via [X], then launches Mumble!
        with patch("PIL.ImageDraw.ImageDraw.rounded_rectangle") as mock_rounded:
            renderer3, scene3, kfs3, _frames3, _durs3 = _render_rgb_keyframes_with_renderer(
                mumble_card, Theme(sound_enabled=False), smooth_video=False, desktop_state=state2
            )
            mock_rounded.assert_not_called()

        self.assertIsNotNone(scene3.window_to_close)
        assert scene3.window_to_close is not None
        self.assertEqual(scene3.window_to_close.app_id, "mine")
        self.assertTrue(any(kf.close_pressed for kf in kfs3), "Waifu/cursor should click [X] to close old window")
        self.assertIn("mumble", {kf.selected_icon_id for kf in kfs3 if kf.selected_icon_id})
        state3 = renderer3.build_next_desktop_state(scene3, final_waifu_x=kfs3[-1].waifu_x)
        self.assertEqual([w.app_id for w in state3.open_windows], ["weather", "mumble"])


if __name__ == "__main__":
    unittest.main()
