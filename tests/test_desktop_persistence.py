from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import tempfile
import time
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
    render_card_still,
    render_card_video,
    save_desktop_state,
)
from bot.rendering.animator import (
    _prepare_performance,
    _render_rgb_keyframes_with_renderer,
    _state_after,
)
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

    def test_next_video_starts_exactly_where_the_previous_one_ended(self) -> None:
        theme = Theme(sound_enabled=False)
        long_card = Card(title="Helsinki, FI", footer="Sää").add_text("\n".join(f"rivi {i}" for i in range(40)))
        renderer, scene, kfs, painter = _prepare_performance(
            long_card, theme, smooth_video=False, desktop_state=None
        )
        last = kfs[-1]
        end_layer, _ = renderer.compose_desktop_layer(scene, painter.body_for(last), scroll_y=last.scroll_y)
        state = _state_after(renderer, scene, painter, last)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "desktop_state.json"
            save_desktop_state(1, state, state_path=path)
            self.assertNotIn("snapshot_png", path.read_text(encoding="utf-8"))
            restored = load_desktop_state(1, state_path=path)

        mumble = Card(title="Mumble").add_text("2 käyttäjää")
        renderer2, scene2, kfs2, painter2 = _prepare_performance(
            mumble, theme, smooth_video=False, desktop_state=restored
        )
        first = kfs2[0]
        start_layer, _ = renderer2.compose_desktop_layer(
            scene2, painter2.body_for(first), show_active_window=False, net_rx=True, net_tx=True
        )
        # Everything above the taskbar (its clock may tick over) is pixel-identical
        box = (0, 0, scene.screen_w, scene.screen_h - scene.taskbar_h)
        self.assertEqual(end_layer.crop(box).tobytes(), start_layer.crop(box).tobytes())
        self.assertEqual(first.cursor_pos, last.cursor_pos)
        self.assertEqual(first.waifu_x, scene.waifu_anchor_x)

    def test_closed_windows_leave_no_snapshot_files_and_chats_stay_separate(self) -> None:
        def window(color: str) -> DesktopWindowState:
            buf = BytesIO()
            Image.new("RGB", (20, 20), color).save(buf, format="PNG")
            return DesktopWindowState(app_id="app", title=color, snapshot_png=buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "desktop_state.json"
            folder = Path(tmp) / "desktop_snapshots"
            save_desktop_state(1, DesktopState(open_windows=[window("red"), window("blue")]), state_path=path)
            save_desktop_state(2, DesktopState(open_windows=[window("red")]), state_path=path)
            self.assertEqual(len(list(folder.iterdir())), 3)
            save_desktop_state(1, DesktopState(open_windows=[window("blue")]), state_path=path)
            self.assertEqual(len(list(folder.iterdir())), 2)
            self.assertIsNotNone(load_desktop_state(2, state_path=path).open_windows[0].snapshot_png)

    def test_damaged_state_is_tolerated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "desktop_state.json"
            path.write_text(
                json.dumps(
                    {
                        "5": {
                            "waifu_x": "abc",
                            "action_counter": [],
                            "last_active": "eilen",
                            "open_windows": [
                                {"app_id": "mine", "win_x": None, "snapshot_file": "../../.env", "summary_lines": 3}
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            state = load_desktop_state(5, state_path=path)
        self.assertIsNone(state.waifu_x)
        self.assertIsNone(state.open_windows[0].snapshot_file)
        # An unreadable snapshot falls back to the text summary instead of failing the reply
        state.open_windows[0].snapshot_png = b"not a png"
        render_card_still(Card(title="Mumble").add_text("x"), desktop_state=state)

    def test_covered_window_is_raised_from_taskbar_before_closing(self) -> None:
        state = DesktopState(
            open_windows=[
                DesktopWindowState(app_id="weather", title="Helsinki", icon_kind="weather"),
                DesktopWindowState(app_id="mine", title="Minecraft", icon_kind="mine"),
            ],
            waifu_x=780,
        )
        _r, scene, kfs, _p = _prepare_performance(
            Card(title="Helsinki, FI", footer="Sää").add_text("-1"), Theme(), smooth_video=False, desktop_state=state
        )
        self.assertIsNotNone(scene.closing_tab_rect)
        raised_at = next(i for i, k in enumerate(kfs) if k.closing_window_visible and k.closing_window_raised)
        x0, y0, x1, y1 = scene.closing_tab_rect
        cx, cy = kfs[raised_at].cursor_pos
        self.assertTrue(x0 <= cx <= x1 and y0 <= cy <= y1)
        self.assertGreater(next(i for i, k in enumerate(kfs) if k.close_pressed), raised_at)

    def test_assistant_reacts_to_how_long_the_chat_was_away(self) -> None:
        def opening_poses(seconds: float) -> list[str]:
            state = DesktopState(waifu_x=780, last_active=time.time() - seconds)
            kfs = _prepare_performance(
                Card(title="Mumble").add_text("x"), Theme(), smooth_video=True, desktop_state=state
            )[2]
            return [k.waifu_pose for k in kfs[:2]]

        self.assertEqual(opening_poses(5)[0], "idle")
        self.assertEqual(opening_poses(3600)[0], "wave")
        self.assertEqual(opening_poses(86400), ["sleep", "startled"])


if __name__ == "__main__":
    unittest.main()
