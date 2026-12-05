from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch
from io import BytesIO
from PIL import Image

from bot.config import RenderingConfig
from bot.rendering import (
    DARK_THEME,
    XP_THEME,
    Badge,
    BadgeColor,
    BarItem,
    BarListElement,
    CalloutElement,
    Card,
    CodeBlockElement,
    DividerElement,
    HeroElement,
    KeyValuesElement,
    ProgressBarElement,
    RangeBarElement,
    SectionHeaderElement,
    StatGridElement,
    StatTile,
    TableElement,
    TextElement,
    Theme,
    TimelineElement,
    TimelineItem,
    build_crt_glass_overlay_svg,
    build_crt_monitor_svg,
    compute_crt_4_3_geometry,
    compute_crt_geometry,
    render_card,
    render_card_gif,
    render_card_mp4,
    render_card_video,
    render_table_card,
    render_text_card,
    theme_from_config,
)
from bot.rendering.crt_monitor import DEFAULT_SVG_ASSET_PATH
from bot.rendering.engine import _ensure_readable_on_light
from bot.rendering.icons import draw_icon, sanitize_for_pil, weather_icon_name
from bot.rendering.waifu import VALID_WAIFU_POSES, WAIFU_ASSETS_DIR


class RenderingTests(unittest.TestCase):
    def _assert_valid_png(self, data: bytes, min_width: int = 300, min_height: int = 50) -> Image.Image:
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"), "Output must start with PNG signature")
        img = Image.open(BytesIO(data))
        self.assertGreaterEqual(img.width, min_width)
        self.assertGreaterEqual(img.height, min_height)
        return img

    def test_render_text_card_produces_valid_png(self) -> None:
        raw_bytes = render_text_card(
            title="Palvelimen tila",
            text="Kaikki järjestelmät toimivat normaalisti.\nEi havaittuja häiriöitä.",
            subtitle="palvelin.example.com",
            badge="ONLINE",
            badge_color="green",
            footer="Päivitetty 18:25",
        )
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)

    def test_render_text_card_with_code_block(self) -> None:
        text = "Tässä on komento:\n```\n!mine stats bedrock-1\n```\nJa toinen huomio."
        raw_bytes = render_text_card(
            title="Ohje",
            text=text,
        )
        self._assert_valid_png(raw_bytes)

    def test_render_table_card(self) -> None:
        raw_bytes = render_table_card(
            title="Pelaajatilastot",
            headers=["Pelaaja", "Pisteet", "Taso"],
            rows=[
                ["Matti", "1250", "12"],
                ["Teppo", "980", "9"],
                ["Seppo", "450", "4"],
            ],
            subtitle="Viimeiset 7 päivää",
            badge="TOP 3",
            badge_color="yellow",
        )
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)

    def test_render_card_with_all_elements(self) -> None:
        card = (
            Card(
                title="Monipuolinen Kortti",
                subtitle="Kaikki elementtityypit mukana",
                footer="P-iv-Botti Render System",
                accent_color="#22c55e",
            )
            .set_badge("AKTIIVINEN", BadgeColor.GREEN)
            .add_text("Tämä on tavallinen tekstikappale.")
            .add_text("Tämä on lihavoitu teksti.", bold=True)
            .add_text("Tämä on kooditeksti.", is_code=True)
            .add_text("Tämä on himmennetty teksti.", muted=True)
            .add_key_value("Versio", "1.21.1")
            .add_key_value("Tila", Badge("VALMIS", BadgeColor.BLUE))
            .add_divider()
            .add_progress_bar("Muistinkäyttö", value=768, max_value=1024, unit="MB")
            .add_table(
                headers=["Kanava", "Käyttäjiä"],
                rows=[["Aula", "4"], ["Pelihuone", "2"]],
                alignments=["left", "right"],
            )
            .add_code_block("def hello():\n    return 'world'")
        )

        raw_bytes = render_card(card)
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)
        self.assertGreater(img.height, 300)

    def test_custom_theme(self) -> None:
        custom_theme = Theme(
            card_width=600,
            card_bg="#0f172a",
            accent_color="#ec4899",
            text_primary="#ffffff",
        )
        card = Card(title="Mukautettu teema").add_text("Sisältöä mukautetulla leveydellä")
        raw_bytes = render_card(card, theme=custom_theme)
        img = self._assert_valid_png(raw_bytes, min_width=600)
        self.assertEqual(img.width, 600)

    def test_badge_colors(self) -> None:
        for color in [
            BadgeColor.GREEN,
            BadgeColor.RED,
            BadgeColor.YELLOW,
            BadgeColor.BLUE,
            BadgeColor.PURPLE,
            BadgeColor.GRAY,
            "custom_unknown",
        ]:
            badge = Badge(text="TEST", color=color)
            style = badge.get_style()
            self.assertTrue(style.bg_color.startswith("#"))
            self.assertTrue(style.fg_color.startswith("#"))
            self.assertTrue(style.border_color.startswith("#"))

    def test_no_rounded_corners_called(self) -> None:
        """Verify that rounded_rectangle is never called anywhere during rendering."""
        card = (
            Card(title="Kulmatarkistus")
            .set_badge("TEST", "green")
            .add_progress_bar("RAM", 50, 100)
            .add_code_block("print('test')")
            .add_table(["A", "B"], [["1", "2"]])
        )

        with patch("PIL.ImageDraw.ImageDraw.rounded_rectangle") as mock_rounded:
            render_card(card)
            mock_rounded.assert_not_called()

    def test_table_overflow_and_max_rows(self) -> None:
        """Verify table renders cleanly with text overflow and max_rows."""
        long_name = "SuperExtremelyLongPlayerNameThatExceedsTheColumnBoundaryByFar123456789"
        rows = [[f"Player_{i}", long_name, "1000"] for i in range(20)]
        card = Card(title="Overflow Test").add_table(
            headers=["Pelaaja", "Kuvaus", "Pisteet"],
            rows=rows,
            col_widths=[1, 3, 1],
            max_rows=5,
            overflow="ellipsis",
        )
        raw_bytes = render_card(card)
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)

    def test_keyvalues_and_codeblock_overflow(self) -> None:
        """Verify key-values and code blocks truncate gracefully on overflow."""
        card = (
            Card(title="KeyValues Overflow")
            .add_key_value(
                "ErittäinPitkäAvainNimiJokaOnPitkä",
                "ErittäinPitkäArvoTekstiJokaMuutenYlittäisiPalstanLeveydenJaAiheuttaisiSotkua",
            )
            .add_code_block(
                "x = '" + "A" * 200 + "'\n" * 15,
                max_lines=4,
                overflow="ellipsis",
            )
        )
        raw_bytes = render_card(card)
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)

    def test_text_element_max_lines_and_card_max_height(self) -> None:
        """Verify TextElement max_lines and Card max_height constraints."""
        card = (
            Card(title="Max Height Card", max_height=400)
            .add_text("Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6", max_lines=3)
            .add_text("Extra long content " * 30)
        )
        raw_bytes = render_card(card)
        img = self._assert_valid_png(raw_bytes)
        self.assertLessEqual(img.height, 400)

    def _make_test_jpeg(self, width: int = 640, height: int = 480, color: str = "#334155") -> bytes:
        jpeg_img = Image.new("RGB", (width, height), color=color)
        buf = BytesIO()
        jpeg_img.save(buf, format="JPEG")
        return buf.getvalue()

    def test_image_element_renders_valid_png(self) -> None:
        """Verify photo element embeds with sharp border and caption."""
        img_bytes = self._make_test_jpeg()
        card = (
            Card(title="Sääkuva", subtitle="Kaisaniemi • C12345", footer="Testi")
            .set_badge("18.5°C", "yellow")
            .add_text("Selkeää — 18.5°C", bold=True)
            .add_image(img_bytes, caption="Kaisaniemi • C12345", max_height=420)
            .add_key_value("Kosteus", "55%")
        )
        raw_bytes = render_card(card)
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)
        self.assertGreater(img.height, 500)

    def test_image_element_tall_photo_respects_max_height(self) -> None:
        """Tall photos stay inside the fixed 4:3 CRT desktop monitor without stretching it."""
        tall_bytes = self._make_test_jpeg(width=640, height=1000)
        card = Card(title="Pitkä kuva").add_image(tall_bytes, max_height=300)
        raw_bytes = render_card(card)
        img = self._assert_valid_png(raw_bytes)
        geo = compute_crt_4_3_geometry(960)
        self.assertEqual(img.width, geo.total_w)
        self.assertEqual(img.height, geo.total_h)

    def test_image_element_corrupt_bytes_renders_placeholder(self) -> None:
        """Corrupt image bytes must not crash rendering."""
        card = Card(title="Rikki").add_image(b"not-an-image", caption="kuva")
        raw_bytes = render_card(card)
        self._assert_valid_png(raw_bytes)

    def test_image_element_no_rounded_corners(self) -> None:
        """Photo rendering must never use rounded rectangles."""
        img_bytes = self._make_test_jpeg()
        card = Card(title="Kulmat").add_image(img_bytes, caption="cap")
        with patch("PIL.ImageDraw.ImageDraw.rounded_rectangle") as mock_rounded:
            render_card(card)
            mock_rounded.assert_not_called()

    def test_image_grid_renders_2x2(self) -> None:
        """Grid element must render up to 4 photos with labels and caption."""
        imgs = [self._make_test_jpeg(color=c) for c in ("#334155", "#475569", "#64748b", "#94a3b8")]
        for n in (1, 2, 3, 4):
            card = Card(title=f"Ruudukko {n}").add_image_grid(
                imgs[:n], labels=[str(i + 1) for i in range(n)], caption="Kaisaniemi"
            )
            raw_bytes = render_card(card)
            img = self._assert_valid_png(raw_bytes)
            self.assertEqual(img.width, 960)

    def test_image_grid_caps_at_four(self) -> None:
        """More than 4 images must be capped to a 2x2 grid."""
        imgs = [self._make_test_jpeg() for _ in range(6)]
        card = Card(title="Paljon").add_image_grid(imgs, labels=[str(i + 1) for i in range(6)])
        raw_bytes = render_card(card)
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)
        # 2 rows of capped cells stay compact (well below 3-row height).
        self.assertLess(img.height, 900)

    def test_image_grid_corrupt_and_empty(self) -> None:
        """Corrupt bytes render as placeholders; empty grid renders caption only."""
        card = Card(title="Rikki ruudukko").add_image_grid(
            [b"not-an-image", self._make_test_jpeg()], labels=["1", "2"]
        )
        self._assert_valid_png(render_card(card))
        empty = Card(title="Tyhjä").add_image_grid([], caption="ei kuvia")
        self._assert_valid_png(render_card(empty))

    def test_image_grid_no_rounded_corners(self) -> None:
        """Grid rendering must never use rounded rectangles."""
        imgs = [self._make_test_jpeg(), self._make_test_jpeg()]
        card = Card(title="Kulmat").add_image_grid(imgs, labels=["1", "2"])
        with patch("PIL.ImageDraw.ImageDraw.rounded_rectangle") as mock_rounded:
            render_card(card)
            mock_rounded.assert_not_called()

    def test_new_hud_elements_and_no_rounded_corners(self) -> None:
        """All new HUD elements render valid PNGs with strictly sharp corners."""
        card = (
            Card(title="HUD Testi", subtitle="Alateksti", footer="P-iv-Botti", accent_color="#22c55e")
            .set_badge("LIVE", BadgeColor.GREEN)
            .add_hero(
                value="-4.2°C",
                label="Lumisadetta",
                subtext="Tuntuu kuin -9.8°C",
                icon="snow",
                right_label="Alin / Ylin",
                right_value="-6.0° / -2.1°",
            )
            .add_section("MITTARIT", right_text="4 kpl")
            .add_stat_grid(
                [
                    StatTile("Tuuli", "5.4 m/s", subtext="Lounas", accent_color="#38bdf8"),
                    StatTile("Kosteus", "84%", subtext="Normaali", accent_color="#06b6d4"),
                    StatTile("Paine", "1012 hPa", accent_color="#a855f7"),
                    StatTile("Pilvisyys", "90%", accent_color="#94a3b8"),
                ],
                columns=4,
            )
            .add_progress_bar("RAM", value=68.2, max_value=100.0, unit="%", sublabel="5.3 GB")
            .add_range_bar(
                "Päivänvalo",
                value_frac=0.6,
                start_label="08:30",
                end_label="15:00",
                current_label="6 h 30 min",
            )
            .add_section("AIKAJANA", right_text="20:15 – 21:15")
            .add_timeline(
                [
                    TimelineItem("YLE TV1", "A-studio", 0.0, 0.4, "20:00–20:30", is_live=True, progress=0.5),
                    TimelineItem("MTV3", "Uutiset", 0.4, 0.9, "20:30–21:05", is_live=False),
                ],
                start_label="20:00",
                end_label="21:15",
                now_fraction=0.2,
                now_label="NYT 20:15",
            )
            .add_section("VERTAILU")
            .add_bar_list(
                [
                    BarItem("Terry", 100.0, "2 pv", subtext="11 kuolemaa", badge=Badge("PAIKALLA", BadgeColor.GREEN)),
                    BarItem("Matti", 45.0, "22 h", badge=Badge("POISSA", BadgeColor.GRAY)),
                ],
                show_rank=True,
            )
            .add_table(
                headers=["Käyttäjä", "Tila", "Viive"],
                rows=[["Terry", Badge("ÄÄNESSÄ", BadgeColor.GREEN), "18 ms"]],
                mono_cols=[2],
            )
            .add_callout("Tärkeä huomio", title="Vinkki", tone="info")
        )
        with patch("PIL.ImageDraw.ImageDraw.rounded_rectangle") as mock_rounded:
            raw_bytes = render_card(card)
            mock_rounded.assert_not_called()
        img = self._assert_valid_png(raw_bytes)
        self.assertEqual(img.width, 960)
        self.assertGreater(img.height, 600)

    def test_theme_from_config(self) -> None:
        cfg = RenderingConfig(theme="xp", card_width=960, font_family="mono")
        theme = theme_from_config(cfg)
        self.assertEqual(theme.card_width, 960)
        self.assertEqual(theme.font_family, "mono")
        self.assertEqual(theme.xp_style, "luna_blue")
        self.assertEqual(theme_from_config(RenderingConfig(theme="olive")).xp_style, "olive")
        self.assertEqual(theme_from_config(RenderingConfig(theme="silver")).xp_style, "silver")
        clamped = theme_from_config(RenderingConfig(card_width=100))
        self.assertEqual(clamped.card_width, 300)

    def test_crt_monitor_svg_and_pil_fallback(self) -> None:
        """Verify parametric CRT SVG and glass overlay produce valid SVG XML and fallback cleanly."""
        geo = compute_crt_geometry(800, 480)
        self.assertEqual(geo.total_w, 800)
        self.assertGreater(geo.total_h, 480)
        self.assertLess(geo.screen_w, geo.total_w)

        bezel_svg = build_crt_monitor_svg(geo)
        glass_svg = build_crt_glass_overlay_svg(geo)
        root_bezel = ET.fromstring(bezel_svg)
        root_glass = ET.fromstring(glass_svg)
        self.assertTrue(root_bezel.tag.endswith("svg"))
        self.assertTrue(root_glass.tag.endswith("svg"))
        self.assertIn("P-IV BOTTI", bezel_svg)
        self.assertTrue(DEFAULT_SVG_ASSET_PATH.is_file())
        self.assertTrue(ET.fromstring(DEFAULT_SVG_ASSET_PATH.read_text(encoding="utf-8")).tag.endswith("svg"))

        # Verify zero-dependency PIL+NumPy CRT bezel & glass overlay when rsvg-convert is unavailable
        card = Card(title="Fallback Testi", subtitle="Ilman rsvg-convert").add_text("Sisältöä")
        with patch("bot.rendering.crt_monitor._rasterize_svg", return_value=None):
            raw = render_card(card)
        img = self._assert_valid_png(raw)
        self.assertEqual(img.width, 960)
        # Outer desk corner stays dark while beige CRT chassis sits inside
        self.assertLess(sum(img.getpixel((2, 2))[:3]), 120)
        self.assertGreater(sum(img.getpixel((20, 20))[:3]), 450)

    def test_xp_visual_styles_and_no_crt_mode(self) -> None:
        """Verify Luna Blue, Olive, Silver themes and crt_enabled=False render cleanly."""
        card = (
            Card(title="XP Tyylit", subtitle="Luna testi", footer="P-iv-Botti")
            .set_badge("OK", BadgeColor.GREEN)
            .add_progress_bar("Lataus", 75, 100)
            .add_callout("Kaikki toimii", title="Tieto", tone="info")
        )
        for style in ("luna_blue", "olive", "silver"):
            img = self._assert_valid_png(render_card(card, theme=Theme(xp_style=style)))
            self.assertEqual(img.width, 960)

        no_crt = self._assert_valid_png(render_card(card, theme=Theme(crt_enabled=False)))
        self.assertEqual(no_crt.width, 960)
        self.assertIs(DARK_THEME, XP_THEME)

    def test_light_surface_contrast_adaptation(self) -> None:
        """Near-white text colors from dark-mode callers must adapt to dark legible ink on XP."""
        adapted = _ensure_readable_on_light("#f4f4f5", "#ece9d8")
        self.assertEqual(adapted, "#111111")
        # Bright yellow text must darken for contrast while remaining non-white
        adapted_yellow = _ensure_readable_on_light("#facc15", "#ece9d8")
        self.assertNotEqual(adapted_yellow, "#facc15")

    def test_crt_monitor_is_always_4_3(self) -> None:
        """All default cards render inside a fixed 4:3 CRT monitor regardless of content length."""
        geo = compute_crt_4_3_geometry(960)
        self.assertAlmostEqual(geo.screen_w / geo.screen_h, 4.0 / 3.0, places=2)

        short_card = Card(title="Lyhyt").add_text("Hei")
        long_card = Card(title="Pitkä").add_table(
            headers=["Nimi", "Arvo"],
            rows=[[f"Rivi {i}", str(i * 100)] for i in range(25)],
        )
        short_img = self._assert_valid_png(render_card(short_card))
        long_img = self._assert_valid_png(render_card(long_card))
        self.assertEqual(short_img.size, (geo.total_w, geo.total_h))
        self.assertEqual(long_img.size, (geo.total_w, geo.total_h))

    def test_render_card_gif_short_scroll_and_gallery(self) -> None:
        """Animated GIFs render cleanly for short, scrollable, and multi-photo gallery cards."""
        geo = compute_crt_4_3_geometry(960)

        # 1. Short living desktop card
        short_card = Card(title="Lyhyt", footer="XP").add_code_block("dir")
        short_gif = render_card_gif(short_card)
        self.assertTrue(short_gif[:6] in (b"GIF87a", b"GIF89a"))
        with Image.open(BytesIO(short_gif)) as im:
            self.assertEqual(im.size, (geo.total_w, geo.total_h))
            self.assertGreaterEqual(getattr(im, "n_frames", 1), 4)

        # 2. Long scrollable card (cursor grabs & drags XP scrollbar)
        scroll_card = (
            Card(title="Pitkä lista", subtitle="Paljon rivejä", footer="P-iv-Botti")
            .add_table(
                headers=["Pelaaja", "Pisteet"],
                rows=[[f"Pelaaja {i}", str(i * 10)] for i in range(22)],
            )
            .add_callout("Loppuun vieritetty!", title="Valmis", tone="success")
        )
        scroll_gif = render_card_gif(scroll_card)
        self.assertTrue(scroll_gif[:6] in (b"GIF87a", b"GIF89a"))
        with Image.open(BytesIO(scroll_gif)) as im:
            self.assertEqual(im.size, (geo.total_w, geo.total_h))
            self.assertGreater(getattr(im, "n_frames", 1), 15)

        # 3. Multi-photo gallery card (clicks through photos in Picture & Fax Viewer + scrolls)
        imgs = [self._make_test_jpeg(color=c) for c in ("#3b82f6", "#f59e0b", "#10b981")]
        gallery_card = (
            Card(title="Helsinki, FI", subtitle="Kaisaniemi", footer="Sää")
            .add_hero("-4.2°C", "Lumisadetta", icon="snow")
            .add_image_grid(imgs, labels=["1", "2", "3"], caption="3 kulmaa")
            .add_section("MITTARIT")
            .add_stat_grid([StatTile("Tuuli", "5 m/s", subtext="Lounas"), StatTile("Kosteus", "80%", subtext="Normaali")], columns=2)
            .add_range_bar("Päivänvalo", 0.5, "08:50", "15:20", current_label="6 h 30 min")
        )
        gallery_gif = render_card_gif(gallery_card)
        self.assertTrue(gallery_gif[:6] in (b"GIF87a", b"GIF89a"))
        with Image.open(BytesIO(gallery_gif)) as im:
            self.assertEqual(im.size, (geo.total_w, geo.total_h))
            self.assertGreater(getattr(im, "n_frames", 1), 15)

    def test_render_card_video_produces_valid_hd_mp4(self) -> None:
        """H.264 MP4 video renderer produces valid streaming MP4 with even 4:3 HD dimensions."""
        geo = compute_crt_4_3_geometry(960)
        self.assertEqual(geo.total_w % 2, 0)
        self.assertEqual(geo.total_h % 2, 0)

        card = (
            Card(title="HD Video Testi", subtitle="960px 4:3 CRT", footer="P-iv-Botti")
            .set_badge("HD", BadgeColor.GREEN)
            .add_table(
                headers=["Pelaaja", "Pisteet"],
                rows=[[f"Pelaaja {i}", str(i * 10)] for i in range(18)],
            )
            .add_code_block("echo Windows XP HD")
        )
        vid = render_card_video(card)
        self.assertEqual(vid.width, geo.total_w)
        self.assertEqual(vid.height, geo.total_h)
        self.assertGreaterEqual(vid.duration, 2)
        self.assertEqual(vid.data[4:8], b"ftyp")

        mp4_bytes = render_card_mp4(Card(title="Lyhyt MP4").add_text("Hei"))
        self.assertEqual(mp4_bytes[4:8], b"ftyp")

        with self.assertRaises(RuntimeError):
            render_card_video(card, ffmpeg_path="/nonexistent/ffmpeg-missing")

    def test_desktop_waifu_sprites_and_toggle(self) -> None:
        """All 4 Windows XP anime desktop waifu RGBA sprites exist and render cleanly with toggle."""
        for pose in VALID_WAIFU_POSES:
            sprite_path = WAIFU_ASSETS_DIR / f"{pose}.png"
            self.assertTrue(sprite_path.is_file(), f"Missing waifu sprite: {sprite_path}")
            with Image.open(sprite_path) as sp:
                self.assertEqual(sp.mode, "RGBA")
                self.assertGreater(sp.height, 100)

        card = Card(title="Waifu Testi", subtitle="Työpöytä").add_text("Hei!")
        with_waifu = self._assert_valid_png(render_card(card, theme=Theme(waifu_enabled=True)))
        without_waifu = self._assert_valid_png(render_card(card, theme=Theme(waifu_enabled=False)))
        self.assertEqual(with_waifu.size, without_waifu.size)
        # Disabling waifu visibly changes the right desktop region
        self.assertNotEqual(with_waifu.tobytes(), without_waifu.tobytes())

    def test_xp_soundtrack_synthesis_and_mp4_audio_toggle(self) -> None:
        """Windows XP CRT soundtrack synthesizes stereo WAV cues and muxes AAC into MP4."""
        import wave
        from bot.rendering.animator import _render_rgb_keyframes
        from bot.rendering.sound import SAMPLE_RATE, encode_wav_bytes, synthesize_xp_soundtrack

        def _make_photo(color: tuple[int, int, int]) -> bytes:
            buf = BytesIO()
            Image.new("RGB", (320, 240), color).save(buf, format="JPEG")
            return buf.getvalue()

        gallery_card = (
            Card(title="Äänitesti", subtitle="Kelikamerat", footer="P-iv-Botti")
            .set_badge("LIVE", BadgeColor.GREEN)
            .add_image_grid(
                [_make_photo((40, 100, 180)), _make_photo((180, 110, 50))],
                labels=["Kamera 1", "Kamera 2"],
            )
            .add_table(
                headers=["Klo", "Tila"],
                rows=[[f"{10 + i}:00", f"Rivi {i}"] for i in range(14)],
            )
        )
        scene, kfs, _frames, durs = _render_rgb_keyframes(
            gallery_card, Theme(), smooth_video=True
        )
        reps = [max(1, int(round(d * 24 / 1000.0))) for d in durs]
        starts, cum = [], 0
        for rep in reps:
            starts.append(cum / 24.0)
            cum += rep
        total_s = cum / 24.0

        stereo, events = synthesize_xp_soundtrack(
            kfs,
            starts,
            total_s,
            crt_enabled=scene.crt_enabled,
            is_error=False,
            waifu_enabled=True,
            screen_w=scene.geo.screen_w,
        )
        kinds = {e.kind for e in events}
        for expected in (
            "crt_degauss",
            "xp_startup",
            "mouse_down",
            "mouse_up",
            "xp_nav_click",
            "scroll_tick",
            "hdd_seek",
            "xp_tada",
            "waifu_uwu",
            "waifu_hai",
            "waifu_owo",
            "waifu_ehehe",
            "waifu_kyaa",
        ):
            self.assertIn(expected, kinds)

        # Waifu UwU/Nyaa/OwO vocals must be the loudest main events in the mix
        min_waifu_gain = min(e.gain for e in events if e.kind.startswith("waifu_"))
        max_bg_gain = max(e.gain for e in events if not e.kind.startswith("waifu_"))
        self.assertGreater(min_waifu_gain, max_bg_gain * 2.5)

        wav_bytes = encode_wav_bytes(stereo)
        self.assertEqual(wav_bytes[:4], b"RIFF")
        with wave.open(BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 2)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), SAMPLE_RATE)
            self.assertGreater(wf.getnframes(), SAMPLE_RATE)

        # Error card emits xp_error + waifu_error, and waifu_enabled=False silences waifu cues
        _stereo_err, err_events = synthesize_xp_soundtrack(
            kfs[:3],
            starts[:3],
            1.5,
            crt_enabled=True,
            is_error=True,
            waifu_enabled=True,
        )
        err_kinds = {e.kind for e in err_events}
        self.assertIn("xp_error", err_kinds)
        self.assertIn("waifu_error", err_kinds)

        _stereo_nowaifu, nowaifu_events = synthesize_xp_soundtrack(
            kfs,
            starts,
            total_s,
            crt_enabled=True,
            is_error=False,
            waifu_enabled=False,
        )
        self.assertFalse(any(e.kind.startswith("waifu_") for e in nowaifu_events))

        # MP4 includes AAC (mp4a) track when sound_enabled=True and omits it when False
        compact = Card(title="Ääni MP4").add_text("Hei!")
        with_sound = render_card_video(compact, Theme(sound_enabled=True))
        without_sound = render_card_video(compact, Theme(sound_enabled=False))
        self.assertIn(b"mp4a", with_sound.data)
        self.assertNotIn(b"mp4a", without_sound.data)

    def test_sound_assets_and_action_matching(self) -> None:
        """All neural waifu voice WAVs exist and action SFX match sleep, close, launch, and acrobatics."""
        import time
        from unittest.mock import patch

        from bot.rendering.animator import _prepare_performance
        from bot.rendering.desktop_state import DesktopState, DesktopWindowState
        from bot.rendering.sound import WAIFU_VOICES_DIR, _WAIFU_EVENT_KINDS, synthesize_xp_soundtrack

        for kind in _WAIFU_EVENT_KINDS:
            wav_path = WAIFU_VOICES_DIR / f"{kind}.wav"
            self.assertTrue(wav_path.is_file(), f"Missing waifu voice WAV: {wav_path}")

        card = Card(title="Sää • Tampere", subtitle="Hervanta").add_text("Kaikki toimii!")
        old_wins = [
            DesktopWindowState(app_id="mine", title="Minecraft", win_x=80, win_y=40, win_w=500, win_h=340),
            DesktopWindowState(app_id="mumble", title="Mumble", win_x=110, win_y=65, win_w=500, win_h=340),
            DesktopWindowState(app_id="telkkari", title="Telkkari", win_x=140, win_y=90, win_w=500, win_h=340),
        ]
        st = DesktopState(
            open_windows=old_wins,
            action_counter=0,
            waifu_x=650,
            waifu_facing="left",
            cursor_x=400,
            cursor_y=300,
            last_active=time.time() - 4 * 3600,
        )
        with patch("bot.rendering.animator.randrange", return_value=1):
            _r, scene, kfs, _p = _prepare_performance(card, Theme(), smooth_video=True, desktop_state=st)
        durs = [max(40, int(k.duration_ms)) for k in kfs]
        reps = [max(1, int(round(d * 24 / 1000.0))) for d in durs]
        starts, cum = [], 0
        for rep in reps:
            starts.append(cum / 24.0)
            cum += rep
        stereo, events = synthesize_xp_soundtrack(
            kfs,
            starts,
            cum / 24.0,
            crt_enabled=True,
            is_error=False,
            waifu_enabled=True,
            screen_w=scene.geo.screen_w,
        )
        kinds = {e.kind for e in events}
        for expected in (
            "sleep_breath",
            "waifu_sleep",
            "waifu_startled",
            "taskbar_click",
            "cursor_hover",
            "waifu_click",
            "window_close",
            "window_open",
            "xp_startup",
            "footstep",
            "waifu_whee",
            "acro_jump",
            "acro_whoosh",
            "acro_land",
            "bounce_boing",
            "waifu_nyaa",
            "waifu_ara",
            "waifu_mmm",
            "waifu_kyaa",
            "waifu_done",
        ):
            self.assertIn(expected, kinds, f"Missing matched sound event: {expected}")
        self.assertNotIn("mouse_move", kinds)
        min_waifu_gain = min(e.gain for e in events if e.kind.startswith("waifu_"))
        max_bg_gain = max(e.gain for e in events if not e.kind.startswith("waifu_"))
        self.assertGreater(min_waifu_gain, max_bg_gain * 2.5)
        self.assertGreater(float(abs(stereo).max()), 0.5)

    def test_sanitize_for_pil_and_icons(self) -> None:
        self.assertEqual(sanitize_for_pil("⚠️ Sää 🌡️ Lämpö -4.2°C • Tampere"), "Sää Lämpö -4.2°C • Tampere")
        self.assertEqual(sanitize_for_pil("↙ Lounas • äöåÄÖÅ"), "Lounas • äöåÄÖÅ")

        self.assertEqual(weather_icon_name(200, "11d"), "storm")
        self.assertEqual(weather_icon_name(500, "10d"), "rain")
        self.assertEqual(weather_icon_name(601, "13d"), "snow")
        self.assertEqual(weather_icon_name(741, "50d"), "fog")
        self.assertEqual(weather_icon_name(800, "01d"), "sun")
        self.assertEqual(weather_icon_name(800, "01n"), "moon")
        self.assertEqual(weather_icon_name(801, "02d"), "partly_cloudy")
        self.assertEqual(weather_icon_name(804, "04d"), "cloud")

        from PIL import ImageDraw
        canvas = Image.new("RGB", (100, 100), "#151821")
        draw = ImageDraw.Draw(canvas)
        with patch("PIL.ImageDraw.ImageDraw.rounded_rectangle") as mock_rounded:
            for name in (
                "sun", "moon", "cloud", "partly_cloudy", "rain", "snow",
                "storm", "fog", "live", "server", "voice", "warning", "info", "wind:225",
            ):
                draw_icon(draw, name, 50, 50, 40, "#38bdf8", "#f4f6fb")
            mock_rounded.assert_not_called()


if __name__ == "__main__":
    unittest.main()

