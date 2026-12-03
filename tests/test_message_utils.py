from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from bot.commands.message_utils import (
    reply_in_chunks,
    reply_with_card,
    reply_with_image,
    split_message,
)
from bot.rendering import Card, Theme
from bot.rendering.desktop_state import DesktopState, load_desktop_state, save_desktop_state


class MessageUtilsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # Never touch the real storage/ from tests
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state_path = Path(tmp.name) / "desktop_state.json"
        for name, func in (("load_desktop_state", load_desktop_state), ("save_desktop_state", save_desktop_state)):
            patcher = patch(
                f"bot.commands.message_utils.{name}",
                side_effect=lambda *args, _func=func: _func(*args, state_path=self.state_path),
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _chat_update(chat_id: int = 7) -> MagicMock:
        update = MagicMock()
        update.effective_chat.id = chat_id
        update.effective_message.reply_photo = AsyncMock()
        update.effective_message.reply_text = AsyncMock()
        return update

    async def test_static_cards_share_one_desktop_and_parallel_commands_queue_up(self) -> None:
        update = self._chat_update()
        theme = Theme(animated=False)
        await asyncio.gather(
            reply_with_card(update, Card(title="Minecraft Palvelimet").add_text("a"), theme=theme),
            reply_with_card(update, Card(title="Mumble").add_text("b"), theme=theme),
        )
        state = load_desktop_state("7", state_path=self.state_path)
        self.assertEqual({w.app_id for w in state.open_windows}, {"mine", "mumble"})
        self.assertEqual(state.action_counter, 2)

    async def test_desktop_is_not_advanced_when_upload_fails(self) -> None:
        update = self._chat_update()
        update.effective_message.reply_photo = AsyncMock(side_effect=RuntimeError("timeout"))
        await reply_with_card(
            update, Card(title="Mumble").add_text("b"), theme=Theme(animated=False), fallback_text="teksti"
        )
        update.effective_message.reply_text.assert_awaited_once()
        self.assertEqual(load_desktop_state("7", state_path=self.state_path), DesktopState())

    def test_split_message_under_limit(self) -> None:
        self.assertEqual(split_message("hello", 5), ["hello"])

    def test_split_message_over_limit(self) -> None:
        self.assertEqual(split_message("abcdefghij", 4), ["abcd", "efgh", "ij"])

    def test_split_message_rejects_non_positive_limit(self) -> None:
        with self.assertRaises(ValueError):
            split_message("hello", 0)

    async def test_reply_in_chunks_sends_text(self) -> None:
        update = MagicMock()
        update.effective_message.reply_text = AsyncMock()
        await reply_in_chunks(update, "hello world", max_reply_length=5)
        self.assertEqual(update.effective_message.reply_text.call_count, 3)

    async def test_reply_with_image_success(self) -> None:
        update = MagicMock()
        update.effective_message.reply_photo = AsyncMock()

        dummy_png = b"\x89PNG\r\n\x1a\nfake_image_data"
        await reply_with_image(update, dummy_png, caption="Test Caption")

        update.effective_message.reply_photo.assert_awaited_once()
        call_kwargs = update.effective_message.reply_photo.call_args.kwargs
        self.assertEqual(call_kwargs["caption"], "Test Caption")

    async def test_reply_with_image_fallback_on_error(self) -> None:
        update = MagicMock()
        update.effective_message.reply_photo = AsyncMock(side_effect=RuntimeError("Upload failed"))
        update.effective_message.reply_text = AsyncMock()

        dummy_png = b"\x89PNG\r\n\x1a\nfake_image_data"
        await reply_with_image(
            update,
            dummy_png,
            fallback_text="Fallback text message",
            max_reply_length=100,
        )

        update.effective_message.reply_photo.assert_awaited_once()
        update.effective_message.reply_text.assert_awaited_once_with("Fallback text message")

    async def test_reply_with_image_raises_without_fallback(self) -> None:
        update = MagicMock()
        update.effective_message.reply_photo = AsyncMock(side_effect=RuntimeError("Upload failed"))

        dummy_png = b"\x89PNG\r\n\x1a\nfake_image_data"
        with self.assertRaises(RuntimeError):
            await reply_with_image(update, dummy_png)

    async def test_reply_with_image_routes_mp4_to_video(self) -> None:
        update = MagicMock()
        update.effective_message.reply_video = AsyncMock()
        update.effective_message.reply_animation = AsyncMock()
        update.effective_message.reply_photo = AsyncMock()

        dummy_mp4 = b"\x00\x00\x00\x20ftypisomfake_mp4_data"
        await reply_with_image(
            update,
            dummy_mp4,
            caption="Video",
            filename="test.png",
            video_width=960,
            video_height=780,
            video_duration=6,
        )

        update.effective_message.reply_video.assert_awaited_once()
        update.effective_message.reply_animation.assert_not_awaited()
        update.effective_message.reply_photo.assert_not_awaited()
        call_kwargs = update.effective_message.reply_video.call_args.kwargs
        self.assertEqual(call_kwargs["caption"], "Video")
        self.assertEqual(call_kwargs["video"].filename, "test.mp4")
        self.assertTrue(call_kwargs["supports_streaming"])
        self.assertEqual(call_kwargs["width"], 960)
        self.assertEqual(call_kwargs["height"], 780)
        self.assertEqual(call_kwargs["duration"], 6)

    async def test_reply_with_image_routes_gif_to_animation(self) -> None:
        update = MagicMock()
        update.effective_message.reply_animation = AsyncMock()
        update.effective_message.reply_photo = AsyncMock()

        dummy_gif = b"GIF89a\x01\x00\x01\x00fake_gif_data"
        await reply_with_image(update, dummy_gif, caption="Anim", filename="test.png")

        update.effective_message.reply_animation.assert_awaited_once()
        update.effective_message.reply_photo.assert_not_awaited()
        call_kwargs = update.effective_message.reply_animation.call_args.kwargs
        self.assertEqual(call_kwargs["caption"], "Anim")
        self.assertEqual(call_kwargs["animation"].filename, "test.gif")

    async def test_reply_with_card_sends_mp4_video_by_default(self) -> None:
        update = MagicMock()
        update.effective_message.reply_video = AsyncMock()
        update.effective_message.reply_animation = AsyncMock()
        update.effective_message.reply_photo = AsyncMock()

        card = Card(title="Testikortti").add_text("Sisältöä")
        await reply_with_card(update, card, caption="Otsikko")

        update.effective_message.reply_video.assert_awaited_once()
        update.effective_message.reply_animation.assert_not_awaited()
        update.effective_message.reply_photo.assert_not_awaited()
        call_kwargs = update.effective_message.reply_video.call_args.kwargs
        self.assertTrue(call_kwargs["supports_streaming"])
        self.assertEqual(call_kwargs["width"], 960)

    async def test_reply_with_card_falls_back_to_gif_if_ffmpeg_fails(self) -> None:
        update = MagicMock()
        update.effective_message.reply_video = AsyncMock()
        update.effective_message.reply_animation = AsyncMock()

        card = Card(title="Fallback").add_text("Sisältöä")
        with patch(
            "bot.commands.message_utils.render_card_video",
            side_effect=RuntimeError("ffmpeg missing"),
        ):
            await reply_with_card(update, card, caption="Otsikko")

        update.effective_message.reply_video.assert_not_awaited()
        update.effective_message.reply_animation.assert_awaited_once()

    async def test_reply_with_card_static_png_when_not_animated(self) -> None:
        update = MagicMock()
        update.effective_message.reply_video = AsyncMock()
        update.effective_message.reply_animation = AsyncMock()
        update.effective_message.reply_photo = AsyncMock()

        card = Card(title="Staattinen").add_text("Sisältöä")
        await reply_with_card(update, card, theme=Theme(animated=False), filename="static.png")

        update.effective_message.reply_photo.assert_awaited_once()
        update.effective_message.reply_video.assert_not_awaited()
        update.effective_message.reply_animation.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
