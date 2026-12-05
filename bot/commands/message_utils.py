from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from weakref import WeakValueDictionary

from typing import Any

from telegram import Document, InputFile, Message, PhotoSize, Update
from telegram.ext import filters

from bot.rendering.animator import (
    RenderedVideo,
    render_card_animation,
    render_card_still,
    render_card_video,
)
from bot.rendering.desktop_state import DesktopState, load_desktop_state, save_desktop_state
from bot.rendering.models import XP_THEME, Card, Theme

LOGGER = logging.getLogger(__name__)

# One desktop per chat: commands sent at the same time must use it one after another
_DESKTOP_LOCKS: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

_MEDIA_EXTENSIONS = {"video/mp4": ".mp4", "image/gif": ".gif", "image/png": ".png"}


def _is_gif_bytes(data: bytes) -> bool:
    return data[:6] in (b"GIF87a", b"GIF89a")


def _is_mp4_bytes(data: bytes) -> bool:
    return len(data) >= 8 and data[4:8] == b"ftyp"


def _ensure_ext(filename: str, ext: str) -> str:
    stem = Path(filename).stem or "card"
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    return f"{stem}{clean_ext}"


def message_image(message: Any) -> PhotoSize | Document | None:
    """The picture of a message: its largest photo size, or an image sent as a file."""
    photos = getattr(message, "photo", None)
    if photos:
        return photos[-1]
    document = getattr(message, "document", None)
    mime_type = getattr(document, "mime_type", None)
    if isinstance(mime_type, str) and mime_type.startswith("image/"):
        return document
    return None


class _ReplyToImageFilter(filters.MessageFilter):
    def filter(self, message: Message) -> bool:
        return message_image(message.reply_to_message) is not None


# Messages that answer a picture (photo or image file)
REPLY_TO_IMAGE = _ReplyToImageFilter(name="REPLY_TO_IMAGE")


def split_message(text: str, max_length: int = 5000) -> list[str]:
    if max_length <= 0:
        raise ValueError("max_length must be positive")

    if not text:
        return []

    return [text[i : i + max_length] for i in range(0, len(text), max_length)]


async def reply_in_chunks(
    update: Update,
    reply: str,
    max_reply_length: int,
    parse_mode: str | None = None,
) -> None:
    message = update.effective_message
    if message is None:
        return

    for chunk in split_message(reply, max_reply_length):
        if parse_mode:
            await message.reply_text(chunk, parse_mode=parse_mode)
        else:
            await message.reply_text(chunk)


async def reply_with_image(
    update: Update,
    image: bytes | bytearray | BytesIO,
    caption: str | None = None,
    fallback_text: str | None = None,
    filename: str = "card.png",
    max_reply_length: int = 5000,
    parse_mode: str | None = None,
    *,
    video_width: int | None = None,
    video_height: int | None = None,
    video_duration: int | None = None,
) -> bool:
    """Replies to update with an MP4 video, animated GIF, or static image.

    - MP4 payloads are delivered via ``reply_video(..., supports_streaming=True)``
      so users get full 24-bit color + play/pause and timeline scrubbing.
    - GIF payloads are delivered via ``reply_animation``.
    - Static images are delivered via ``reply_photo``.
    Falls back cleanly to ``fallback_text`` on upload errors.
    Returns True only when the picture itself was delivered.
    """
    message = update.effective_message
    if message is None:
        return False

    if isinstance(image, (bytes, bytearray)):
        raw_head = bytes(image[:12])
        bio = BytesIO(image)
    else:
        bio = image
        bio.seek(0)
        raw_head = bio.read(12)
    bio.seek(0)

    is_mp4 = _is_mp4_bytes(raw_head)
    is_gif = _is_gif_bytes(raw_head)

    try:
        if is_mp4:
            video_file = InputFile(bio, filename=_ensure_ext(filename, ".mp4"))
            kwargs: dict[str, object] = {
                "video": video_file,
                "caption": caption,
                "parse_mode": parse_mode,
                "supports_streaming": True,
            }
            if video_width is not None:
                kwargs["width"] = video_width
            if video_height is not None:
                kwargs["height"] = video_height
            if video_duration is not None:
                kwargs["duration"] = video_duration
            await message.reply_video(**kwargs)
        elif is_gif:
            anim_file = InputFile(bio, filename=_ensure_ext(filename, ".gif"))
            await message.reply_animation(
                animation=anim_file, caption=caption, parse_mode=parse_mode
            )
        else:
            photo_file = InputFile(bio, filename=filename)
            await message.reply_photo(
                photo=photo_file, caption=caption, parse_mode=parse_mode
            )
    except Exception as exc:
        LOGGER.warning("Failed to send media reply (%s). Falling back to text.", exc)
        text_to_send = fallback_text or caption
        if text_to_send:
            await reply_in_chunks(
                update,
                text_to_send,
                max_reply_length=max_reply_length,
                parse_mode=parse_mode,
            )
        else:
            raise
        return False
    return True


def _render_card_media(card: Card, theme: Theme, desktop_state: DesktopState) -> RenderedVideo:
    """Render the best configured format (MP4, else GIF, or a static PNG)."""
    fmt = (theme.video_format or "mp4").strip().lower()
    if not theme.animated or fmt == "png":
        return render_card_still(card, theme, desktop_state=desktop_state)
    if fmt == "mp4":
        try:
            return render_card_video(card, theme, desktop_state=desktop_state)
        except Exception as exc:
            LOGGER.warning("MP4 video render failed (%s); falling back to GIF.", exc)
    return render_card_animation(card, theme, desktop_state=desktop_state)


async def reply_with_desktop_card(
    update: Update,
    build_card: Callable[[DesktopState], tuple[Card, str]],
    theme: Theme | None = None,
    caption: str | None = None,
    filename: str = "card.mp4",
    max_reply_length: int = 5000,
    parse_mode: str | None = None,
) -> None:
    """Like ``reply_with_card``, but builds the Card from the chat's locked DesktopState."""
    effective_theme = theme if theme is not None else XP_THEME
    chat_id = str(update.effective_chat.id) if update.effective_chat is not None else "default"
    lock = _DESKTOP_LOCKS.setdefault(chat_id, asyncio.Lock())
    async with lock:
        desktop_state = await asyncio.to_thread(load_desktop_state, chat_id)
        card, fallback_text = build_card(desktop_state)
        rendered = await asyncio.to_thread(_render_card_media, card, effective_theme, desktop_state)
        is_video = rendered.mime_type == "video/mp4"
        delivered = await reply_with_image(
            update=update,
            image=rendered.data,
            caption=caption,
            fallback_text=fallback_text,
            filename=_ensure_ext(filename, _MEDIA_EXTENSIONS[rendered.mime_type]),
            max_reply_length=max_reply_length,
            parse_mode=parse_mode,
            video_width=rendered.width if is_video else None,
            video_height=rendered.height if is_video else None,
            video_duration=rendered.duration if is_video else None,
        )
        if delivered and rendered.next_desktop_state is not None:
            try:
                await asyncio.to_thread(save_desktop_state, chat_id, rendered.next_desktop_state)
            except OSError as exc:
                LOGGER.warning("Could not persist desktop of chat %s: %s", chat_id, exc)


async def reply_with_card(
    update: Update,
    card: Card,
    theme: Theme | None = None,
    caption: str | None = None,
    fallback_text: str | None = None,
    filename: str = "card.mp4",
    max_reply_length: int = 5000,
    parse_mode: str | None = None,
) -> None:
    """Renders a card asynchronously as an HD 4:3 Windows XP CRT video (MP4) and replies.

    Automatically falls back to GIF if ``ffmpeg`` is unavailable, or static PNG
    when ``animated=False`` / ``video_format="png"``. Every format continues from the
    chat's persistent desktop and leaves its result there.
    """
    effective_theme = theme if theme is not None else XP_THEME
    chat_id = str(update.effective_chat.id) if update.effective_chat is not None else "default"
    lock = _DESKTOP_LOCKS.setdefault(chat_id, asyncio.Lock())
    async with lock:
        desktop_state = await asyncio.to_thread(load_desktop_state, chat_id)
        rendered = await asyncio.to_thread(_render_card_media, card, effective_theme, desktop_state)
        is_video = rendered.mime_type == "video/mp4"
        delivered = await reply_with_image(
            update=update,
            image=rendered.data,
            caption=caption,
            fallback_text=fallback_text,
            filename=_ensure_ext(filename, _MEDIA_EXTENSIONS[rendered.mime_type]),
            max_reply_length=max_reply_length,
            parse_mode=parse_mode,
            video_width=rendered.width if is_video else None,
            video_height=rendered.height if is_video else None,
            video_duration=rendered.duration if is_video else None,
        )
        # The desktop only moves on when the chat has actually seen it move
        if delivered and rendered.next_desktop_state is not None:
            try:
                await asyncio.to_thread(save_desktop_state, chat_id, rendered.next_desktop_state)
            except OSError as exc:
                LOGGER.warning("Could not persist desktop of chat %s: %s", chat_id, exc)
