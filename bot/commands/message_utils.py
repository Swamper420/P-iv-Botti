from __future__ import annotations

import asyncio
import logging
from io import BytesIO
from pathlib import Path

from telegram import InputFile, Update

from bot.rendering.animator import render_card_gif, render_card_video
from bot.rendering.desktop_state import load_desktop_state, save_desktop_state
from bot.rendering.engine import render_card
from bot.rendering.models import XP_THEME, Card, Theme

LOGGER = logging.getLogger(__name__)


def _is_gif_bytes(data: bytes) -> bool:
    return data[:6] in (b"GIF87a", b"GIF89a")


def _is_mp4_bytes(data: bytes) -> bool:
    return len(data) >= 8 and data[4:8] == b"ftyp"


def _ensure_ext(filename: str, ext: str) -> str:
    stem = Path(filename).stem or "card"
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    return f"{stem}{clean_ext}"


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
) -> None:
    """Replies to update with an MP4 video, animated GIF, or static image.

    - MP4 payloads are delivered via ``reply_video(..., supports_streaming=True)``
      so users get full 24-bit color + play/pause and timeline scrubbing.
    - GIF payloads are delivered via ``reply_animation``.
    - Static images are delivered via ``reply_photo``.
    Falls back cleanly to ``fallback_text`` on upload errors.
    """
    message = update.effective_message
    if message is None:
        return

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
    when ``animated=False`` / ``video_format="png"``.
    """
    effective_theme = theme if theme is not None else XP_THEME
    fmt = (effective_theme.video_format or "mp4").strip().lower()
    if not effective_theme.animated or fmt == "png":
        img_bytes = await asyncio.to_thread(render_card, card, effective_theme)
        await reply_with_image(
            update=update,
            image=img_bytes,
            caption=caption,
            fallback_text=fallback_text,
            filename=_ensure_ext(filename, ".png"),
            max_reply_length=max_reply_length,
            parse_mode=parse_mode,
        )
        return

    if fmt == "mp4":
        chat_id = str(update.effective_chat.id) if update.effective_chat is not None else "default"
        desktop_state = await asyncio.to_thread(load_desktop_state, chat_id)
        try:
            rendered = await asyncio.to_thread(
                render_card_video,
                card,
                effective_theme,
                desktop_state=desktop_state,
            )
            if rendered.next_desktop_state is not None:
                await asyncio.to_thread(
                    save_desktop_state, chat_id, rendered.next_desktop_state
                )
            await reply_with_image(
                update=update,
                image=rendered.data,
                caption=caption,
                fallback_text=fallback_text,
                filename=_ensure_ext(filename, ".mp4"),
                max_reply_length=max_reply_length,
                parse_mode=parse_mode,
                video_width=rendered.width,
                video_height=rendered.height,
                video_duration=rendered.duration,
            )
            return
        except Exception as exc:
            LOGGER.warning("MP4 video render failed (%s); falling back to GIF.", exc)

    gif_bytes = await asyncio.to_thread(render_card_gif, card, effective_theme)
    await reply_with_image(
        update=update,
        image=gif_bytes,
        caption=caption,
        fallback_text=fallback_text,
        filename=_ensure_ext(filename, ".gif"),
        max_reply_length=max_reply_length,
        parse_mode=parse_mode,
    )
