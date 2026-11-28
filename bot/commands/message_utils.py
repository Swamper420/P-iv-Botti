from __future__ import annotations

import asyncio
import logging
from io import BytesIO
from pathlib import Path

from telegram import InputFile, Update

from bot.rendering.animator import render_card_gif
from bot.rendering.engine import render_card
from bot.rendering.models import XP_THEME, Card, Theme

LOGGER = logging.getLogger(__name__)


def _is_gif_bytes(data: bytes) -> bool:
    return data[:6] in (b"GIF87a", b"GIF89a")


def _ensure_gif_filename(filename: str) -> str:
    stem = Path(filename).stem or "card"
    return f"{stem}.gif"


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
) -> None:
    """Replies to update with an image or animated GIF.

    GIF payloads are delivered via Telegram ``reply_animation`` so they loop
    inline; static images are delivered via ``reply_photo``. Falls back cleanly
    to ``fallback_text`` on upload errors.
    """
    message = update.effective_message
    if message is None:
        return

    if isinstance(image, (bytes, bytearray)):
        raw_head = bytes(image[:6])
        bio = BytesIO(image)
    else:
        bio = image
        bio.seek(0)
        raw_head = bio.read(6)
    bio.seek(0)

    is_gif = _is_gif_bytes(raw_head)
    effective_name = _ensure_gif_filename(filename) if is_gif else filename
    media_file = InputFile(bio, filename=effective_name)

    try:
        if is_gif:
            await message.reply_animation(
                animation=media_file, caption=caption, parse_mode=parse_mode
            )
        else:
            await message.reply_photo(
                photo=media_file, caption=caption, parse_mode=parse_mode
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
    filename: str = "card.gif",
    max_reply_length: int = 5000,
    parse_mode: str | None = None,
) -> None:
    """Renders a card asynchronously (as an animated 4:3 CRT GIF by default) and replies."""
    effective_theme = theme if theme is not None else XP_THEME
    if effective_theme.animated:
        img_bytes = await asyncio.to_thread(render_card_gif, card, effective_theme)
        out_name = _ensure_gif_filename(filename)
    else:
        img_bytes = await asyncio.to_thread(render_card, card, effective_theme)
        out_name = filename

    await reply_with_image(
        update=update,
        image=img_bytes,
        caption=caption,
        fallback_text=fallback_text,
        filename=out_name,
        max_reply_length=max_reply_length,
        parse_mode=parse_mode,
    )
