from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Any

from telegram import Document, InputFile, Message, PhotoSize, Update
from telegram.ext import filters

LOGGER = logging.getLogger(__name__)


def _is_gif_bytes(data: bytes) -> bool:
    return data[:6] in (b"GIF87a", b"GIF89a")


def _is_mp4_bytes(data: bytes) -> bool:
    return len(data) >= 8 and data[4:8] == b"ftyp"


def _ensure_ext(filename: str, ext: str) -> str:
    stem = Path(filename).stem or "media"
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
    disable_web_page_preview: bool | None = None,
) -> None:
    message = update.effective_message
    if message is None:
        return

    kwargs: dict[str, object] = {}
    if parse_mode:
        kwargs["parse_mode"] = parse_mode
    if disable_web_page_preview is not None:
        kwargs["disable_web_page_preview"] = disable_web_page_preview

    for chunk in split_message(reply, max_reply_length):
        if kwargs:
            await message.reply_text(chunk, **kwargs)
        else:
            await message.reply_text(chunk)


async def reply_with_image(
    update: Update,
    image: bytes | bytearray | BytesIO,
    caption: str | None = None,
    fallback_text: str | None = None,
    filename: str = "image.png",
    max_reply_length: int = 5000,
    parse_mode: str | None = None,
    *,
    video_width: int | None = None,
    video_height: int | None = None,
    video_duration: int | None = None,
) -> bool:
    """Replies to update with an MP4 video, animated GIF, or static image.

    Falls back cleanly to ``fallback_text`` on upload errors.
    Returns True only when the media itself was delivered.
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
