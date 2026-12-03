from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Awaitable, Callable
from io import BytesIO
from typing import Any

from telegram import Document, InputFile, Message, PhotoSize, Update
from telegram.constants import ChatAction
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from bot.commands.common import command_handler
from bot.commands.message_utils import REPLY_TO_IMAGE, message_image, reply_in_chunks
from bot.commands.puhekuva_logic import get_pose_model, render_talking_face
from bot.commands.tts_logic import (
    parse_tts_command,
    reencode_audio_for_telegram,
    synthesize_speech,
)
from bot.config import BotConfig
from bot.faces import get_face_analyzer

LOGGER = logging.getLogger(__name__)

COMMAND_USAGE = "*ääni* puhuu: <teksti> [kuva tai vastaus kuvaan] (kuvan naama puhuu)"

_PUHUU_REGEX = r"(?i)^\s*!?(?:[^\n:]+\s+)?puhuu(?:\s+selkeästi)?:"
_NO_FACE_NOTE = "Kuvasta ei löytynyt kasvoja, joten tässä pelkkä ääni."
_RENDER_FAILED_NOTE = "Puhuvan kuvan teko epäonnistui, joten tässä pelkkä ääni."


def _extract_request(message: Any) -> tuple[PhotoSize | Document, str] | None:
    """The picture to animate and the `x puhuu: ...` command text."""
    caption = getattr(message, "caption", None)
    image = message_image(message)
    if image is not None and isinstance(caption, str) and re.match(_PUHUU_REGEX, caption):
        return image, caption

    text = getattr(message, "text", None)
    reply_image = message_image(getattr(message, "reply_to_message", None))
    if reply_image is not None and isinstance(text, str) and re.match(_PUHUU_REGEX, text):
        return reply_image, text
    return None


async def _reply_voice(
    message: Message, audio_bytes: bytes, config: BotConfig, caption: str
) -> None:
    if config.tts.reencode_audio:
        audio_bytes = await reencode_audio_for_telegram(
            audio_bytes,
            ffmpeg_path=config.tts.ffmpeg_path,
            sample_rate=config.tts.audio_sample_rate,
            channels=config.tts.audio_channels,
            bitrate=config.tts.audio_bitrate,
            timeout_seconds=config.tts.timeout_seconds,
        )
    await message.reply_voice(
        voice=InputFile(BytesIO(audio_bytes), filename="speech.ogg"), caption=caption
    )


def _build_handler(
    config: BotConfig,
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    @command_handler(config)
    async def handle_puhekuva(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None:
            return
        request = _extract_request(message)
        if request is None:
            return
        image, command_text = request
        is_match, voice, text = parse_tts_command(command_text)
        if not is_match:
            return
        if not text:
            await reply_in_chunks(
                update,
                "Käyttö: [ääni] puhuu: <teksti> kuvan kuvatekstinä tai vastauksena kuvaan.",
                config.max_reply_length,
            )
            return

        cfg = config.puhekuva
        image_bytes = b""
        too_large = (image.file_size or 0) > cfg.max_image_bytes
        if not too_large:
            tg_file = await context.bot.get_file(image.file_id)
            image_bytes = bytes(await tg_file.download_as_bytearray())
            too_large = len(image_bytes) > cfg.max_image_bytes
        if too_large:
            await reply_in_chunks(
                update, "Kuva on liian suuri käsittelyyn.", config.max_reply_length
            )
            return

        if update.effective_chat is not None:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.RECORD_VIDEO
            )

        try:
            audio_bytes = await synthesize_speech(
                base_url=config.tts.base_url,
                text=text,
                voice=voice,
                fmt=config.tts.format,
                language=config.tts.language,
                speed=config.tts.speed,
                num_step=config.tts.num_step,
                guidance_scale=config.tts.guidance_scale,
                timeout_seconds=config.tts.timeout_seconds,
            )
        except Exception:
            LOGGER.exception("puhekuva: speech synthesis failed")
            audio_bytes = b""
        if not audio_bytes:
            await reply_in_chunks(update, config.tts.error_message, config.max_reply_length)
            return

        note = _NO_FACE_NOTE
        try:
            video = await asyncio.to_thread(
                render_talking_face,
                image_bytes,
                audio_bytes,
                face_analyzer_loader=lambda: get_face_analyzer(
                    cfg.face_model_name,
                    cfg.face_model_root,
                    cfg.face_det_size,
                    cfg.face_det_threshold,
                ),
                pose_model_loader=(
                    (lambda: get_pose_model(cfg.pose_model_name))
                    if cfg.pose_model_name
                    else None
                ),
                pose_confidence=cfg.pose_confidence_threshold,
                text=text,
                fps=cfg.fps,
                max_output_dimension=cfg.max_output_dimension,
                max_duration_seconds=cfg.max_duration_seconds,
                mouth_scale=cfg.mouth_scale,
                body_scale=cfg.body_scale,
                limb_scale=cfg.limb_scale,
                ffmpeg_path=cfg.ffmpeg_path,
                video_crf=cfg.video_crf,
                audio_bitrate=cfg.audio_bitrate,
                timeout_seconds=cfg.render_timeout_seconds,
            )
        except Exception:
            LOGGER.exception("puhekuva: talking face rendering failed")
            video, note = None, _RENDER_FAILED_NOTE

        if video is not None:
            try:
                await message.reply_video(
                    video=InputFile(BytesIO(video.data), filename="puhe.mp4"),
                    width=video.width,
                    height=video.height,
                    duration=max(1, math.ceil(video.duration_seconds)),
                    supports_streaming=True,
                )
                return
            except Exception:
                LOGGER.exception("puhekuva: sending the video failed")
                note = _RENDER_FAILED_NOTE

        try:
            await _reply_voice(message, audio_bytes, config, note)
        except Exception:
            LOGGER.exception("puhekuva: sending the voice fallback failed")
            await reply_in_chunks(update, config.tts.error_message, config.max_reply_length)

    return handle_puhekuva


def register(application: Application, config: BotConfig) -> None:
    application.add_handler(
        MessageHandler(
            ((filters.PHOTO | filters.Document.IMAGE) & filters.CaptionRegex(_PUHUU_REGEX))
            | (REPLY_TO_IMAGE & filters.Regex(_PUHUU_REGEX)),
            _build_handler(config),
        )
    )
