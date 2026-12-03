from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from io import BytesIO

from telegram import InputFile, Update
from telegram.constants import ChatAction
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from bot.commands.common import command_handler
from bot.commands.message_utils import REPLY_TO_IMAGE, reply_in_chunks
from bot.commands.tts_logic import (
    extract_voice_ids,
    format_voices_list,
    is_voices_command,
    list_voices,
    parse_tts_command,
    reencode_audio_for_telegram,
    synthesize_speech,
)
from bot.config import BotConfig

LOGGER = logging.getLogger(__name__)

COMMAND_USAGE = "*ääni* puhuu: <teksti> | puhuu: <teksti> | *ääni* puhuu selkeästi: <teksti> | !äänet"

_PUHUU_REGEX = r"(?i)^\s*!?(?:[^\n:]+\s+)?puhuu(?:\s+selkeästi)?:"
_VOICES_REGEX = r"(?i)^\s*!(?:äänet|aanet)\b"


def _build_handler(
    config: BotConfig,
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    @command_handler(config)
    async def handle_tts(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None or not message.text:
            return

        if is_voices_command(message.text):
            try:
                voices_data = await list_voices(
                    base_url=config.tts.base_url,
                    timeout_seconds=config.tts.timeout_seconds,
                )
                voice_ids = extract_voice_ids(voices_data)
                response_text = format_voices_list(voice_ids)
            except Exception:
                LOGGER.exception("Error fetching available voices")
                response_text = "Virhe haettaessa ääniä."
            await reply_in_chunks(update, response_text, config.max_reply_length)
            return

        is_match, voice, text = parse_tts_command(message.text)
        if not is_match:
            return

        if not text:
            await reply_in_chunks(
                update,
                "Käyttö: [ääni] puhuu: <teksti>\nEsimerkki: Matti puhuu: Terve maailma!",
                config.max_reply_length,
            )
            return

        if update.effective_chat is not None:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.RECORD_VOICE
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
            if not audio_bytes:
                LOGGER.error("TTS synthesis returned empty audio bytes.")
                await reply_in_chunks(
                    update, config.tts.error_message, config.max_reply_length
                )
                return

            if config.tts.reencode_audio:
                audio_bytes = await reencode_audio_for_telegram(
                    audio_bytes,
                    ffmpeg_path=config.tts.ffmpeg_path,
                    sample_rate=config.tts.audio_sample_rate,
                    channels=config.tts.audio_channels,
                    bitrate=config.tts.audio_bitrate,
                    timeout_seconds=config.tts.timeout_seconds,
                )

            voice_file = InputFile(BytesIO(audio_bytes), filename="speech.ogg")
            await message.reply_voice(voice=voice_file)
        except Exception:
            LOGGER.exception("Error during TTS speech synthesis")
            await reply_in_chunks(
                update, config.tts.error_message, config.max_reply_length
            )

    return handle_tts


def register(application: Application, config: BotConfig) -> None:
    application.add_handler(
        MessageHandler(
            # "x puhuu:" in answer to a picture makes the picture talk (puhekuva)
            (filters.Regex(_PUHUU_REGEX) & ~REPLY_TO_IMAGE) | filters.Regex(_VOICES_REGEX),
            _build_handler(config),
        )
    )

