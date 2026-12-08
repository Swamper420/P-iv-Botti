from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from io import BytesIO

from telegram import InputFile, InputMediaPhoto, Update
from telegram.constants import ChatAction
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from bot.commands.common import command_handler
from bot.commands.message_utils import reply_in_chunks, reply_with_image
from bot.commands.weather_logic import (
    format_weather_error_html,
    format_weather_html,
    get_cam_display_frames,
    get_openweather_details,
    get_weather_cam_details,
    parse_weather_camera_location,
)
from bot.config import BotConfig

COMMAND_USAGE = "!sääkuva <kaupunki> [kulma]"

LOGGER = logging.getLogger(__name__)


def _safe_filename(camera_id: str | None, fallback: str = "saakuva") -> str:
    if camera_id:
        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", camera_id).strip("_")
        if cleaned:
            return f"saakuva-{cleaned}.jpg"
    safe_query = re.sub(r"[^A-Za-z0-9_-]+", "_", fallback).strip("_")
    if safe_query:
        return f"saakuva-{safe_query}.jpg"
    return "saakuva.jpg"


def _display_query(location: str, angle: int | None) -> str:
    if angle is not None:
        return f"{location} {angle}"
    return location


def _build_handler(
    config: BotConfig,
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    @command_handler(config)
    async def handle_weather(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None:
            return

        matched, location, angle = parse_weather_camera_location(message.text)
        if not matched:
            return

        if not location:
            await reply_in_chunks(
                update,
                "<b>Käyttö:</b> <code>!sääkuva &lt;kaupunki&gt; [kulma]</code>\n"
                "<i>Esim. <code>!sääkuva Helsinki</code> tai <code>!sääkuva Helsinki 2</code></i>",
                config.max_reply_length,
                parse_mode="HTML",
            )
            return

        if update.effective_chat is not None:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.UPLOAD_PHOTO
            )

        # Fetch camera(s) + weather in parallel (both are blocking urllib calls).
        cam_result, weather_info = await asyncio.gather(
            asyncio.to_thread(
                get_weather_cam_details, location, config.weather, angle
            ),
            asyncio.to_thread(get_openweather_details, location, config.weather),
        )

        query_for_text = _display_query(location, angle)

        if cam_result.image_bytes is None and weather_info is None:
            error_text = cam_result.error or "Sijaintia ei löytynyt"
            await reply_in_chunks(
                update,
                format_weather_error_html(error_text, query_for_text),
                config.max_reply_length,
                parse_mode="HTML",
            )
            return

        report_html = format_weather_html(
            location, cam=cam_result, weather=weather_info
        )
        frames = get_cam_display_frames(cam_result)

        if len(frames) > 1:
            try:
                media = [
                    InputMediaPhoto(
                        media=InputFile(
                            BytesIO(frame.image_bytes),
                            filename=_safe_filename(frame.camera_id, query_for_text),
                        ),
                        caption=report_html if idx == 0 else None,
                        parse_mode="HTML" if idx == 0 else None,
                    )
                    for idx, frame in enumerate(frames)
                ]
                await message.reply_media_group(media=media)
                return
            except Exception:
                LOGGER.exception(
                    "Weather media group failed, falling back to single photo"
                )

        if frames:
            await reply_with_image(
                update,
                image=frames[0].image_bytes,
                caption=report_html,
                fallback_text=report_html,
                filename=_safe_filename(frames[0].camera_id, query_for_text),
                max_reply_length=config.max_reply_length,
                parse_mode="HTML",
            )
        else:
            await reply_in_chunks(
                update,
                report_html,
                config.max_reply_length,
                parse_mode="HTML",
            )

    return handle_weather


def register(application: Application, config: BotConfig) -> None:
    application.add_handler(
        MessageHandler(
            filters.Regex(r"(?i)^\s*!(?:sääkuva|saakuva)(?:\s|$)"),
            _build_handler(config),
        )
    )
