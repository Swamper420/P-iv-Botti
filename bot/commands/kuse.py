from __future__ import annotations

from collections.abc import Awaitable, Callable

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from bot.commands.common import command_handler
from bot.commands.kuse_logic import build_kuse_card, parse_kuse_command
from bot.commands.message_utils import reply_with_desktop_card
from bot.config import BotConfig
from bot.rendering import theme_from_config

COMMAND_USAGE = "!kuse"


def _build_handler(
    config: BotConfig,
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    @command_handler(config)
    async def handle_kuse(
        update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        message = update.effective_message
        if message is None or not message.text:
            return

        if not parse_kuse_command(message.text):
            return

        if update.effective_chat is not None:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.UPLOAD_VIDEO
            )

        await reply_with_desktop_card(
            update,
            build_card=build_kuse_card,
            theme=theme_from_config(config.rendering),
            filename="kuse.mp4",
            max_reply_length=config.max_reply_length,
        )

    return handle_kuse


def register(application: Application, config: BotConfig) -> None:
    application.add_handler(
        MessageHandler(
            filters.Regex(r"(?i)^\s*!kuse(?:\s+.*|$)"),
            _build_handler(config),
        )
    )
