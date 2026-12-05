from __future__ import annotations

from collections.abc import Awaitable, Callable

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from bot.commands.common import command_handler
from bot.commands.message_utils import reply_with_desktop_card
from bot.commands.syota_logic import build_syota_card, parse_syota_command
from bot.config import BotConfig
from bot.rendering import theme_from_config

COMMAND_USAGE = "!syötä [ruoka]"


def _build_handler(
    config: BotConfig,
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    @command_handler(config)
    async def handle_syota(
        update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        message = update.effective_message
        if message is None or not message.text:
            return

        matched, food = parse_syota_command(message.text)
        if not matched:
            return

        if update.effective_chat is not None:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.UPLOAD_VIDEO
            )

        await reply_with_desktop_card(
            update,
            build_card=lambda state: build_syota_card(state, food=food),
            theme=theme_from_config(config.rendering),
            filename="syota.mp4",
            max_reply_length=config.max_reply_length,
        )

    return handle_syota


def register(application: Application, config: BotConfig) -> None:
    application.add_handler(
        MessageHandler(
            filters.Regex(r"(?i)^\s*!sy[öo]t[äa](?:\s+.*|$)"),
            _build_handler(config),
        )
    )
