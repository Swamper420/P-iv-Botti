from __future__ import annotations

from collections.abc import Awaitable, Callable

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from bot.commands.common import command_handler
from bot.commands.message_utils import reply_in_chunks, reply_with_card
from bot.commands.mumina_logic import (
    MuminaClient,
    handle_mumina_card_command,
    parse_mumina_command,
)
from bot.config import BotConfig
from bot.rendering import theme_from_config

COMMAND_USAGE = "!mumina | !mumina <käyttäjä>"


def _build_handler(
    config: BotConfig, client: MuminaClient
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    @command_handler(config)
    async def handle_mumina(
        update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        message = update.effective_message
        if message is None or not message.text:
            return

        is_match, _, _ = parse_mumina_command(message.text)
        if not is_match:
            return

        if update.effective_chat is not None:
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id, action=ChatAction.UPLOAD_PHOTO
            )

        reply_text, card = await handle_mumina_card_command(
            client, config.mumina, message.text
        )

        if card is not None:
            await reply_with_card(
                update,
                card=card,
                theme=theme_from_config(config.rendering),
                fallback_text=reply_text,
                filename="mumina.png",
                max_reply_length=config.max_reply_length,
                parse_mode="HTML",
            )
        elif reply_text:
            await reply_in_chunks(
                update, reply_text, config.max_reply_length, parse_mode="HTML"
            )

    return handle_mumina


def register(application: Application, config: BotConfig) -> None:
    application.add_handler(
        MessageHandler(
            filters.Regex(r"(?i)^\s*!mumina(?:\s+.*|$)"),
            _build_handler(config, MuminaClient(config.mumina)),
        )
    )
