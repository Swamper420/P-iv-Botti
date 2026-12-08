from __future__ import annotations

import html
from collections.abc import Sequence


def build_help_reply(command_usages: Sequence[str]) -> str:
    commands = sorted(set(command_usages), key=str.casefold)
    rows = [f"• <code>{html.escape(command)}</code>" for command in commands]
    return "<b>Käytettävissä olevat komennot</b>\n<blockquote>" + "\n".join(rows) + "</blockquote>"
