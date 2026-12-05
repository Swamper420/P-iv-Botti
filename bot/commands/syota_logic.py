from __future__ import annotations

import re

from bot.rendering.desktop_state import (
    MAX_POOP_PILE,
    MAX_WAIFU_FATNESS,
    DesktopState,
    compute_waifu_action_outcome,
)
from bot.rendering.models import BadgeColor, Card

_SYOTA_PATTERN = re.compile(r"(?i)^\s*!sy[öo]t[äa](?:\s+(.+))?$")


def parse_syota_command(text: str) -> tuple[bool, str | None]:
    """Parse ``!syötä [ruoka]`` (or ASCII ``!syota``). Returns ``(matched, food_arg)``."""
    match = _SYOTA_PATTERN.match((text or "").strip())
    if not match:
        return False, None
    food = (match.group(1) or "").strip()
    if len(food) > 48:
        food = food[:48].strip()
    return True, food or None


def _fatness_label(fatness: float) -> tuple[str, BadgeColor]:
    if fatness < 0.5:
        return "Hoikka", BadgeColor.GREEN
    if fatness < 1.5:
        return "Hieman pulska", BadgeColor.BLUE
    if fatness < 2.8:
        return "Pulska", BadgeColor.YELLOW
    if fatness < 4.2:
        return "Pyöreä", BadgeColor.YELLOW
    if fatness < 5.5:
        return "Tosi lihava", BadgeColor.RED
    return "Megachonk", BadgeColor.RED


def build_syota_card(
    desktop_state: DesktopState,
    food: str | None = None,
) -> tuple[Card, str]:
    """Build the Windows XP Card and fallback text for ``!syötä``."""
    old_fat = desktop_state.waifu_fatness
    old_pile = desktop_state.poop_pile
    new_fat, new_pile = compute_waifu_action_outcome(
        "feed", fatness=old_fat, poop_pile=old_pile
    )
    status_label, badge_color = _fatness_label(new_fat)
    weight_kg = int(round(50.0 + new_fat * 15.0))
    food_name = food or "herkkuburgeri"

    if new_fat >= MAX_WAIFU_FATNESS:
        comment = f"Waifu ahtoi vielä {food_name} — hän ei mahdu enää mihinkään! Kokeile !pasko."
    else:
        comment = f"Waifu söi annoksen ({food_name}) ja lihoi entisestään!"

    card = (
        Card(
            title="Waifun Ruokinta",
            subtitle=f"Tarjoiltu: {food_name}",
            footer="P-iv-Botti • !syötä / !pasko / !kuse",
            waifu_action="feed",
            waifu_action_arg=food,
        )
        .set_badge(status_label, badge_color)
        .add_text(comment)
        .add_key_value("Paino", f"{weight_kg} kg")
        .add_key_value("Kuntoluokka", status_label)
        .add_progress_bar(
            "Lihavuus",
            value=new_fat,
            max_value=MAX_WAIFU_FATNESS,
            unit="",
            color="#e67e22" if new_fat < 4.2 else "#dc2626",
        )
        .add_progress_bar(
            "Nurkan kakkakasa",
            value=new_pile,
            max_value=MAX_POOP_PILE,
            unit="",
            color="#84532b",
        )
    )

    fallback = (
        f"{comment}\n"
        f"Paino: {weight_kg} kg ({status_label}, {new_fat:.1f}/{MAX_WAIFU_FATNESS:.0f})\n"
        f"Nurkan kakkakasa: {new_pile:.1f}/{MAX_POOP_PILE:.0f}"
    )
    return card, fallback
