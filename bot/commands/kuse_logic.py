from __future__ import annotations

import re

from bot.rendering.desktop_state import (
    MAX_POOP_PILE,
    MAX_WAIFU_FATNESS,
    DesktopState,
    compute_waifu_action_outcome,
)
from bot.rendering.models import BadgeColor, Card

_KUSE_PATTERN = re.compile(r"(?i)^\s*!kuse(?:\s+.*)?$")


def parse_kuse_command(text: str) -> bool:
    """Return True if ``text`` invokes ``!kuse``."""
    return bool(_KUSE_PATTERN.match((text or "").strip()))


def build_kuse_card(desktop_state: DesktopState) -> tuple[Card, str]:
    """Build the Windows XP Card and fallback text for ``!kuse``."""
    old_fat = desktop_state.waifu_fatness
    old_pile = desktop_state.poop_pile
    new_fat, new_pile = compute_waifu_action_outcome(
        "pee", fatness=old_fat, poop_pile=old_pile
    )
    cleared = max(0.0, round(old_pile - new_pile, 3))

    if old_pile <= 0.02:
        badge_text, badge_color = "Puhdas", BadgeColor.GREEN
        comment = "Vasen nurkka oli jo putipuhdas, mutta waifu kävi silti lirauttamassa!"
    elif new_pile <= 0.02:
        badge_text, badge_color = "Siivottu!", BadgeColor.GREEN
        comment = "Kultainen suihku huuhtoi viimeisetkin rippeet pois! Vasen nurkka on taas puhdas."
    else:
        badge_text, badge_color = "Sulaa...", BadgeColor.YELLOW
        comment = (
            f"Waifu kusi kakkakasan päälle ja huuhtoi osan pois ({old_pile:.1f} -> {new_pile:.1f}). "
            "Lisää !kuse jos haluat nurkan kokonaan puhtaaksi!"
        )

    card = (
        Card(
            title="Waifun Kusisuihku",
            subtitle="Vasen nurkka • Kasan huuhtelu",
            footer="P-iv-Botti • !syötä / !pasko / !kuse",
            waifu_action="pee",
        )
        .set_badge(badge_text, badge_color)
        .add_text(comment)
        .add_key_value("Huuhtoutui", f"-{cleared:.1f}")
        .add_key_value("Jäljellä", f"{new_pile:.1f} / {MAX_POOP_PILE:.0f}")
        .add_progress_bar(
            "Nurkan kakkakasa",
            value=new_pile,
            max_value=MAX_POOP_PILE,
            unit="",
            color="#eab308" if new_pile > 0 else "#22c55e",
        )
        .add_progress_bar(
            "Lihavuus",
            value=new_fat,
            max_value=MAX_WAIFU_FATNESS,
            unit="",
            color="#38bdf8",
        )
    )

    fallback = (
        f"{comment}\n"
        f"Nurkan kakkakasa: {new_pile:.1f}/{MAX_POOP_PILE:.0f}"
    )
    return card, fallback
