from __future__ import annotations

import re

from bot.rendering.desktop_state import (
    MAX_POOP_PILE,
    MAX_WAIFU_FATNESS,
    DesktopState,
    compute_waifu_action_outcome,
)
from bot.rendering.models import BadgeColor, Card

_PASKO_PATTERN = re.compile(r"(?i)^\s*!pasko(?:\s+.*)?$")


def parse_pasko_command(text: str) -> bool:
    """Return True if ``text`` invokes ``!pasko``."""
    return bool(_PASKO_PATTERN.match((text or "").strip()))


def _pile_badge(pile: float) -> tuple[str, BadgeColor]:
    if pile <= 0.05:
        return "Puhdas", BadgeColor.GREEN
    if pile < 2.0:
        return "Pieni kasa", BadgeColor.YELLOW
    if pile < 4.5:
        return "Iso kasa", BadgeColor.YELLOW
    if pile < 7.5:
        return "Hirmukasa", BadgeColor.RED
    return "Kakkavuori", BadgeColor.RED


def build_pasko_card(desktop_state: DesktopState) -> tuple[Card, str]:
    """Build the Windows XP Card and fallback text for ``!pasko``."""
    old_fat = desktop_state.waifu_fatness
    old_pile = desktop_state.poop_pile
    new_fat, new_pile = compute_waifu_action_outcome(
        "poop", fatness=old_fat, poop_pile=old_pile
    )
    weight_kg = int(round(50.0 + new_fat * 15.0))
    pile_label, pile_color = _pile_badge(new_pile)

    if old_fat > 0.05:
        comment = (
            "Waifu kyykkäsi vasempaan nurkkaan, väänsi kunnon tortun ja laihtui! "
            "Kakkakasa kasvoi — siivoa sitä komennolla !kuse."
        )
    else:
        comment = (
            "Waifu kävi silti vasemmassa nurkassa kyykyllä ja kasa kasvoi vähän lisää! "
            "Kokeile !kuse kasan pienentämiseen."
        )

    card = (
        Card(
            title="Waifun Nurkkakakka",
            subtitle="Vasen nurkka • Helpotti!",
            footer="P-iv-Botti • !kuse pienentää kasaa",
            waifu_action="poop",
        )
        .set_badge(pile_label, pile_color)
        .add_text(comment)
        .add_key_value("Paino nyt", f"{weight_kg} kg")
        .add_key_value("Kakkakasa", f"{new_pile:.1f} / {MAX_POOP_PILE:.0f}")
        .add_progress_bar(
            "Lihavuus",
            value=new_fat,
            max_value=MAX_WAIFU_FATNESS,
            unit="",
            color="#38bdf8",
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
        f"Paino: {weight_kg} kg ({new_fat:.1f}/{MAX_WAIFU_FATNESS:.0f})\n"
        f"Nurkan kakkakasa: {new_pile:.1f}/{MAX_POOP_PILE:.0f} ({pile_label})"
    )
    return card, fallback
