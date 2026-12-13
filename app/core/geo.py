"""Geographic resolution for Adzuna's 20 country markets and currency utilities."""

import re
from typing import Optional

from app.core.config import SUPPORTED_ADZUNA_COUNTRIES

COUNTRY_TO_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "ru": "RUB",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

# Indicative static FX rates relative to 1 USD (documented transparently in RunNotes).
STATIC_FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "INR": 0.0118,
    "CAD": 0.73,
    "AUD": 0.65,
    "SGD": 0.75,
    "CHF": 1.13,
    "PLN": 0.25,
    "BRL": 0.18,
    "MXN": 0.055,
    "NZD": 0.60,
    "ZAR": 0.055,
    "RUB": 0.011,
}

# Deterministic keyword/city/state/country lookup covering all 20 Adzuna markets.
_LOCATION_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "in",
        (
            r"\bindia\b",
            r"\bbangalore\b",
            r"\bbengaluru\b",
            r"\bmumbai\b",
            r"\bnew\s+delhi\b",
            r"\bdelhi\b",
            r"\bnoida\b",
            r"\bgurugram\b",
            r"\bgurgaon\b",
            r"\bhyderabad\b",
            r"\bpune\b",
            r"\bchennai\b",
            r"\bkolkata\b",
            r"\bahmedabad\b",
            r"\bjaipur\b",
            r"\bkochi\b",
            r"\bchandigarh\b",
            r"\bkarnataka\b",
            r"\bmaharashtra\b",
            r"\btamil\s+nadu\b",
            r"\btelangana\b",
            r"\buttar\s+pradesh\b",
            r"\bharyana\b",
        ),
    ),
    (
        "us",
        (
            r"\bunited\s+states\b",
            r"\bu\.s\.a\.?\b",
            r"\bu\.s\.?\b",
            r"\busa\b",
            r"\btexas\b",
            r"\baustin\b",
            r"\bdallas\b",
            r"\bhouston\b",
            r"\bsan\s+antonio\b",
            r"\bcalifornia\b",
            r"\bsan\s+francisco\b",
            r"\bbay\s+area\b",
            r"\bsilicon\s+valley\b",
            r"\blos\s+angeles\b",
            r"\bsan\s+diego\b",
            r"\bnew\s+york\b",
            r"\bnyc\b",
            r"\bmanhattan\b",
            r"\bbrooklyn\b",
            r"\bseattle\b",
            r"\bboston\b",
            r"\bmassachusetts\b",
            r"\bchicago\b",
            r"\billinois\b",
            r"\batlanta\b",
            r"\bdenver\b",
            r"\bcolorado\b",
            r"\bmiami\b",
            r"\bflorida\b",
            r"\bphoenix\b",
            r"\barizona\b",
            r"\bphiladelphia\b",
            r"\bpennsylvania\b",
            r"\braleigh\b",
            r"\bnorth\s+carolina\b",
            r"\bvirginia\b",
            r"\bnew\s+jersey\b",
            r"\bohio\b",
            r"\bmichigan\b",
            r"\bminnesota\b",
            r"\boregon\b",
            r"\butah\b",
            r",\s*(?:tx|ca|ny|wa|ma|il|fl|ga|co|nc|va|nj|pa|az|oh|mi|mn|or|ut)\b",
        ),
    ),
    (
        "gb",
        (
            r"\bunited\s+kingdom\b",
            r"\bu\.k\.?\b",
            r"\buk\b",
            r"\bgreat\s+britain\b",
            r"\bbritain\b",
            r"\bengland\b",
            r"\bscotland\b",
            r"\bwales\b",
            r"\blondon\b",
            r"\bmanchester\b",
            r"\bbirmingham\b",
            r"\bbristol\b",
            r"\bedinburgh\b",
            r"\bglasgow\b",
            r"\bleeds\b",
            r"\bcambridge\b",
            r"\boxford\b",
            r"\bbelfast\b",
            r"\bliverpool\b",
            r"\breading\b",
            r"\bsheffield\b",
        ),
    ),
    (
        "de",
        (
            r"\bgermany\b",
            r"\bdeutschland\b",
            r"\bberlin\b",
            r"\bmunich\b",
            r"\bmünchen\b",
            r"\bhamburg\b",
            r"\bfrankfurt\b",
            r"\bcologne\b",
            r"\bköln\b",
            r"\bstuttgart\b",
            r"\bdüsseldorf\b",
            r"\bleipzig\b",
            r"\bbavaria\b",
        ),
    ),
    (
        "ca",
        (
            r"\bcanada\b",
            r"\btoronto\b",
            r"\bvancouver\b",
            r"\bmontreal\b",
            r"\bmontréal\b",
            r"\bottawa\b",
            r"\bcalgary\b",
            r"\bedmonton\b",
            r"\bwaterloo\b",
            r"\bontario\b",
            r"\bbritish\s+columbia\b",
            r"\bquebec\b",
            r"\balberta\b",
        ),
    ),
    (
        "au",
        (
            r"\baustralia\b",
            r"\bsydney\b",
            r"\bmelbourne\b",
            r"\bbrisbane\b",
            r"\bperth\b",
            r"\badelaide\b",
            r"\bcanberra\b",
            r"\bnew\s+south\s+wales\b",
            r"\bqueensland\b",
        ),
    ),
    (
        "fr",
        (r"\bfrance\b", r"\bparis\b", r"\blyon\b", r"\bmarseille\b", r"\btoulouse\b", r"\bbordeaux\b"),
    ),
    (
        "nl",
        (r"\bnetherlands\b", r"\bholland\b", r"\bamsterdam\b", r"\brotterdam\b", r"\butrecht\b", r"\beindhoven\b"),
    ),
    ("sg", (r"\bsingapore\b",)),
    ("ch", (r"\bswitzerland\b", r"\bzurich\b", r"\bzürich\b", r"\bgeneva\b", r"\bbasel\b", r"\bbern\b")),
    ("es", (r"\bspain\b", r"\bmadrid\b", r"\bbarcelona\b", r"\bvalencia\b", r"\bseville\b")),
    ("it", (r"\bitaly\b", r"\bmilan\b", r"\bmilano\b", r"\brome\b", r"\broma\b", r"\bturin\b")),
    ("pl", (r"\bpoland\b", r"\bwarsaw\b", r"\bkrakow\b", r"\bkraków\b", r"\bwroclaw\b", r"\bgdansk\b")),
    ("br", (r"\bbrazil\b", r"\bbrasil\b", r"\bsao\s+paulo\b", r"\bsão\s+paulo\b", r"\brio\s+de\s+janeiro\b")),
    ("mx", (r"\bmexico\b", r"\bméxico\b", r"\bcdmx\b", r"\bguadalajara\b", r"\bmonterrey\b")),
    ("at", (r"\baustria\b", r"\bvienna\b", r"\bwien\b", r"\bgraz\b", r"\bsalzburg\b")),
    ("be", (r"\bbelgium\b", r"\bbrussels\b", r"\bantwerp\b", r"\bghent\b", r"\bleuven\b")),
    ("nz", (r"\bnew\s+zealand\b", r"\bauckland\b", r"\bwellington\b", r"\bchristchurch\b")),
    ("za", (r"\bsouth\s+africa\b", r"\bjohannesburg\b", r"\bcape\s+town\b", r"\bpretoria\b", r"\bdurban\b")),
    ("ru", (r"\brussia\b", r"\bmoscow\b", r"\bsaint\s+petersburg\b")),
)

_COMPILED_LOCATION_PATTERNS: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = tuple(
    (code, tuple(re.compile(pat, re.IGNORECASE) for pat in patterns))
    for code, patterns in _LOCATION_PATTERNS
)


def resolve_adzuna_country(
    location: Optional[str],
    *,
    fallback: str = "gb",
) -> tuple[str, bool]:
    """Resolve an Adzuna 2-letter country code from location text.

    Returns:
        `(country_code, used_fallback)` where `used_fallback` is True only if
        no explicit city/state/country matched and the configured fallback was used.
    """
    fallback_clean = fallback.strip().lower()
    if fallback_clean not in SUPPORTED_ADZUNA_COUNTRIES:
        fallback_clean = "gb"

    if not isinstance(location, str) or not location.strip():
        return fallback_clean, True

    text = location.strip()
    lower = text.lower()
    if lower in SUPPORTED_ADZUNA_COUNTRIES:
        return lower, False

    for code, patterns in _COMPILED_LOCATION_PATTERNS:
        if any(pat.search(text) for pat in patterns):
            return code, False

    return fallback_clean, True


def currency_for_country(country_code: Optional[str]) -> Optional[str]:
    """Return the primary ISO-4217 currency code for a supported Adzuna country."""
    if not isinstance(country_code, str) or not country_code.strip():
        return None
    return COUNTRY_TO_CURRENCY.get(country_code.strip().lower())


def convert_currency(
    amount: float,
    src_currency: str,
    dst_currency: str,
) -> tuple[Optional[float], Optional[str]]:
    """Convert amount between supported ISO currencies using documented indicative FX rates."""
    src = src_currency.strip().upper()
    dst = dst_currency.strip().upper()
    if src == dst:
        return amount, None
    src_to_usd = STATIC_FX_TO_USD.get(src)
    dst_to_usd = STATIC_FX_TO_USD.get(dst)
    if src_to_usd is None or dst_to_usd is None:
        return None, None

    usd_amount = amount * src_to_usd
    converted = usd_amount / dst_to_usd
    rate = src_to_usd / dst_to_usd
    note = f"Converted {src} to {dst} using indicative static FX rate (1 {src} ≈ {rate:.4f} {dst})."
    return round(converted, 2), note
