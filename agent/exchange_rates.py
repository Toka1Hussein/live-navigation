"""Read Banque Misr's published EGP rates without losing its column groups."""

from __future__ import annotations

import re

from agent.extraction import Extraction, Fact, occurs_verbatim


_CURRENCIES = {
    "USD": ("usd", "us dollar", "dollar", "دولار"),
    "EUR": ("eur", "euro", "يورو"),
    "GBP": ("gbp", "sterling pound", "pound sterling", "استرليني", "إسترليني"),
    "AED": ("aed", "uae dirham", "درهم"),
    "SAR": ("sar", "saudi riyal", "ريال سعودي"),
}


def read_banque_misr_rates(question: str, text: str) -> Extraction:
    result = Extraction()
    if "all rates are in egyptian pounds" not in text.casefold():
        return result

    wanted = set()
    for code, names in _CURRENCIES.items():
        if any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.IGNORECASE)
               for name in names):
            wanted.add(code)
    if not wanted:
        return result

    cash = bool(re.search(r"\b(?:cash|notes)\b|نقدي|بنكنوت", question, re.IGNORECASE))
    transfer = bool(re.search(r"\b(?:transfer|remittance)\b|تحويل", question, re.IGNORECASE))
    columns = (
        ("Cash (Notes) buy", not transfer or cash),
        ("Cash (Notes) sell", not transfer or cash),
        ("Transfer buy", not cash or transfer),
        ("Transfer sell", not cash or transfer),
    )

    lines = text.splitlines()
    for index, line in enumerate(lines[:-1]):
        headers = [cell.strip().casefold() for cell in line.split("|")]
        sides = [cell.strip().casefold() for cell in lines[index + 1].split("|")]
        if headers == ["currency", "notes", "transfer"] and sides == ["buy", "sell", "buy", "sell"]:
            break
    else:
        return result

    for line in lines[index + 2:]:
        currency, *rates = [cell.strip() for cell in line.split("|")]
        if len(rates) != len(columns):
            break
        code = next((code for code, names in _CURRENCIES.items() if currency.casefold() in names), None)
        if code not in wanted:
            continue
        pair = f"{code}/EGP"
        for (label, include), rate in zip(columns, rates):
            if include and re.fullmatch(r"(?:\d+)?\.\d+|\d+", rate) and float(rate) > 0:
                result.facts.append(Fact(label=f"{pair} {label}", value=rate))

    if result.facts:
        timestamp = re.search(r"(?m)^\d{2}[-/]\d{2}[-/]\d{4}\s+\d{2}:\d{2}(?::\d{2})?$", text)
        if timestamp:
            result.facts.append(Fact(label="Published update time", value=timestamp.group()))
        result.attempted = True
        result.offered = len(result.facts)
        result.reason = "Read the bank's published Notes and Transfer columns."
    return result


_COMMON = ("USD", "EUR", "GBP")
_OTHER_CODES = frozenset("AUD BHD CAD CHF CNY DKK EGP HKD INR IQD JOD JPY KWD NOK NZD OMR QAR SEK SGD TRY ZAR".split())
_CODES = _OTHER_CODES | _CURRENCIES.keys()
_CODE = re.compile(r"\b(" + "|".join(sorted(_CODES)) + r")\b", re.IGNORECASE)
_PAIR = re.compile(r"\b([A-Z]{3})\s*[/–-]\s*([A-Z]{3})\b", re.IGNORECASE)
_BASE = re.compile(r"\b(?:against|in|vs\.?)\s+(EGP|USD|EUR)\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_CASH = re.compile(r"\b(?:cash|notes)\b|نقد(?:ي|ية|ًا)?|بنكنوت", re.IGNORECASE)
_TRANSFER = re.compile(r"\b(?:transfer|remittance)\b|التحويل|تحويل", re.IGNORECASE)


def comparison_scope(question: str) -> tuple[set[str], str, set[str]]:
    pairs = [(a.upper(), b.upper()) for a, b in _PAIR.findall(question)
             if a.upper() in _CODES and b.upper() in _CODES]
    base = pairs[0][1] if pairs else "EGP"
    # Explicit pairs are authoritative. Otherwise read currency codes and
    # names from the request, with a compact default for an unspecified list.
    currencies = {a for a, b in pairs if b == base}
    if not pairs:
        currencies = {code.upper() for code in _CODE.findall(question)} - {base}
        for code, aliases in _CURRENCIES.items():
            if any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.IGNORECASE)
                   for name in aliases):
                currencies.add(code)
    if not currencies and not re.search(r"all currencies|كل العملات|جميع العملات", question, re.IGNORECASE):
        currencies = set(_COMMON)
    channels = set()
    if _CASH.search(question):
        channels.add("Cash")
    if _TRANSFER.search(question):
        channels.add("Transfer")
    return currencies, base, channels


def read_simple_rate_tables(text: str, question: str) -> Extraction:
    """Read buy/sell columns where the page explicitly labels the quote currency."""
    result = Extraction()
    currencies, base, channels = comparison_scope(question)
    quote_base = channel = ""
    columns = None
    seen = set()
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) == 1:
            match = _BASE.search(line)
            if match:
                quote_base = match.group(1).upper()
                channel = "Cash" if _CASH.search(line) else "Transfer" if _TRANSFER.search(line) else ""
                columns = None
            elif columns and line.strip():
                columns = None
            continue
        if all(re.fullmatch(r"[-: ]+", cell) for cell in cells):
            continue
        fields = [cell.casefold() for cell in cells]
        buy = next((i for i, field in enumerate(fields) if re.search(r"\bbuy\b|شراء", field)), None)
        sell = next((i for i, field in enumerate(fields) if re.search(r"\bsell\b|بيع", field)), None)
        if len(cells) == 3 and buy is not None and sell is not None and buy != sell:
            columns = (next(i for i in range(3) if i not in (buy, sell)), buy, sell)
            continue
        if columns is None or len(cells) != 3 or quote_base != base or (channels and channel not in channels):
            continue
        currency, buy, sell = columns
        code = cells[currency].upper()
        if code not in _CODES or code == base or (currencies and code not in currencies):
            continue
        for side, index in (("buy", buy), ("sell", sell)):
            value = cells[index]
            label = f"{code}/{base} {channel or 'Standard'} {side}"
            if label not in seen and _NUMBER.fullmatch(value) and float(value.replace(",", ".")) > 0:
                result.facts.append(Fact(label, value))
                seen.add(label)
    if result.facts:
        result.attempted = True
        result.offered = len(result.facts)
        result.reason = "Read the published currency rows and their buy/sell headers."
    return result


def quote_from_claim(claim: dict) -> tuple[str, str, str, str, str] | None:
    """Recognize a supported currency-pair quote in an attributed claim."""
    label = " ".join(str(claim.get(key) or "") for key in ("entity", "field"))
    statement = claim.get("statement") or ""
    match = _PAIR.search(label) or _PAIR.search(statement)
    if match and all(code.upper() in _CODES for code in match.groups()):
        currency, base = (code.upper() for code in match.groups())
    else:
        symbol, base_match = _CODE.search(label), _BASE.search(statement)
        if not symbol or not base_match:
            return None
        currency, base = symbol.group(1).upper(), base_match.group(1).upper()
    side_label = label or statement
    buy = bool(re.search(r"\bbuy\b|شراء", side_label, re.IGNORECASE))
    sell = bool(re.search(r"\bsell\b|بيع", side_label, re.IGNORECASE))
    value = str(claim.get("value") or "").strip()
    if currency == base or buy == sell or not _NUMBER.fullmatch(value) or float(value.replace(",", ".")) <= 0:
        return None
    channel = "Cash" if _CASH.search(label) else "Transfer" if _TRANSFER.search(label) else ""
    if not channel:
        channel = "Cash" if _CASH.search(statement) else "Transfer" if _TRANSFER.search(statement) else ""
    return currency, base, channel, "buy" if buy else "sell", value

def supports_quote_in_text(text: str, quote: tuple[str, str, str, str, str]) -> bool:
    """Fallback quotes need their pair, side, channel and value on one line."""
    currency, base, kind, side, value = quote
    for line in text.splitlines():
        if kind and not (_CASH if kind == "Cash" else _TRANSFER).search(line):
            continue
        if not occurs_verbatim(value, line):
            continue
        source_quote = quote_from_claim({"entity": line, "value": value})
        if source_quote == (currency, base, kind, side, value):
            # Two numbers on the same line (e.g. a timestamp + example amount)
            # do not identify which number carried the stated quote.
            if len(_NUMBER.findall(line)) == 1:
                return True
    return False
