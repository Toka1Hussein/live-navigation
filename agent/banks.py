"""Public sites and query aliases for supported Egyptian banks."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Bank:
    name: str
    homepage: str
    aliases: tuple[str, ...]
    localized_homepages: dict[str, str] = field(default_factory=dict, hash=False)
    # "bank" for a commercial bank, "central_bank" for the regulator. The
    # planner uses it so it never asks a central bank about "its products".
    kind: str = "bank"

    @property
    def domain(self) -> str:
        host = urlsplit(self.homepage).hostname or ""
        return host.removeprefix("www.")

    def seed(self, language: str | None) -> str:
        return self.localized_homepages.get((language or "").split("-")[0], self.homepage)

    def owns(self, url: str) -> bool:
        host = urlsplit(url).hostname or ""
        return host == self.domain or host.endswith("." + self.domain)


def _load_banks() -> tuple[Bank, ...]:
    entries = json.loads(Path(__file__).with_name("bank_sites.json").read_text(encoding="utf-8"))
    return tuple(
        Bank(entry["name"], entry["homepage"], tuple(entry["aliases"]),
             entry.get("localized_homepages", {}), entry.get("kind", "bank"))
        for entry in entries
        if entry.get("enabled", True)  # "enabled": false takes a bank out without deleting it
    )


BANKS = _load_banks()


_ARABIC = str.maketrans("أإآى", "اااي")


def _search_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().translate(_ARABIC)
    return "".join(char for char in text if not unicodedata.combining(char) and char != "ـ")


def banks_in(query: str) -> list[Bank]:
    text = _search_text(query)
    matches = []
    for index, bank in enumerate(BANKS):
        for alias in bank.aliases:
            pattern = re.escape(_search_text(alias)).replace(r"\ ", r"\s+")
            for match in re.finditer(rf"(?<!\w)و?[بل]?(?:{pattern})(?!\w)", text):
                matches.append((match.start(), match.end(), index))

    # A longer bank name owns its full span, including aliases of other banks
    # that happen to appear inside it (for example, the Arabic name of QNB).
    accepted = []
    end_of_match = -1
    for start, end, index in sorted(matches, key=lambda match: (match[0], -match[1])):
        if start >= end_of_match:
            accepted.append(index)
            end_of_match = end
    return [BANKS[index] for index in dict.fromkeys(accepted)]
