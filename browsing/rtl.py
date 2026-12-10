"""
Restoring the logical order of Arabic text extracted from PDFs.

What it does
    Arabic PDFs usually store text in *visual* order: the glyphs are laid down
    left to right in the order they appear on the page. ``pdfplumber`` and
    ``pypdf`` return them in that order, so every Arabic word comes out with its
    letters reversed ("رسوم" arrives as "موسر"), the words of a line come out in
    reverse, and a table row comes out with its columns mirrored. Digits and
    Latin words are laid out left to right even inside Arabic text, so they
    arrive intact -- which is why only the Arabic looks wrong.

Inputs / Outputs
    ``restore_logical_order(text)`` -> text in logical order.
    ``looks_visual_order(text)``   -> whether a text needs it.
    ``fix_table_row(cells, visual)`` -> one table row, cells fixed and mirrored.

Why it is needed
    Everything downstream reads this text: the validator, the model, and the
    verification that checks a value "appears on the page". That last check is
    the dangerous one. A reversed value is reversed on the page *and* in the
    claim, so it matches itself and the answer shows "100% verified" over
    gibberish. Reading the page correctly has to come first.

How it works
    This is the inverse of the Unicode Bidirectional Algorithm for a
    right-to-left paragraph, specialised to what a PDF line actually contains:

    * Arabic letters and neutrals (spaces, punctuation) sit at the paragraph
      level, so their order is simply reversed.
    * Latin words are *runs* that keep their own internal order. A space
      between two Latin words belongs to the run; a space next to anything else
      does not.
    * Numbers ("100,000", "2.81%") are runs of their own. A space between two
      numbers separates them, so a row of figures is read right to left, which
      is how an Arabic reader reads a table.
    * Brackets need no special handling: a PDF stores the glyph that is drawn,
      so reversing the line already puts each bracket back on the right side.

    Lines with no Arabic letter are left alone: they are not part of an RTL
    paragraph as far as this module can tell, and an English sentence must not
    be reversed because it happens to sit in an Arabic document.

What it cannot do
    It does not know the PDF's real paragraph direction, only that the document
    looks visual-order and that a line contains Arabic. A line that mixes Arabic
    and Latin in a left-to-right paragraph would be reordered wrongly; bank
    tariffs do not have those. ``looks_visual_order`` is a vote, not a proof, and
    a document it cannot decide about is returned unchanged, because leaving
    correct text alone is the safer error.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic letters and marks, including the presentation forms PDFs sometimes use.
_ARABIC = re.compile(
    "[؀-؅؈؋؍-ؚ؜-؞ؠ-ٟٮ-ۓ"
    "ە-ۜ۞-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-ﻼ\ue000-\ue003]"
)
_PRESENTATION_FORMS = re.compile("[ﭐ-﷿ﹰ-ﻼ]")

_DIGITS = "0123456789٠-٩۰-۹"
# A number: digits, optionally joined by , . ٫ ٬ / : and optionally ending in %.
_NUMBER = re.compile(rf"[{_DIGITS}]+(?:[,.٫٬/:][{_DIGITS}]+)*%?")

# Words that cannot start (or, in the other direction, are very common to end)
# a logical Arabic word. See looks_visual_order.
_WORD = re.compile("[ء-ي\ue000-\ue003]+")


# A lam-alef ligature is one glyph holding two letters, and the extractor gives
# them back in *logical* order (lam, alef) even inside a line that is otherwise
# reversed. Flipping every character would turn "لا" into "ال", so "كلاسيك"
# would become "كالسيك". Reversed "ال" (the definite article) looks identical
# at character level, so the two cannot be told apart from the text alone. The
# PDF can: a ligature is a single glyph carrying two characters. Each such
# glyph is swapped for one private-use character before the text is built, and
# turned back into its pair after the line has been reversed.
_LIGATURE_SENTINELS = {
    "\u0644\u0627": "\ue000",
    "\u0644\u0623": "\ue001",
    "\u0644\u0625": "\ue002",
    "\u0644\u0622": "\ue003",
}
_SENTINEL_TO_PAIR = {v: k for k, v in _LIGATURE_SENTINELS.items()}
_SENTINELS = re.compile("[\ue000-\ue003]")


def protect_ligatures(chars: list[dict]) -> int:
    """Mark two-letter lam-alef glyphs in a pdfplumber ``chars`` list, in place.

    Returns how many were marked. Safe on any PDF: glyphs that are not a
    lam-alef pair are left untouched.
    """
    marked = 0
    for char in chars:
        sentinel = _LIGATURE_SENTINELS.get(char.get("text", ""))
        if sentinel:
            char["text"] = sentinel
            marked += 1
    return marked


def expand_ligatures(text: str) -> str:
    """Turn the private-use markers back into their lam-alef pairs."""
    if not text or not _SENTINELS.search(text):
        return text
    return _SENTINELS.sub(lambda m: _SENTINEL_TO_PAIR[m.group()], text)


def _is_latin_letter(ch: str) -> bool:
    return ch.isalpha() and not _ARABIC.match(ch)


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
def normalize_presentation_forms(text: str) -> str:
    """Map presentation-form glyphs (ﻻ, ﺑ, ...) back to ordinary letters.

    PDFs often encode Arabic as positional glyphs, which neither match the same
    word typed normally nor survive a substring check. NFKC folds them, and
    turns a lam-alef ligature back into its two letters.
    """
    if not text or not _PRESENTATION_FORMS.search(text):
        return text
    return unicodedata.normalize("NFKC", text)


def looks_visual_order(text: str) -> bool:
    """Does this text read as Arabic written backwards?

    Two facts about Arabic spelling decide it. Ta marbuta (ة) and alef maqsura
    (ى) end words and never begin one, so a word that *starts* with either has
    been reversed. And the definite article "ال" begins a great many words, so
    its mirror image "لا" at the end of a word is the same tell in the other
    direction.

    The vote is taken over the whole text, not line by line: a short table cell
    carries no signal, and a document is either laid out visually or it is not.
    Ties and empty votes return False -- no evidence is not a reason to
    rewrite text.
    """
    words = [w for w in _WORD.findall(normalize_presentation_forms(text)) if len(w) >= 3]
    reversed_votes = sum(
        1 for w in words if w[0] in "ةى" or (len(w) >= 4 and w.endswith("لا"))
    )
    logical_votes = sum(
        1 for w in words if w.endswith("ة") or (len(w) >= 4 and w.startswith("ال"))
    )
    return reversed_votes > logical_votes


# --------------------------------------------------------------------------
# Reordering
# --------------------------------------------------------------------------
def _segments(line: str) -> list[tuple[str, bool]]:
    """Split a visual-order line into ``(text, is_ltr_run)`` pieces.

    An LTR run keeps its internal order when the line is reversed. Everything
    else is split into single characters, so reversing the list of segments
    reverses them.

    Which tokens form one run is decided by how the Unicode algorithm treats
    them going the other way. A number that follows a Latin letter takes on its
    direction (rule W7), so "Visa 5,000" is one run and stays "Visa 5,000".
    Numbers with no Latin word beside them are runs of their own, which is what
    turns "100,000 4,500" into "4,500 100,000" on the way back. The visual form
    alone cannot say whether a number came before or after a Latin word, so a
    cluster that contains any Latin word is kept whole: the more common shape
    in a tariff ("EGP 250", "Visa 5,000") and the one that never scrambles a
    figure.
    """
    n = len(line)
    number_spans = [(m.start(), m.end()) for m in _NUMBER.finditer(line)]
    number_end = dict(number_spans)
    in_number = [False] * n
    for start, end in number_spans:
        for i in range(start, end):
            in_number[i] = True

    # Class per character: 'A' Arabic letter, 'L' Latin letter, 'E' number,
    # 'N' neutral.
    kind = []
    for i, ch in enumerate(line):
        if in_number[i]:
            kind.append("E")
        elif _ARABIC.match(ch):
            kind.append("A")
        elif _is_latin_letter(ch):
            kind.append("L")
        else:
            kind.append("N")

    # A neutral stretch between two Latin letters belongs to the Latin run.
    i = 0
    while i < n:
        if kind[i] != "N":
            i += 1
            continue
        j = i
        while j < n and kind[j] == "N":
            j += 1
        if i > 0 and j < n and kind[i - 1] == "L" and kind[j] == "L":
            for k in range(i, j):
                kind[k] = "L"
        i = j

    # Items: Latin runs, single numbers, and single other characters.
    items: list[tuple[str, str]] = []
    i = 0
    while i < n:
        k = kind[i]
        if k == "L":
            j = i
            while j < n and kind[j] == "L":
                j += 1
            items.append(("L", line[i:j]))
            i = j
        elif k == "E":
            j = number_end[i]
            items.append(("E", line[i:j]))
            i = j
        else:
            items.append((k, line[i]))
            i += 1

    # Cluster Latin words and numbers that are only a space apart; keep the
    # cluster whole when it holds a Latin word.
    segments: list[tuple[str, bool]] = []
    idx = 0
    while idx < len(items):
        if items[idx][0] not in ("L", "E"):
            segments.append((items[idx][1], False))
            idx += 1
            continue
        cluster = [items[idx]]
        idx += 1
        while (
            idx + 1 < len(items)
            and items[idx][0] == "N"
            and items[idx][1] == " "
            and items[idx + 1][0] in ("L", "E")
        ):
            cluster.append(items[idx])
            cluster.append(items[idx + 1])
            idx += 2
        if any(kind_ == "L" for kind_, _ in cluster):
            segments.append(("".join(text for _, text in cluster), True))
        else:
            for kind_, text in cluster:
                segments.append((text, kind_ == "E"))
    return segments


def visual_line_to_logical(line: str) -> str:
    """Logical-order text for one visual-order line that contains Arabic."""
    if not _ARABIC.search(line):
        return line
    return "".join(text for text, _ in reversed(_segments(line)))


def restore_logical_order(text: str, *, visual: bool | None = None) -> str:
    """Return ``text`` with Arabic put back in logical order, if it needs it.

    ``visual`` overrides detection; leave it ``None`` to decide from the text.
    Always safe to call: text that is already logical, and text with no Arabic,
    comes back unchanged.
    """
    if not text:
        return text
    if not _ARABIC.search(text):
        return expand_ligatures(text)
    text = normalize_presentation_forms(text)
    if visual is None:
        visual = looks_visual_order(text)
    if not visual:
        return expand_ligatures(text)
    return expand_ligatures(
        "\n".join(visual_line_to_logical(line) for line in text.split("\n"))
    )


def fix_table_row(cells: list[str | None], visual: bool) -> list[str]:
    """One table row in logical order.

    In an Arabic table the first column is the rightmost, so a visual-order
    extractor hands the cells back mirrored. Reversing them puts the label cell
    first again, which is where everything downstream looks for it.
    """
    fixed = [
        restore_logical_order(cell or "", visual=visual) for cell in cells
    ]
    if visual and any(_ARABIC.search(cell) for cell in fixed):
        fixed.reverse()
    return fixed
