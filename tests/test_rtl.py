"""Tests for browsing.rtl: undoing visual-order Arabic from PDF extraction."""

from browsing.rtl import (
    fix_table_row,
    looks_visual_order,
    normalize_presentation_forms,
    restore_logical_order,
)

# Visual forms below are what a PDF extractor returns for the logical text.
PAIRS = [
    ("رسوم السحب النقدي", "يدقنلا بحسلا موسر"),
    ("حدود السحب 5,000 جنيه", "هينج 5,000 بحسلا دودح"),
    ("رسوم Visa Infinite 250", "Visa Infinite 250 موسر"),
    ("(رسوم السحب) 250", "250 )بحسلا موسر("),
    ("حدود السحب 100,000 4,500", "4,500 100,000 بحسلا دودح"),
]


def test_pairs_roundtrip():
    for logical, visual in PAIRS:
        assert restore_logical_order(visual, visual=True) == logical


def test_detects_visual_and_logical():
    visual = "\n".join(v for _, v in PAIRS) + "\nةمدخلا موسر"
    logical = "\n".join(l for l, _ in PAIRS) + "\nالبطاقة الائتمانية"
    assert looks_visual_order(visual)
    assert not looks_visual_order(logical)


def test_logical_arabic_untouched():
    text = "رسوم السحب النقدي من الماكينات الخارجية للبطاقة الائتمانية"
    assert restore_logical_order(text) == text


def test_english_and_empty_untouched():
    assert restore_logical_order("Withdrawal fees are 250 EGP") == "Withdrawal fees are 250 EGP"
    assert restore_logical_order("") == ""
    assert not looks_visual_order("")


def test_english_line_in_visual_document_untouched():
    doc = "يدقنلا بحسلا موسر\nCash withdrawal fee 250"
    assert restore_logical_order(doc, visual=True).split("\n")[1] == "Cash withdrawal fee 250"


def test_table_row_mirrored_back():
    row = ["250", "يدقنلا بحسلا موسر"]
    assert fix_table_row(row, True) == ["رسوم السحب النقدي", "250"]
    assert fix_table_row(["a", None], False) == ["a", ""]


def test_presentation_forms_folded():
    assert normalize_presentation_forms("ﻻ") == "لا"
    assert normalize_presentation_forms("plain") == "plain"


def test_ligature_pair_not_flipped():
    # Raw extractor output for "الائتمانية البلاد": the lam-alef glyphs arrive as
    # one marked unit and must come back as "لا", not "ال".
    from browsing.rtl import expand_ligatures, protect_ligatures

    chars = [{"text": c} for c in "ةينامتئ"] + [{"text": "لا"}, {"text": "ا"}]
    assert protect_ligatures(chars) == 1
    assert restore_logical_order("".join(c["text"] for c in chars), visual=True) == "الائتمانية"
    assert expand_ligatures("a\ue000b") == "aلاb"


def test_article_at_word_end_still_flips():
    # No marker -> reversed "ال" at the end of a visual word is the article.
    assert restore_logical_order("باتكلا", visual=True) == "الكتاب"


def test_protect_ligatures_ignores_normal_chars():
    from browsing.rtl import protect_ligatures

    chars = [{"text": "ل"}, {"text": "ا"}, {"text": "x"}]
    assert protect_ligatures(chars) == 0
