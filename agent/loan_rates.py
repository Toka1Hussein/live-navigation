"""Read loan rates with the label and value joined by their source text."""

import re

from agent.extraction import Extraction, Fact

_RATE = re.compile(
    r"\b(?:interest rate|interest|apr|annual percentage rate)\b|سعر الفائدة|نسبة الفائدة|معدل الفائدة|عائد|فائدة",
    re.IGNORECASE,
)
_OTHER = re.compile(
    r"\b(?:fees?|discount|cashback|loan.to.value|ltv|penalty|available on request|"
    r"financing up to)\b|رسوم|خصم|غرامة|نسبة التمويل|حسب الطلب|تمويل يصل",
    re.IGNORECASE,
)
_OTHER_PRODUCT = re.compile(
    r"\b(?:deposits?|savings?|certificates?|credit cards?)\b|ودائع|وديعة|شهادات|شهادة|حساب توفير|بطاق",
    re.IGNORECASE,
)
_PRODUCT_HEADER = re.compile(r"\b(?:loans?|products?|type|name|program)\b|القرض|المنتج|النوع|البرنامج", re.IGNORECASE)
_PERCENT = re.compile(r"\d[\d.,٫]*\s*[%٪]")


def read_loan_rates(text: str) -> Extraction:
    """Read an explicit rate column, rate row, or unambiguous rate sentence."""
    facts = []
    rate_column = None
    lines = (
        part for line in text.splitlines()
        for part in ([line] if "|" in line else re.split(r"(?<=[.!?؟])\s+|[؛;]", line))
    )
    for line in lines:
        cells = [cell.strip() for cell in line.split("|")]
        labels = [i for i, cell in enumerate(cells) if _RATE.search(cell) and not _OTHER.search(cell)]
        if len(cells) > 1 and labels and not _PERCENT.search(line):
            rate_column = (
                labels[0] if len(labels) == 1 and labels[0] > 0
                and _PRODUCT_HEADER.search(cells[0]) and not _OTHER_PRODUCT.search(cells[0])
                else None
            )
            continue
        if len(cells) == 1:
            rate_column = None
        if labels and not (_OTHER.search(line) or _OTHER_PRODUCT.search(line)):
            values = list(_PERCENT.finditer(line))
            if len(values) == 1:
                value = values[0].group()
                label = cells[labels[0]].split(value, 1)[0].strip(" :-") or "Loan interest rate"
                facts.append(Fact(label, value))
            continue
        if rate_column is not None and len(cells) > rate_column and cells[0]:
            if _PERCENT.fullmatch(cells[rate_column]) and not (_OTHER.search(cells[0]) or _OTHER_PRODUCT.search(cells[0])):
                facts.append(Fact(f"{cells[0]} — interest rate", cells[rate_column]))

    unique = list(dict.fromkeys((fact.label, fact.value) for fact in facts))
    return Extraction(
        facts=[Fact(label, value) for label, value in unique],
        attempted=bool(unique),
        offered=len(unique),
        reason="Read the published interest-rate labels and values." if unique else
               "No explicit loan interest rate could be verified on this page.",
    )
