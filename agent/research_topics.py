"""Topic signals that keep independent banking requests out of stale context."""

import re


LOAN_TERMS = re.compile(
    r"\b(?:loans?|(?:personal|consumer|auto|mortgage) financing)\b"
    r"|قروض|قرض|تمويل شخصي|تمويل عقاري|تمويل السيارات", re.IGNORECASE,
)
LOAN_RATE_TERMS = re.compile(
    r"\b(?:interest|rates?|apr)\b|الفائدة|الفايدة|فوائد|فوايد|العائد|عائد",
    re.IGNORECASE,
)
_TOPICS = (
    LOAN_TERMS,
    re.compile(r"\bdeposits?\b|ودائع|ودايع|وديعة", re.IGNORECASE),
    re.compile(r"\bcertificates?\b|شهادات|شهادة", re.IGNORECASE),
    re.compile(r"\b(?:forex|fx|exchange rates?|currency rates?)\b|سعر الصرف|سعر صرف|سعر الدولار|أسعار العملات", re.IGNORECASE),
    re.compile(r"\b(?:credit cards?|debit cards?|prepaid cards?)\b|بطاقات|كروت", re.IGNORECASE),
    re.compile(r"\b(?:accounts?|branches|products?)\b|حسابات|حساب|فروع|منتجات", re.IGNORECASE),
)
REFERENCE_TERMS = re.compile(
    r"\b(?:that|those|it|its|their|same|earlier|previous|mentioned)\b"
    r"|(?:^|\s)(?:ده|دي|دول|ذيك|تلك|السابق|السابقة|المذكور|المذكورة|نفس)(?=\W|$)",
    re.IGNORECASE,
)


def explicit_topics(task: str) -> tuple[re.Pattern[str], ...]:
    return tuple(topic for topic in _TOPICS if topic.search(task))
