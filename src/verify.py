"""Check a briefing's numbers against the tool results it was built from.

Every number in the briefing should appear in some tool result (allowing for rounding and percentages).
A number that does not is not necessarily wrong -- it may be a sum or difference the model worked out -- but
it is the first thing a human should look at. This check cannot catch a wrong UNIT or a wrong explanation.
"""
import re

MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")   # 2,656 and 1,234,567 are one number; "2020," is not

# things that look like numbers but are dates, times, years, list markers or "30-day"
NOISE = [
    re.compile(r"\d{4}-\d{2}-\d{2}"),                      # 2020-09-21
    re.compile(r"\d{1,2}:\d{2}"),                          # 18:00
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTHS}", re.I),   # 21 September
    re.compile(rf"{MONTHS}\s+\d{{1,2}}\b", re.I),          # Sept. 15
    re.compile(r"^\s*\d+[.)]\s", re.M),                    # "1. " list markers
    re.compile(r"\b\d+-day\b"),                            # 30-day
    re.compile(r"\bCOVID-19\b", re.I),                    # the name of the disease, not a quantity
]


def _strip_noise(text):
    for pattern in NOISE:
        text = pattern.sub(" ", text)
    return text


def _numbers_in_text(text):
    out = []
    for token in NUMBER.findall(_strip_noise(text)):
        clean = token.replace(",", "")
        if re.fullmatch(r"(19|20)\d\d", clean):            # a bare year
            continue
        out.append((token, float(clean)))
    return out


def _collect(obj, pool):
    """Gather every number from a tool result: numeric fields, list lengths, and numbers inside text."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        pool.add(abs(float(obj)))
    elif isinstance(obj, str):
        pool.update(value for _, value in _numbers_in_text(obj))
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect(value, pool)
    elif isinstance(obj, list):
        pool.add(float(len(obj)))
        for value in obj:
            _collect(value, pool)


def _matches(token, value, pool):
    decimals = len(token.split(".")[1]) if "." in token else 0
    for p in pool:
        for candidate in (p, p * 100):                      # p*100: 0.029 reported as 2.9%
            if abs(round(candidate, decimals) - value) < 1e-9:
                return True
    return False


QUOTE = re.compile(r'[“"]([^”"\n]+?)[”"]')


def _squash(text):
    """Lower-case and keep letters and digits only, so spacing, hyphens and curly quotes do not matter."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _all_text(obj, parts):
    if isinstance(obj, str):
        parts.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            _all_text(value, parts)
    elif isinstance(obj, list):
        for value in obj:
            _all_text(value, parts)


def _check_quotes(text, messages):
    """Every quotation of 5+ words must appear word-for-word in a tool result (document text)."""
    parts = []
    for msg in messages:
        if msg["role"] == "tool":
            _all_text(msg["content"], parts)
    haystack = _squash(" ".join(parts))
    checked, unmatched = 0, []
    for match in QUOTE.finditer(text):
        quote = match.group(1)
        if len(quote.split()) < 5:                                   # short quoted terms are not citations
            continue
        checked += 1
        pieces = [p for p in re.split(r"\.\.\.|…|\[[^\]]*\]", quote) if len(p.split()) >= 3]   # allow "..." and [edits]
        if not all(_squash(p) in haystack for p in pieces):
            unmatched.append(quote)
    return checked, unmatched


def verify_briefing(text, messages):
    """Return how many numbers and quotations were checked and which were not found in any tool result."""
    quotes_checked, quotes_unmatched = _check_quotes(text, messages)
    pool = set()
    for msg in messages:
        if msg["role"] == "tool":
            _collect(msg["content"], pool)
    checked, unmatched = 0, []
    for match in NUMBER.finditer(_strip_noise(text)):
        token = match.group()
        value = float(token.replace(",", ""))
        if re.fullmatch(r"(19|20)\d\d", token):
            continue
        checked += 1
        if not _matches(token, value, pool):
            start = max(0, match.start() - 40)
            unmatched.append((token, _strip_noise(text)[start:match.end() + 25].replace("\n", " ").strip()))
    return {"checked": checked, "unmatched": unmatched,
            "quotes_checked": quotes_checked, "quotes_unmatched": quotes_unmatched}


def print_report(report):
    print(f"\nNumber check: {report['checked']} numbers in the briefing, {len(report['unmatched'])} not found in tool results")
    for token, context in report["unmatched"]:
        print(f"  ? {token}   ...{context}...")
    if report["unmatched"]:
        print("  (may be a sum or difference the model worked out; check each one by hand)")
    print(f"Quote check:  {report['quotes_checked']} quotations, {len(report['quotes_unmatched'])} not found word-for-word in the documents")
    for quote in report["quotes_unmatched"]:
        print(f'  ? "{quote[:110]}"')