import re

MONEY_PATTERN = re.compile(
    r"""
    (?<!\w)
    (?:
        Rp\.?\s*
        \d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?
        |
        \d+(?:[.,]\d+)?\s*
        (?:rb|ribu|k|jt|juta|m|miliar|milyar)
        |
        \d{1,3}(?:[.,]\d{3})+
    )
    (?!\w)
    """,
    re.IGNORECASE | re.VERBOSE
)

MONTHS = (
    r"januari|februari|maret|april|mei|juni|juli|agustus|"
    r"september|oktober|november|desember"
)

WEEKDAYS = (
    r"senin|selasa|rabu|kamis|jumat|jum'at|sabtu|minggu"
)

DATE_PATTERN = re.compile(
    rf"""
    (?:
        \b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b
        |
        \b\d{{1,2}}\s+(?:{MONTHS})(?:\s+\d{{4}})?\b
        |
        \b(?:{MONTHS})\s+\d{{1,2}}(?:,\s*\d{{4}})?\b
        |
        \btanggal\s+\d{{1,2}}\b
        |
        \bhari\s+(?:{WEEKDAYS})\b
        |
        \b(?:{WEEKDAYS})\b
    )
    """,
    re.IGNORECASE | re.VERBOSE
)

RELATIVE_DATE_PATTERN = re.compile(
    r"""
    \b(?:
        hari\s+ini
        |kemarin
        |besok
        |lusa
        |tadi
        |tadi\s+(?:pagi|siang|sore|malam)
        |minggu\s+lalu
        |minggu\s+depan
        |bulan\s+lalu
        |bulan\s+ini
        |bulan\s+depan
    )\b
    """,
    re.IGNORECASE | re.VERBOSE
)

class TokenParser:

    def __init__(self, masking=None):

        if masking is None:
            masking = []
        if len(masking) > 0 and not set(masking).issubset({"<AMOUNT>", "<DATE>"}):
            raise ValueError("Masking must be a subset of {<AMOUNT>, <DATE>}")

        self.masking = masking

    def normalize_text(self, text):
        text = str(text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def replace_money(self, text):
        return MONEY_PATTERN.sub("<AMOUNT>", text)

    def replace_date(self, text):
        text = DATE_PATTERN.sub("<DATE>", text)
        text = RELATIVE_DATE_PATTERN.sub("<DATE>", text)

        return text

    def parse(self, text):
        text = self.normalize_text(text)

        text = self.replace_date(text) if "<DATE>" in self.masking else text

        text = self.replace_money(text) if "<AMOUNT>" in self.masking else text

        text = re.sub(r"\s+", " ", text)

        return text.strip()