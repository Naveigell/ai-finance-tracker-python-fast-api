import re

DATE_PATTERN = re.compile(
    r"""
    (?:
        # 25/08/2026
        \b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b

        |

        # 25 Agustus 2026
        \b\d{1,2}\s+
        (?:januari|februari|maret|april|mei|juni|
           juli|agustus|september|oktober|november|desember)
        (?:\s+\d{4})?
        \b

        |

        # Agustus 2026
        \b
        (?:januari|februari|maret|april|mei|juni|
           juli|agustus|september|oktober|november|desember)
        \s+\d{4}
        \b
    )
    """,
    re.IGNORECASE | re.VERBOSE
)

RELATIVE_DATE_PATTERN = re.compile(
    r"""
    \b(?:
        hari\s+ini
        |
        kemarin
        |
        besok
        |
        lusa
        |
        tadi
        |
        tadi\s+(?:pagi|siang|sore|malam)
        |
        pagi\s+tadi
        |
        siang\s+tadi
        |
        sore\s+tadi
        |
        malam\s+tadi
        |
        minggu\s+lalu
        |
        minggu\s+depan
        |
        bulan\s+lalu
        |
        bulan\s+ini
        |
        bulan\s+depan
    )\b
    """,
    re.IGNORECASE | re.VERBOSE
)

WEEKDAY_PATTERN = re.compile(
    r"""
    \b(?:
        senin|
        selasa|
        rabu|
        kamis|
        jumat|
        jum'at|
        sabtu|
        minggu
    )\b
    """,
    re.IGNORECASE | re.VERBOSE
)

class DateParser:
    def extract_dates(self, text: str):

        results = []

        for pattern in [DATE_PATTERN, RELATIVE_DATE_PATTERN]:

            for match in pattern.finditer(text):
                results.append({
                    "text": match.group(0),
                    "start": match.start(),
                    "end": match.end()
                })

        results.sort(key=lambda x: x["start"])

        return results