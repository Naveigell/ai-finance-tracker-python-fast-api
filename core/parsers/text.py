import re
from decimal import Decimal

MONEY_PATTERN = re.compile(
        r"""
        (?<![\w.,])
        (?:
            # Rp 25.000 / Rp25.000 / Rp 25,000
            Rp\.?\s*
            \d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?
            |
            Rp\.?\s*\d+(?:[.,]\d+)?
            |
            # 25.000 / 25,000 / 25000
            \d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?
            |
            \d+(?:[.,]\d+)?
        )
        \s*
        (?:
            # 25 ribu / 25ribu / 25 rb / 25rb
            ribu
            |
            rb
            |
            # 1 juta / 1juta / 1 jt / 1jt
            juta
            |
            jt
            |
            # miliar
            miliar
            |
            milyar
            |
            m
            |
            k
            |
            K
        )?
        (?![\w.,])
        """,
        re.IGNORECASE | re.VERBOSE
    )

class TextParser:

    def parse_money(self, value: str):
        s = value.lower().strip()
        s = re.sub(r"rp\.?", "", s).strip()

        match = re.match(
            r"^([\d.,]+)\s*(ribu|rb|juta|jt|miliar|milyar|m|k)?$",
            s,
            re.IGNORECASE
        )

        if not match:
            return None

        number = match.group(1)
        unit = match.group(2)

        multiplier = 1

        if unit:
            unit = unit.lower()

            if unit in ("k", "rb", "ribu"):
                multiplier = 1_000

            elif unit in ("jt", "juta"):
                multiplier = 1_000_000

            elif unit in ("m", "miliar", "milyar"):
                multiplier = 1_000_000_000

        if multiplier > 1:

            if "," in number and "." in number:
                # 1.234,5 -> 1234.5
                if number.rfind(",") > number.rfind("."):
                    number = number.replace(".", "")
                    number = number.replace(",", ".")

                # 1,234.5 -> 1234.5
                else:
                    number = number.replace(",", "")

            elif "," in number:
                # 1,5 -> 1.5
                parts = number.split(",")

                if len(parts) == 2 and len(parts[1]) <= 2:
                    number = number.replace(",", ".")

                else:
                    number = number.replace(",", "")

            elif "." in number:
                parts = number.split(".")

                # 1.5 -> 1.5
                if len(parts) == 2 and len(parts[1]) <= 2:
                    pass

                # 1.500 -> 1500
                else:
                    number = number.replace(".", "")

            numeric = Decimal(number)

            return int(numeric * multiplier)

        if "," in number and "." in number:
            if number.rfind(",") > number.rfind("."):
                number = number.replace(".", "")
                number = number.replace(",", ".")
            else:
                number = number.replace(",", "")

        elif "." in number:
            parts = number.split(".")

            if len(parts) == 2 and len(parts[1]) == 2:
                number = number.replace(".", "")

            else:
                number = number.replace(".", "")

        elif "," in number:
            number = number.replace(",", "")

        return int(Decimal(number))

    def extract_money(self, text: str):

        results = []

        for match in MONEY_PATTERN.finditer(text):

            raw = match.group(0).strip()

            try:
                value = self.parse_money(raw)
            except Exception:
                continue

            results.append({
                "text": raw,
                "value": value,
                "start": match.start(),
                "end": match.end()
            })

        return results