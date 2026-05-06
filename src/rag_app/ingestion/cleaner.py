import re


class TextCleaner:
    """Cleans parser noise while keeping Ukrainian text readable."""

    whitespace_pattern = re.compile(r"[ \t]+")
    newline_pattern = re.compile(r"\n{3,}")
    control_pattern = re.compile(r"[\x00-\x08\x0B-\x1F]")

    def clean(self, text: str) -> str:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = self.control_pattern.sub("", normalized)
        normalized = self.whitespace_pattern.sub(" ", normalized)
        normalized = re.sub(r" *\n *", "\n", normalized)
        normalized = self.newline_pattern.sub("\n\n", normalized)
        return normalized.strip()
