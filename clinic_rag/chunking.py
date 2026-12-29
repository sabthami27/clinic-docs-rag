"""Split Markdown policies into one chunk per '##' section."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc: str
    section: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc}#{self.section}"

    @property
    def searchable(self) -> str:
        return f"{self.section}. {self.text}"


def split_markdown(doc: str, markdown: str) -> list[Chunk]:
    chunks, section, lines = [], None, []

    def flush():
        text = " ".join(lines).strip()
        if section and text:
            chunks.append(Chunk(doc, section, text))

    for line in markdown.splitlines():
        if line.startswith("## "):
            flush()
            section, lines = line[3:].strip(), []
        elif section and line.strip():
            lines.append(line.strip())
    flush()
    return chunks


def load_folder(folder: Path) -> list[Chunk]:
    chunks = [c for path in sorted(Path(folder).glob("*.md"))
              for c in split_markdown(path.stem, path.read_text(encoding="utf-8"))]
    if not chunks:
        raise ValueError(f"No '##' sections found in {folder}")
    return chunks
