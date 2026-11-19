import csv
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import settings


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    page: int
    kind: str


def load_pdf(path):
    reader = PdfReader(str(path))
    return [(page.extract_text() or "", number) for number, page in enumerate(reader.pages, start=1)]


def load_text(path):
    return [(path.read_text(encoding="utf-8", errors="ignore"), 1)]


def load_csv(path):
    with path.open(newline="", encoding="utf-8", errors="ignore") as handle:
        rows = list(csv.DictReader(handle))
    return [
        (", ".join(f"{column}: {value}" for column, value in row.items()), number)
        for number, row in enumerate(rows, start=1)
    ]


LOADERS = {
    ".pdf": (load_pdf, "unstructured"),
    ".txt": (load_text, "unstructured"),
    ".md": (load_text, "unstructured"),
    ".csv": (load_csv, "structured"),
}


def build_chunks(documents_dir):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = []
    for path in sorted(Path(documents_dir).rglob("*")):
        loader_entry = LOADERS.get(path.suffix.lower())
        if loader_entry is None:
            continue
        loader, kind = loader_entry
        for section_text, page in loader(path):
            if not section_text.strip():
                continue
            for piece_number, piece in enumerate(splitter.split_text(section_text)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{path.name}:{page}:{piece_number}",
                        text=piece,
                        source=path.name,
                        page=page,
                        kind=kind,
                    )
                )
    return chunks
