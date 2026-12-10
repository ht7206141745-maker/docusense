"""Read upload bytes into independently citable pages, rows, or sheets."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import docx2txt
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openpyxl import load_workbook
from pypdf import PdfReader

FORMATS = ("pdf", "txt", "csv", "json", "jsonl", "docx", "xlsx")
CHUNK_SIZE = 320
OVERLAP = 0


def load_document(name: str, data: bytes) -> list[Document]:
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in FORMATS or len(data) > 10 * 1024 * 1024:
        raise ValueError("Choose a supported file under 10 MB.")
    stream = io.BytesIO(data)
    sections = []

    def add(text, **location):
        if text and text.strip():
            sections.append(Document(page_content=text.strip(),
                                     metadata={"source": name, **location}))

    if ext in ("xlsx", "docx"):
        with ZipFile(stream) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > 40_000_000:
                raise ValueError("The expanded Office document is too large.")
        stream.seek(0)
    if ext == "pdf":
        pdf = PdfReader(stream)
        if pdf.is_encrypted or len(pdf.pages) > 300:
            raise ValueError("Use an unlocked PDF with at most 300 pages.")
        for number, page in enumerate(pdf.pages, 1):
            add(page.extract_text(), page=number)
    elif ext == "docx":
        add(docx2txt.process(stream))
    elif ext == "xlsx":
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                for i, row in enumerate(sheet.values, 1):
                    values = [str(v) if v is not None else "" for v in row]
                    if any(values):
                        add(" | ".join(values), sheet=sheet.title, row=i)
        finally:
            book.close()
    else:
        text = data.decode("utf-8-sig")
        if ext == "csv":
            for number, record in enumerate(csv.DictReader(io.StringIO(text)), 2):
                add(", ".join(f"{k}: {v}" for k, v in record.items()), row=number)
        elif ext == "jsonl":
            for number, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    add(json.dumps(json.loads(line), ensure_ascii=False), row=number)
        elif ext == "json":
            add(json.dumps(json.loads(text), ensure_ascii=False, indent=2))
        else:
            add(text)
    if not sections:
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")
    return sections


def split_documents(documents, size=CHUNK_SIZE, overlap=OVERLAP):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_documents(documents)
