import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from rag_project.data_loader import load_document, split_documents
from rag_project.rag_pipeline import REFUSAL, answer_lines, location
from rag_project.retriever import resolve_question, retrieve
from rag_project.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]


def encoder(texts):
    return [[1., 0.] if "loan" in t else [0., 1.] for t in texts]


class FakeChat:
    def stream(self, messages):
        for text in ("The loan period is fourteen", " days [1].\n", "Bad source [8]."):
            yield SimpleNamespace(content=text)


class LoaderTests(unittest.TestCase):
    def test_text_and_structured_formats(self):
        self.assertEqual(load_document("a.txt", b"hello")[0].page_content, "hello")
        self.assertIn("Pune", load_document("a.json", b'{"city":"Pune"}')[0].page_content)
        for name, data in [("a.csv", b"city\nPune"), ("a.jsonl", b'\n{"city":"Pune"}')]:
            self.assertEqual(load_document(name, data)[0].metadata["row"], 2)

    def test_pdf_physical_page_numbers(self):
        book = PdfWriter()
        book.add_blank_page(width=200, height=200)
        page = book.add_blank_page(width=200, height=200)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        content = DecodedStreamObject()
        content.set_data(b"BT /F1 12 Tf 20 60 Td (A long loan) Tj ET")
        page[NameObject("/Contents")] = content
        output = io.BytesIO()
        book.write(output)
        chunk = split_documents(load_document("handbook.pdf", output.getvalue()))[0]
        self.assertEqual(location(chunk.metadata), "handbook.pdf · page 2")

    def test_office(self):
        output = io.BytesIO()
        book = Workbook()
        book.active.append(["sensor kit", 42])
        book.save(output)
        doc = load_document("kit.xlsx", output.getvalue())[0]
        self.assertEqual(location(doc.metadata), "kit.xlsx · sheet Sheet · row 1")
        output = io.BytesIO()
        with ZipFile(output, "w") as archive:
            archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Welcome</w:t></w:r></w:p></w:body></w:document>')
        self.assertEqual(load_document("kit.docx", output.getvalue())[0].page_content, "Welcome")

    def test_unreadable_and_invalid_inputs(self):
        for name, data in [("a.txt", b" "), ("a.json", b"{"), ("a.exe", b"abc")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_document(name, data)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore(encoder)
        self.addCleanup(self.store.close)

    def test_document_lifecycle(self):
        store = self.store
        store.put("guide.txt", b"loan policy")
        self.assertEqual(store.put("copy.txt", b"loan policy"), "Already indexed")
        self.assertEqual(store.put("guide.txt", b"new loan policy"), "Updated")
        self.assertEqual(store.collection.count(), 1)
        self.assertEqual(retrieve(store, "loan")[0]["text"], "new loan policy")
        self.assertFalse(retrieve(store, "unrelated"))
        store.remove("guide.txt")
        self.assertEqual(store.collection.count(), 0)
        self.assertFalse(retrieve(store, "loan"))

    def test_failed_replacement_and_session_isolation(self):
        self.store.put("a.txt", b"loan")
        with patch.object(self.store, "encoder", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.store.put("a.txt", b"replace loan")
        self.assertEqual(retrieve(self.store, "loan")[0]["text"], "loan")
        other = VectorStore(encoder)
        self.addCleanup(other.close)
        self.assertEqual(other.collection.count(), 0)

    def test_citation_filter_and_abstention(self):
        self.assertEqual("".join(answer_lines("loan?", [{"text": "loan"}], FakeChat())).strip(),
                         "The loan period is fourteen days [1].")
        self.assertEqual(list(answer_lines("Mars?", [], None)), [REFUSAL])
        self.assertIn("loan", resolve_question("Explain further", "loan"))
        self.assertEqual(resolve_question("Price of gold?", "loan"), "Price of gold?")


class InterfaceTests(unittest.TestCase):
    @patch("rag_project.rag_pipeline.create_llm", return_value=FakeChat())
    @patch("rag_project.embeddings.create_encoder", return_value=encoder)
    @patch.dict("os.environ", {"GROQ_API_KEY": "test-only"})
    def test_upload_chat_followup_and_remove(self, *_):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        def press(label):
            next(b for b in app.button if b.label == label).click().run()
        app.file_uploader[0].set_value([
            ("loan.txt", b"The loan period is fourteen days.", "text/plain"),
            ("room.txt", b"Study rooms seat three.", "text/plain"),
        ]).run()
        press("Index selected files")
        self.assertEqual(len(app.session_state["library"].files), 2)
        app.chat_input[0].set_value("What is the loan period?").run()
        self.assertIn("fourteen days [1]", app.session_state["turns"][0]["answer"])
        press("Explain further")
        self.assertEqual(len(app.session_state["turns"]), 2)
        press("Remove from library")
        self.assertFalse(app.session_state["turns"])
        self.assertEqual(len(app.session_state["library"].files), 1)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
