"""Each browser session owns a Chroma collection and an active file manifest."""
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4
from weakref import finalize

import chromadb

from .data_loader import load_document, split_documents


@dataclass(frozen=True)
class Entry:
    digest: str
    count: int


class VectorStore:
    def __init__(self, encoder, client=None):
        self.encoder = encoder
        if client is None:
            client = chromadb.EphemeralClient()
        name = "library-" + uuid4().hex
        self.collection = client.create_collection(
            name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )
        self.close = finalize(self, client.delete_collection, name)
        self.close.atexit = False
        self.files: dict[str, Entry] = {}

    def put(self, name, data):
        digest = sha256(data).hexdigest()
        for existing, entry in self.files.items():
            if entry.digest == digest:
                if existing != name and name in self.files:
                    raise ValueError("Another file already contains this version. Remove the old copy explicitly.")
                return "Already indexed"
        if name not in self.files and len(self.files) >= 12:
            raise ValueError("Remove a document before adding another (12 per library).")
        chunks = split_documents(load_document(name, data))
        if len(chunks) > 600:
            raise ValueError("This file exceeds 600 passages. Upload a shorter extract.")
        texts = [doc.page_content for doc in chunks]
        # Stage the complete replacement before switching the searchable digest.
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            try:
                self.collection.upsert(
                    ids=[f"{digest}-{i}" for i in range(start, start + len(batch))],
                    embeddings=list(self.encoder(batch)), documents=batch,
                    metadatas=[{**doc.metadata, "digest": digest}
                               for doc in chunks[start:start + len(batch)]],
                )
            except Exception:
                self.collection.delete(where={"digest": digest})
                raise
        old = self.files.get(name)
        self.files[name] = Entry(digest, len(chunks))
        if old:
            self.collection.delete(where={"digest": old.digest})
        return "Updated" if old else "Added"

    def remove(self, name):
        entry = self.files[name]
        self.collection.delete(where={"digest": entry.digest})
        del self.files[name]
