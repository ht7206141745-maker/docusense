"""Run from the root with python evaluation/evaluate.py. No Groq calls."""
import json
from pathlib import Path

import numpy as np

from rag_project.data_loader import load_document, split_documents
from rag_project.embeddings import create_encoder

ROOT = Path(__file__).resolve().parents[1]


def main():
    cases = json.loads((ROOT / "evaluation/questions.json").read_text())
    docs = [d for p in sorted((ROOT / "examples").glob("*.txt"))
            for d in load_document(p.name, p.read_bytes())]
    encoder = create_encoder()
    questions = np.array(encoder([q for q, _, _ in cases]))
    print("size overlap cutoff passages evidence@1 evidence@3 unrelated_rejected")
    for size, overlap in [(150, 30), (320, 0), (320, 48), (640, 0), (640, 80)]:
        chunks = split_documents(docs, size, overlap)
        vectors = np.array(encoder([c.page_content for c in chunks]))
        # MiniLM returns unit vectors, so dot product equals cosine similarity.
        scores = questions @ vectors.T
        for cutoff in (0.20, 0.32, 0.42, 0.50):
            first = top3 = rejected = 0
            for (_, source, phrase), row in zip(cases, scores, strict=True):
                ranked = [chunks[i] for i in np.argsort(-row)[:3] if row[i] >= cutoff]
                if source is None:
                    rejected += not ranked
                    continue
                correct = [c.metadata["source"] == source and phrase.lower() in c.page_content.lower()
                           for c in ranked]
                first += bool(correct and correct[0])
                top3 += any(correct)
            print(size, overlap, cutoff, len(chunks), first, top3, rejected)


if __name__ == "__main__":
    main()
