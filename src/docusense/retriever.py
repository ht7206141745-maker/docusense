"""Cosine retrieval with an evidence cutoff and short follow-up resolution."""
import re

THRESHOLD = 0.32


def resolve_question(question, previous=""):
    followup = re.match(r"^(tell me more|explain further|give (me )?an example|why is (it|that)|how does (it|that)|what about (it|that))\b", question, re.I)
    return f"{previous}\nFollow-up: {question}" if previous and followup else question


def retrieve(store, question, threshold=THRESHOLD, top_k=3):
    if not store.files:
        return []
    active = [entry.digest for entry in store.files.values()]
    result = store.collection.query(
        query_embeddings=list(store.encoder([question])),
        where={"digest": {"$in": active}},
        n_results=min(top_k, sum(entry.count for entry in store.files.values())),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": text, "location": meta, "score": 1 - distance}
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0],
                                        result["distances"][0], strict=True)
        if 1 - distance >= threshold
    ]
