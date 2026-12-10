"""Share a single CPU MiniLM model across Streamlit sessions."""
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


def create_encoder():
    return ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
