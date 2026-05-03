"""
Phase 1: prove Ollama works from Python.

Two separate calls because they are two different model types:
  - Embedding model: text -> vector of numbers (used to *search* later)
  - Chat model:      text -> text (used to *reason* later)

If either of these breaks, RAG cannot work. Test them in isolation.
"""

from langchain_ollama import OllamaEmbeddings, ChatOllama


def check_embeddings():
    embedder = OllamaEmbeddings(model="nomic-embed-text")
    vector = embedder.embed_query("low HP, far from opponent, full stamina")
    print(f"[embeddings] ok — vector length = {len(vector)}")
    print(f"[embeddings] first 5 dims: {vector[:5]}")
    # The "length" is the embedding dimension. nomic-embed-text = 768.
    # Every chunk we ever store will become a vector of this exact length.


def check_chat():
    llm = ChatOllama(model="llama3.1:8b", temperature=0)
    reply = llm.invoke("Reply with exactly the word: READY")
    print(f"[chat] ok — model said: {reply.content!r}")


if __name__ == "__main__":
    check_embeddings()
    check_chat()
