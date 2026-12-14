"""Index the knowledge base in Chroma and retrieve relevant chunks.

Chunk size: all-MiniLM-L6-v2 only reads the first ~256 tokens (~1,000
characters) of a text and silently ignores the rest. A whole article is
~2,500 characters, so we split into ~800-character chunks (with 100 characters
of overlap so a sentence cut at a boundary still appears whole in one chunk).
Each chunk starts with the article title so it still makes sense on its own.
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from triage.config import get_embeddings
from triage.data import ROOT

KB_DIR = ROOT / "data" / "kb"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "shopnest_kb"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def parse_article(path: Path) -> tuple[dict, str, str]:
    """Split an article into (front-matter dict, title, body)."""
    text = path.read_text(encoding="utf-8")
    _, front, body = text.split("---", 2)  # file starts with '---'
    meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
    body = body.strip()
    title = body.splitlines()[0].lstrip("# ").strip()
    return meta, title, body


def load_chunks(kb_dir: Path = KB_DIR) -> list[Document]:
    """Read every article and split it into chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        meta, title, body = parse_article(path)
        for piece in splitter.split_text(body):
            if not piece.startswith("# "):
                piece = f"# {title}\n{piece}"
            chunks.append(Document(
                page_content=piece,
                metadata={"category": meta["category"], "intent": meta["intent"],
                          "title": title, "source": path.name},
            ))
    return chunks


def _store() -> Chroma:
    return Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(),
                  persist_directory=str(CHROMA_DIR))


def build_index() -> int:
    """Rebuild the Chroma index from scratch. Returns the number of chunks."""
    chunks = load_chunks()
    if not chunks:
        raise RuntimeError("No articles in data/kb/. Run: .venv\\Scripts\\python -m triage.cli build-kb")
    # Delete the old collection (not the folder) so no stale chunks remain.
    # Deleting the collection is safer on Windows than deleting open files.
    _store().delete_collection()
    _store().add_documents(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(list(KB_DIR.glob('*.md')))} articles into {CHROMA_DIR.name}/")
    return len(chunks)


def get_retriever(k: int = 3):
    """A retriever returning the k most similar chunks."""
    return _store().as_retriever(search_kwargs={"k": k})
