# src/ingest.py
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from src.config import settings
from src.database import init_db
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Map filenames to categories
FILE_CATEGORIES = {
    "ayurveda.txt": "ayurveda",
    "nutrition.txt": "nutrition",
    "sleep.txt": "sleep",
    "exercise.txt": "exercise",
}

def load_documents(docs_dir: str = "./knowledge_base/texts"):
    all_docs = []
    for filename, category in FILE_CATEGORIES.items():
        filepath = os.path.join(docs_dir, filename)
        if not os.path.exists(filepath):
            logger.warning(f"File not found: {filepath} — skipping")
            continue
        logger.info(f"Loading {filename}...")
        loader = TextLoader(filepath)
        docs = loader.load()
        for doc in docs:
            doc.metadata["category"] = category
            doc.metadata["filename"] = filename
        all_docs.extend(docs)
        logger.info(f"Loaded {filename} — {len(docs)} document")
    return all_docs

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Created {len(chunks)} chunks")
    return chunks

def store_in_pgvector(chunks):
    logger.info(f"Embedding {len(chunks)} chunks with OpenAI...")
    embeddings = OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key
    )
    db = PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=settings.collection_name,
        connection=settings.database_url,   # ← changed from connection_string
        pre_delete_collection=True
    )
    logger.info(f"Stored {len(chunks)} chunks in PostgreSQL")
    return db

def test_retrieval(db):
    results = db.similarity_search("PCOS diet recommendations", k=2)
    logger.info(f"Test search returned {len(results)} results")
    if results:
        logger.info(f"Preview: {results[0].page_content[:100]}...")

def run_ingestion():
    logger.info("=== Starting ingestion ===")
    init_db()
    documents = load_documents()
    if not documents:
        logger.error("No documents found.")
        return
    chunks = split_documents(documents)
    db = store_in_pgvector(chunks)
    test_retrieval(db)
    logger.info("=== Ingestion complete ===")

if __name__ == "__main__":
    run_ingestion()