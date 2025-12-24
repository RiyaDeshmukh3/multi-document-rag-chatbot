import os
import faiss
import pickle
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

DATA_FOLDER = "data"
INDEX_FILE = "faiss.index"
META_FILE = "metadata.pkl"

def load_and_split():
    documents = []
    for file in os.listdir(DATA_FOLDER):
        if file.lower().endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_FOLDER, file))
            documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)

def build_faiss_index(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [c.page_content for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)
    with open(META_FILE, "wb") as f:
        pickle.dump(texts, f)

    print("✅ FAISS index created and saved.")

if __name__ == "__main__":
    print("Building vector store...")
    chunks = load_and_split()
    build_faiss_index(chunks)
