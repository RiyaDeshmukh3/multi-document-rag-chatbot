import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_FOLDER = "data"

def load_and_split():
    documents = []

    print("Files in data folder:", os.listdir(DATA_FOLDER))

    for file in os.listdir(DATA_FOLDER):
        if file.lower().endswith(".pdf"):
            print(f"\nLoading PDF: {file}")
            path = os.path.join(DATA_FOLDER, file)
            loader = PyPDFLoader(path)
            docs = loader.load()
            print(f"Pages extracted from {file}: {len(docs)}")
            documents.extend(docs)

    if not documents:
        print("❌ No text extracted from PDFs")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    print("=== STARTING INGESTION ===")
    chunks = load_and_split()
    print("=========================")
    print(f"Total chunks created: {len(chunks)}")

    if chunks:
        print("\nSample chunk:\n")
        print(chunks[0].page_content[:500])
