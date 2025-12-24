import faiss
import pickle
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- FILE PATHS ----------------
INDEX_FILE = "faiss.index"
META_FILE = "metadata.pkl"

# ---------------- LOAD MODELS ----------------
print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading LLM (this may take time first run)...")
MODEL_NAME = "google/flan-t5-large"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
llm = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ---------------- LOAD VECTOR STORE ----------------
def load_index():
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, "rb") as f:
        texts = pickle.load(f)
    return index, texts

# ---------------- RETRIEVAL ----------------
def retrieve_context(query, top_k=8):
    """
    Converts question to embedding and retrieves top-k
    relevant chunks from FAISS vector store.
    """
    q_emb = embed_model.encode([query])
    index, texts = load_index()
    _, indices = index.search(q_emb, top_k)

    context = "\n".join([texts[i] for i in indices[0]])
    return context

# ---------------- GENERATION ----------------
def generate_answer(question, context):
    """
    Generates answer using retrieved context
    """
    prompt = f"""
You are an expert biology teacher.

Using ONLY the information from the context below,
FIRST explain what animals are,
THEN list their main characteristics clearly.

If multiple points exist, combine them into a clear explanation.

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=768
    )

    outputs = llm.generate(
        **inputs,
        max_new_tokens=250,
        do_sample=False
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ---------------- MAIN LOOP ----------------
if __name__ == "__main__":
    print("\n🤖 Multi-Document RAG Chatbot (Local LLM)")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Ask a question: ")

        if question.lower() == "exit":
            print("Exiting chatbot.")
            break

        context = retrieve_context(question)
        answer = generate_answer(question, context)

        print("\n✅ Answer:\n")
        print(answer)
        print("\n" + "-" * 60 + "\n")
