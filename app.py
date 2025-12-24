import streamlit as st
import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------- CONFIG ----------
DATA_FOLDER = "data"
INDEX_FILE = "faiss.index"
META_FILE = "metadata.pkl"
MODEL_NAME = "google/flan-t5-large"

# ---------- LOAD MODELS ----------
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    llm = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    return embed_model, tokenizer, llm

embed_model, tokenizer, llm = load_models()

# ---------- LOAD VECTOR DB ----------
def load_index():
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, "rb") as f:
        texts = pickle.load(f)
    return index, texts

# ---------- RAG FUNCTIONS ----------
def retrieve_context(query, top_k=3):
    q_emb = embed_model.encode([query])
    index, texts = load_index()
    _, indices = index.search(q_emb, top_k)
    return "\n".join([texts[i] for i in indices[0]])

def generate_answer(question, context):
    prompt = f"""
You are a helpful assistant.

Using ONLY the information below, answer the question clearly.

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
        max_new_tokens=200,
        do_sample=False
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ---------- STREAMLIT UI ----------
st.set_page_config(page_title="Multi-Document RAG Chatbot", layout="centered")
st.title("📄 Multi-Document RAG Chatbot")
st.write("Ask questions from uploaded documents using AI.")

st.divider()

question = st.text_input("Ask a question:")

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            context = retrieve_context(question)
            answer = generate_answer(question, context)

        st.success("Answer:")
        st.write(answer)
