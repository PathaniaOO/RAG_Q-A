import os
import atexit
import psycopg2
import nltk
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Page config
st.set_page_config(page_title="RAG QnA", page_icon="🧠", layout="wide")

# Setup
nltk.download("punkt", quiet=True)
load_dotenv()

EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GEN_MODEL = os.getenv("GEN_MODEL", "google/flan-t5-small")

# instantiate models (may take time on first run)
model = SentenceTransformer(EMBED_MODEL)
gen_pipe = pipeline("text2text-generation", model=GEN_MODEL)

# DB connection (cached across Streamlit reruns)
@st.cache_resource
def get_connection():
    return psycopg2.connect(
        host=os.getenv("PGHOST"),
        database=os.getenv("PGDATABASE"),
        user=os.getenv("PGUSER"),
        password=os.getenv("PGPASSWORD"),
        port=os.getenv("PGPORT")
    )

conn = get_connection()
atexit.register(conn.close)

# Ensure table exists
EMBED_DIM = model.get_sentence_embedding_dimension()
with conn.cursor() as cur:
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id bigserial PRIMARY KEY,
            content text,
            embedding vector({EMBED_DIM})
        );
        """
    )
conn.commit()

# Helpers
def chunk_text(text, mx_sentences=1):
    sentences = nltk.sent_tokenize(text)
    chunks = []
    for i in range(0, len(sentences), mx_sentences):
        chunk = " ".join(sentences[i:i+mx_sentences]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks

def unique_preserve_order(items):
    seen, out = set(), []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out

def preview(text, max_len=140):
    return text if len(text) <= max_len else text[:max_len].rstrip() + "..."

def get_relevant_with_scores(question, top_k=10):
    q_emb = model.encode(question).tolist()
    q_emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
    with conn.cursor() as cur:
        cur.execute(
            "SELECT content, embedding <-> %s::vector AS dist FROM document_chunks ORDER BY dist LIMIT %s",
            (q_emb_str, top_k)
        )
        return cur.fetchall()

# Sidebar settings
st.sidebar.title("⚙️ Settings")
top_k = st.sidebar.slider("Top-K Chunks", 1, 10, 5)

# Demo documents and ingest
raw_documents = [
    "Elden Ring is a 2022 action role-playing game developed by FromSoftware.",
    "Dark Souls is an earlier series by the same developer.",
    "Sekiro: Shadows Die Twice is another FromSoftware game, released in 2019.",
    "Bloodborne is a gothic action RPG developed exclusively for PlayStation.",
    "FromSoftware is a Japanese video game developer founded in 1986.",
    "Their games are known for high difficulty and deep lore.",
    "Hidetaka Miyazaki is the director behind most of these games."
]


# Build unique chunks
documents, seen = [], set()
for doc in raw_documents:
    for chunk in chunk_text(doc, mx_sentences=1):
        c = chunk.strip()
        if not c or c in seen:
            continue
        seen.add(c)
        documents.append(c)

# Insert into DB if empty
with conn.cursor() as cur:
    cur.execute("SELECT COUNT(*) FROM document_chunks;")
    count = cur.fetchone()[0]

if count == 0:
    for doc in documents:
        emb = model.encode(doc).tolist()
        emb_str = "[" + ",".join(str(float(x)) for x in emb) + "]"
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO document_chunks (content, embedding) VALUES (%s, %s::vector)",
                (doc, emb_str)
            )
    conn.commit()

# Main UI
st.title("🧠 RAG QnA")

col1, col2 = st.columns([1, 2])

with col1:
    question = st.text_input("❓ Ask a question:")

with col2:
    if question:
        st.subheader("🔍 Relevant Chunks")
        rows = get_relevant_with_scores(question, top_k=top_k)

        if not rows:
            st.warning("No context found.")
        else:
            # tune this threshold for your embeddings / metric
            DIST_THRESHOLD = 1.2
            best_dist = rows[0][1]

            if best_dist is None or best_dist > DIST_THRESHOLD:
                st.warning("I don't have enough context to answer.")
            else:
                relevant_chunks = unique_preserve_order([r[0] for r in rows])[:top_k]

                for i, chunk in enumerate(relevant_chunks, start=1):
                    with st.expander(f"📄 Chunk {i}"):
                        st.write(chunk)

                context = "\n".join(relevant_chunks)
                prompt = (
                    "You are an assistant that answers using ONLY the context below. "
                    "If the answer is not contained in the context, reply: 'I don't know.'\n\n"
                    f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
                )

                st.subheader("💡 Answer")
                with st.spinner("Thinking..."):
                    result = gen_pipe(
                        prompt,
                        max_length=140,
                        num_beams=4,
                        do_sample=False,
                        early_stopping=True
                    )
                    answer = result[0]["generated_text"].strip()
                    st.success(answer)

