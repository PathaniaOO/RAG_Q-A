# 🧠 RAG Q&A System (Streamlit + pgvector)

A simple **Retrieval-Augmented Generation (RAG)** demo built with:  
- [Streamlit](https://streamlit.io/) for the UI  
- [Sentence-Transformers](https://www.sbert.net/) for embeddings  
- [Hugging Face Transformers](https://huggingface.co/transformers/) for text generation  
- [Postgres + pgvector](https://github.com/pgvector/pgvector) for vector similarity search  

---

## 📸 Flow
1. Documents are split into chunks (using `nltk.sent_tokenize`).  
2. Each chunk is embedded with `all-MiniLM-L6-v2` and stored in Postgres (`pgvector`).  
3. A user asks a question → it’s embedded and compared against stored chunks.  
4. The most relevant chunks are retrieved and given to a small LLM (`flan-t5-small`).  
5. The model generates an answer **based only on the retrieved context**.  

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/PathaniaOO/RAG_Q-A.git
cd RAG_Q-A


