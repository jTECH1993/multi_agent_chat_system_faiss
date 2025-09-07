# Simple Multi-Agent Chat System (FAISS Edition)

Uses **FAISS (faiss-cpu)** as the vector database (cosine similarity via inner product on L2-normalized TF‑IDF vectors).
Falls back to a lightweight in-memory vector store if FAISS isn't available in your local Python. Docker build installs FAISS.

## Run (Local)
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_scenarios
python -m src.run_console
```
## Run (Docker)
```
docker build -t multi-agent-chat-faiss .
mkdir -p outputs
docker run --rm -it -v "$PWD/outputs:/app/outputs" multi-agent-chat-faiss python -m src.run_scenarios
docker run --rm -it multi-agent-chat-faiss python -m src.run_console
```
