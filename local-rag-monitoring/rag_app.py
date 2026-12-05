import time
import ollama
import chromadb
from fastapi import FastAPI
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

app = FastAPI()

# --- 1. Define Prometheus Metrics ---
RAG_REQUESTS = Counter("rag_requests_total", "Total RAG queries", ["status"])
RETRIEVAL_LATENCY = Histogram("rag_retrieval_duration_seconds", "Vector DB retrieval latency")
GENERATION_LATENCY = Histogram("rag_generation_duration_seconds", "LLM generation latency")
TOP_DISTANCE = Histogram("rag_top_doc_distance", "Cosine distance of top retrieved chunk (lower is better)")
TOKENS_TOTAL = Counter("rag_tokens_total", "Total LLM tokens processed", ["type"])

# --- 2. Initialize Local Vector Store (ChromaDB) ---
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="local_docs")

sample_docs = [
    "Refunds for hardware purchases are processed within 5 business days of return receipt.",
    "Standard shipping takes 3 to 5 business days; express shipping takes 1 to 2 business days.",
    "Our support team operates Monday through Friday from 9 AM to 6 PM EST.",
    "NVIDIA DCGM Exporter exposes GPU utilization, VRAM, and temperature metrics on port 9400.",
]

for idx, text in enumerate(sample_docs):
    emb = ollama.embeddings(model="nomic-embed-text", prompt=text)["embedding"]
    collection.add(ids=[f"doc_{idx}"], embeddings=[emb], documents=[text])

# --- 3. Instrumented RAG Endpoint ---
@app.get("/query")
def query_rag(q: str):
    try:
        # Stage A: Embed & Retrieve
        t0 = time.perf_counter()
        query_emb = ollama.embeddings(model="nomic-embed-text", prompt=q)["embedding"]
        results = collection.query(query_embeddings=[query_emb], n_results=2)
        RETRIEVAL_LATENCY.observe(time.perf_counter() - t0)

        docs = results["documents"][0]
        distances = results["distances"][0]
        if distances:
            TOP_DISTANCE.observe(distances[0])

        context = "\n".join(docs)

        # Stage B: Generate on Local GPU
        t1 = time.perf_counter()
        response = ollama.chat(
            model="llama3.1",
            messages=[
                {"role": "system", "content": f"Answer strictly using this context:\n{context}"},
                {"role": "user", "content": q},
            ],
        )
        GENERATION_LATENCY.observe(time.perf_counter() - t1)

        # Record Ollama token telemetry
        TOKENS_TOTAL.labels(type="prompt").inc(response.get("prompt_eval_count", 0))
        TOKENS_TOTAL.labels(type="completion").inc(response.get("eval_count", 0))
        RAG_REQUESTS.labels(status="success").inc()

        return {
            "answer": response["message"]["content"],
            "retrieved_docs": docs,
            "top_distance": distances[0] if distances else None,
        }
    except Exception as e:
        RAG_REQUESTS.labels(status="error").inc()
        return {"error": str(e)}

# --- 4. Prometheus Scrape Endpoint ---
@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
