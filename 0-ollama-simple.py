import openlit
import ollama

# Point to your OTLP collector or observability backend
openlit.init(otlp_endpoint="http://127.0.0.1:4318", collect_gpu_stats=True)

response = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": "Explain OpenTelemetry in one sentence."}]
)
print(response["message"]["content"])
