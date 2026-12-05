import time
import openlit
import ollama

openlit.init(
    otlp_endpoint="http://127.0.0.1:4318",
    collect_gpu_stats=True,
)

prompts = [
    "Explain Prometheus in one sentence.",
    "What is Grafana used for?",
    "Define OpenTelemetry in 15 words.",
    "Why monitor LLM token usage?",
    "What is Time to First Token (TTFT)?",
]

for i, prompt in enumerate(prompts, start=1):
    print(f"[{i}/{len(prompts)}] Sending: {prompt}")
    resp = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
    )
    print("Reply:", resp["message"]["content"][:80], "...\n")
    time.sleep(5)

print("Waiting 10s for final metrics flush...")
time.sleep(10)
