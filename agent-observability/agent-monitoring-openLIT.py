import openlit
from openai import OpenAI

# Auto-instruments OpenAI SDK calls AND collects local NVIDIA GPU metrics
openlit.init(
    otlp_endpoint="http://127.0.0.1:4318",
    application_name="local-support-agent",
    collect_gpu_stats=True,
)

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

@openlit.trace
def run_agent(prompt: str) -> str:
    response = client.chat.completions.create(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print(run_agent("Explain why observability matters for AI agents in 2 sentences."))
