import json
import time
from openai import OpenAI
from prometheus_client import Counter, Histogram, start_http_server

# --- 1. Define Prometheus Metrics ---
AGENT_RUNS = Counter(
    "agent_runs_total",
    "Total agentic workflow executions",
    ["status"],  # success | max_iterations | error
)
AGENT_ITERATIONS = Histogram(
    "agent_iterations_per_run",
    "Number of reasoning loops per agent run",
    buckets=[1, 2, 3, 4, 5, 10],
)
LLM_LATENCY = Histogram(
    "agent_llm_call_duration_seconds",
    "Latency of local GPU LLM calls",
    ["model"],
)
LLM_TOKENS = Counter(
    "agent_llm_tokens_total",
    "Total tokens processed by the local LLM",
    ["model", "type"],  # prompt | completion
)
TOOL_CALLS = Counter(
    "agent_tool_calls_total",
    "Total tool invocations by the agent",
    ["tool_name", "status"],  # success | error
)

# --- 2. Configure Local Ollama Client ---
MODEL_NAME = "qwen2.5:7b"
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# --- 3. Define Local Tools ---
def get_order_status(order_id: str) -> str:
    mock_db = {"ORD-101": "Shipped via Express", "ORD-102": "Processing"}
    return mock_db.get(order_id, "Order not found")

def calculate_refund(amount: float, fee_percent: float = 5.0) -> str:
    refund = round(amount * (1 - fee_percent / 100), 2)
    return f"${refund}"

TOOL_REGISTRY = {
    "get_order_status": get_order_status,
    "calculate_refund": calculate_refund,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up the shipping status of an order ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": "Calculate net refund amount after restocking fee.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "fee_percent": {"type": "number"},
                },
                "required": ["amount"],
            },
        },
    },
]

# --- 4. Instrumented Orchestration Loop ---
def run_agent(user_prompt: str, max_iterations: int = 5) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful support agent. Use tools when needed."},
        {"role": "user", "content": user_prompt},
    ]

    for iteration in range(1, max_iterations + 1):
        start_time = time.perf_counter()
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS_SCHEMA,
        )
        LLM_LATENCY.labels(model=MODEL_NAME).observe(time.perf_counter() - start_time)

        # Record token usage
        if response.usage:
            LLM_TOKENS.labels(model=MODEL_NAME, type="prompt").inc(response.usage.prompt_tokens)
            LLM_TOKENS.labels(model=MODEL_NAME, type="completion").inc(response.usage.completion_tokens)

        msg = response.choices[0].message
        messages.append(msg)

        # Check if the model requested tool calls
        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)
                try:
                    result = TOOL_REGISTRY[name](**args)
                    TOOL_CALLS.labels(tool_name=name, status="success").inc()
                except Exception as exc:
                    result = f"Error: {exc}"
                    TOOL_CALLS.labels(tool_name=name, status="error").inc()

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                })
        else:
            AGENT_ITERATIONS.observe(iteration)
            AGENT_RUNS.labels(status="success").inc()
            return msg.content or ""

    AGENT_ITERATIONS.observe(max_iterations)
    AGENT_RUNS.labels(status="max_iterations").inc()
    return "Stopped: reached maximum loop iterations."


if __name__ == "__main__":
    # Expose metrics at http://localhost:8000/metrics
    start_http_server(8000)
    print("Prometheus metrics exposed on http://localhost:8000/metrics")

    prompts = [
        "Check the status of order ORD-101.",
        "What is the refund for a $200 item with a 10% fee?",
        "Check order ORD-102 and also calculate the refund on $150 with default fee.",
    ]

    # Run continuously so you can watch live metrics populate in Grafana
    while True:
        for p in prompts:
            print(f"\nUser: {p}")
            answer = run_agent(p)
            print(f"Agent: {answer}")
            time.sleep(3)
