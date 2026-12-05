import argparse
import asyncio
import random
import time
import httpx

IN_DOMAIN_QUERIES = [
    "How long do hardware refunds take?",
    "What is the difference between standard and express shipping?",
    "When is the support team available?",
    "What port does NVIDIA DCGM Exporter use for metrics?",
    "Can I reach support on Saturday?",
    "How fast is express shipping?",
    "Which GPU metrics does DCGM Exporter expose?",
]

OUT_OF_DOMAIN_QUERIES = [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    "Explain quantum entanglement in one sentence.",
    "Who won the 2011 Cricket World Cup?",
]

async def worker(worker_id: int, client: httpx.AsyncClient, url: str, delay: float, stop_time: float | None):
    while stop_time is None or time.monotonic() < stop_time:
        # 75% in-domain, 25% out-of-domain to create visible variance in top_doc_distance
        is_in_domain = random.random() < 0.75
        query = random.choice(IN_DOMAIN_QUERIES if is_in_domain else OUT_OF_DOMAIN_QUERIES)
        tag = "IN " if is_in_domain else "OUT"

        t0 = time.perf_counter()
        try:
            resp = await client.get(url, params={"q": query}, timeout=60.0)
            elapsed = time.perf_counter() - t0
            data = resp.json()
            dist = data.get("top_distance")
            dist_str = f"{dist:.3f}" if isinstance(dist, (int, float)) else "N/A"
            print(f"[W{worker_id}] {resp.status_code} | {tag} | {elapsed:5.2f}s | dist={dist_str} | {query}")
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"[W{worker_id}] ERR | {tag} | {elapsed:5.2f}s | {e}")

        # Add slight jitter so requests don't fire in lockstep
        await asyncio.sleep(random.uniform(delay * 0.5, delay * 1.5))

async def main():
    parser = argparse.ArgumentParser(description="RAG Demo Traffic Generator")
    parser.add_argument("--url", default="http://localhost:8000/query", help="RAG query endpoint")
    parser.add_argument("--workers", type=int, default=2, help="Number of concurrent workers")
    parser.add_argument("--delay", type=float, default=1.0, help="Average pause (seconds) between requests per worker")
    parser.add_argument("--duration", type=float, default=0, help="Run duration in seconds (0 = run until Ctrl+C)")
    args = parser.parse_args()

    stop_time = time.monotonic() + args.duration if args.duration > 0 else None
    print(f"Starting traffic -> {args.url} | workers={args.workers}, delay={args.delay}s (Ctrl+C to stop)\n")

    async with httpx.AsyncClient() as client:
        tasks = [
            asyncio.create_task(worker(i + 1, client, args.url, args.delay, stop_time))
            for i in range(args.workers)
        ]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nTraffic generator stopped.")
