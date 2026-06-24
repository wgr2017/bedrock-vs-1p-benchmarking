"""
LLM Latency Benchmark — Bedrock Mantle (Responses API) vs OpenAI Direct API

Compares OpenAI models across three routes:
  1. Bedrock Mantle Responses API (basic, non-streaming)
  2. Bedrock Mantle Responses API (streaming)
  3. OpenAI Direct API (streaming via api.openai.com)

The Mantle endpoint provides the OpenAI Responses API with stateful conversation
management. This benchmark measures TTFT and TPS for both basic and streaming modes.

Note: The Responses API does not support max_tokens parameter, so all requests
generate responses of natural length based on the model's completion behavior.

Metrics: TTFT, TPS, input tokens, output tokens

Prerequisites:
  pip install boto3 matplotlib numpy openai

Authentication:
  Bedrock Mantle — Bedrock API key (from AWS Bedrock console)
  OpenAI Direct — OpenAI API key

Environment Variables:
  OPENAI_MODEL_ID        — OpenAI model ID (defaults to gpt-5.4)
  OPENAI_API_KEY         — API key for OpenAI Direct route
  BEDROCK_API_KEY        — Bedrock API key for Mantle endpoint
  BENCHMARK_RUNS         — Number of runs per combination (defaults to 10)

Usage:
  export OPENAI_API_KEY=sk-proj-...
  export BEDROCK_API_KEY=bedrock-...
  export OPENAI_MODEL_ID=gpt-5.5  # optional
  export BENCHMARK_RUNS=20        # optional
  python run.py
"""

import os
import random
import statistics
import time
from datetime import datetime, timezone

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from openai import OpenAI

from region_model_map import get_openai_model_id, resolve_bedrock_model_id

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N = int(os.environ.get("BENCHMARK_RUNS", "10"))
if N < 1:
    raise SystemExit(f"BENCHMARK_RUNS must be >= 1, got {N}")
if N > 100:
    print(f"WARNING: BENCHMARK_RUNS={N} is very high. This will take a long time.")

# Note: Responses API doesn't support max_tokens, so we only have one configuration
# We keep a list structure for consistency with the Anthropic benchmark
MAX_TOKENS_LIST = [0]  # 0 means no limit (natural completion length)
PROMPT = "generate a 5000 word story"
REGION = os.environ.get(
    "AWS_REGION_NAME", os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
)

# API Keys
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    print("WARNING: OPENAI_API_KEY not set — OpenAI Direct route will fail.")

BEDROCK_API_KEY = os.environ.get("BEDROCK_API_KEY", "").strip()
if not BEDROCK_API_KEY:
    print("WARNING: BEDROCK_API_KEY not set — Bedrock Mantle routes will fail.")

OPENAI_MODEL_ID = get_openai_model_id()
BEDROCK_MODEL_ID = resolve_bedrock_model_id(REGION, OPENAI_MODEL_ID)

# Mantle endpoint URL
MANTLE_BASE_URL = f"https://bedrock-mantle.{REGION}.api.aws/openai/v1"

# Three routes: (endpoint, mode)
ROUTES = [
    ("mantle", "basic"),      # Mantle non-streaming
    ("mantle", "streaming"),  # Mantle streaming
    ("direct", "streaming"),  # OpenAI Direct streaming
]

ROUTE_LABELS = {
    ("mantle", "basic"):     "Mantle Responses API (non-streaming)",
    ("mantle", "streaming"): "Mantle Responses API (streaming)",
    ("direct", "streaming"): "OpenAI Direct Streaming",
}

# Shorter labels for tables (to fit in PDF)
ROUTE_LABELS_SHORT = {
    ("mantle", "basic"):     "Mantle Resp Basic",
    ("mantle", "streaming"): "Mantle Resp Stream",
    ("direct", "streaming"): "Direct Stream",
}

# Build full combo list: (endpoint, mode)
# Note: We don't vary max_tokens since Responses API doesn't support it
COMBOS = []
for endpoint, mode in ROUTES:
    COMBOS.append((endpoint, mode))

# OpenAI clients
mantle_client = OpenAI(
    api_key=BEDROCK_API_KEY,
    base_url=MANTLE_BASE_URL,
) if BEDROCK_API_KEY else None

direct_client = OpenAI(
    api_key=OPENAI_API_KEY,
) if OPENAI_API_KEY else None


# ---------------------------------------------------------------------------
# Request functions — each returns (ttft, total_time, input_tokens, output_tokens)
# ---------------------------------------------------------------------------

def run_mantle_basic():
    """Bedrock Mantle Responses API (basic, non-streaming)."""
    if not mantle_client:
        raise RuntimeError("BEDROCK_API_KEY not set")

    t_start = time.perf_counter()

    # Responses API uses 'input' parameter and doesn't support max_tokens
    response = mantle_client.responses.create(
        model=BEDROCK_MODEL_ID,
        input=[{"role": "user", "content": PROMPT}],
        store=False,  # Don't store conversation state
    )

    total_time = time.perf_counter() - t_start

    # For basic requests, TTFT = total time (no streaming)
    ttft = total_time

    # Extract tokens from usage
    input_tokens = getattr(response.usage, "input_tokens", 0) if hasattr(response, "usage") else 0
    output_tokens = getattr(response.usage, "output_tokens", 0) if hasattr(response, "usage") else 0

    return ttft, total_time, input_tokens, output_tokens


def run_mantle_streaming():
    """Bedrock Mantle Responses API (streaming)."""
    if not mantle_client:
        raise RuntimeError("BEDROCK_API_KEY not set")

    t_start = time.perf_counter()
    ttft = None
    input_tokens = None
    output_tokens = None
    text_chunks = []

    # Responses API uses 'input' parameter and doesn't support max_tokens
    stream = mantle_client.responses.create(
        model=BEDROCK_MODEL_ID,
        input=[{"role": "user", "content": PROMPT}],
        stream=True,
        store=False,  # Don't store conversation state
    )

    for event in stream:
        # First content chunk marks TTFT
        if hasattr(event, "choices") and event.choices:
            delta = event.choices[0].delta
            if hasattr(delta, "content") and delta.content and ttft is None:
                ttft = time.perf_counter() - t_start
            if hasattr(delta, "content") and delta.content:
                text_chunks.append(delta.content)

        # Usage typically comes in final event
        if hasattr(event, "usage") and event.usage:
            if hasattr(event.usage, "input_tokens"):
                input_tokens = event.usage.input_tokens
            if hasattr(event.usage, "output_tokens"):
                output_tokens = event.usage.output_tokens

    total_time = time.perf_counter() - t_start

    # Fallback estimates if not provided
    if output_tokens is None:
        output_tokens = len("".join(text_chunks)) // 4
    if input_tokens is None:
        input_tokens = 0
    if ttft is None:
        ttft = total_time

    return ttft, total_time, input_tokens, output_tokens


def run_openai_direct_streaming():
    """OpenAI Direct API (streaming)."""
    if not direct_client:
        raise RuntimeError("OPENAI_API_KEY not set")

    t_start = time.perf_counter()
    ttft = None
    input_tokens = None
    output_tokens = None
    text_chunks = []

    # For comparison, use OpenAI Direct without max_tokens limit
    stream = direct_client.chat.completions.create(
        model=OPENAI_MODEL_ID,
        messages=[{"role": "user", "content": PROMPT}],
        stream=True,
        stream_options={"include_usage": True},
    )

    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta.content and ttft is None:
                ttft = time.perf_counter() - t_start
            if delta.content:
                text_chunks.append(delta.content)

        # Usage in final chunk
        if hasattr(chunk, "usage") and chunk.usage:
            if hasattr(chunk.usage, "prompt_tokens"):
                input_tokens = chunk.usage.prompt_tokens
            if hasattr(chunk.usage, "completion_tokens"):
                output_tokens = chunk.usage.completion_tokens

    total_time = time.perf_counter() - t_start

    if output_tokens is None:
        output_tokens = len("".join(text_chunks)) // 4
    if input_tokens is None:
        input_tokens = 0
    if ttft is None:
        ttft = total_time

    return ttft, total_time, input_tokens, output_tokens


def dispatch(endpoint, mode):
    if endpoint == "mantle" and mode == "basic":
        return run_mantle_basic()
    elif endpoint == "mantle" and mode == "streaming":
        return run_mantle_streaming()
    elif endpoint == "direct" and mode == "streaming":
        return run_openai_direct_streaming()
    else:
        raise ValueError(f"Unknown route: {endpoint}/{mode}")


def stats(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return float("nan"), float("nan")
    m = statistics.mean(valid)
    s = statistics.stdev(valid) if len(valid) > 1 else 0.0
    return m, s


def display_model_name(model_id: str) -> str:
    """Convert model ID to display name (e.g., gpt-5.4 -> GPT-5.4)."""
    if model_id.startswith("gpt-"):
        return model_id.replace("gpt-", "GPT-").upper()
    return model_id.upper()


# ---------------------------------------------------------------------------
# Run benchmark
# ---------------------------------------------------------------------------
print(f"Bedrock Mantle vs OpenAI Direct Benchmark — {len(COMBOS)} routes × {N} runs = {len(COMBOS)*N} requests")
print(f"Region: {REGION}")
print(f"Model: {OPENAI_MODEL_ID}")
print(f"Mantle URL: {MANTLE_BASE_URL}")
print("Note: Responses API does not support max_tokens - using natural completion length\n")

# key = (endpoint, mode)
# row  = (ttft, total_time, input_tokens, output_tokens, throughput)
results: dict[tuple, list] = {(e, m): [] for e, m in COMBOS}
counts: dict[tuple, int] = {(e, m): 0 for e, m in COMBOS}
pool = list(COMBOS)
total = len(COMBOS) * N
done = 0

while pool:
    endpoint, mode = random.choice(pool)
    key = (endpoint, mode)
    try:
        ttft, total_time, in_tok, out_tok = dispatch(endpoint, mode)
        decode = total_time - ttft
        tps = out_tok / decode if decode > 0 else 0
        results[key].append((ttft, total_time, in_tok, out_tok, tps))
    except Exception as e:
        import traceback
        print(f"  ERROR [{endpoint}/{mode}]: {e}")
        print(f"  Traceback: {traceback.format_exc()}")
        results[key].append(None)

    counts[key] += 1
    done += 1
    n = counts[key]
    r = results[key][-1]
    tag = f"{endpoint}/{mode}"
    if r:
        print(
            f"[{done}/{total}] ({n}/{N}) [{tag}] "
            f"ttft={r[0]:.3f}s  total={r[1]:.3f}s  "
            f"in={r[2]}  out={r[3]}  tps={r[4]:.1f}"
        )
    else:
        print(f"[{done}/{total}] ({n}/{N}) [{tag}]  FAILED")

    if counts[key] >= N:
        pool.remove((endpoint, mode))


# ---------------------------------------------------------------------------
# Summarise
# ---------------------------------------------------------------------------
# summary[(endpoint,mode)] = {ttft, ttft_std, tps, tps_std, in_tok, out_tok}
summary: dict[tuple, dict] = {}
for route in ROUTES:
    endpoint, mode = route
    rows = results.get((endpoint, mode), [])
    ttfts = [r[0] for r in rows if r]
    tps_v = [r[4] for r in rows if r]
    in_v = [r[2] for r in rows if r]
    out_v = [r[3] for r in rows if r]
    ttft_m, ttft_s = stats(ttfts)
    tps_m, tps_s = stats(tps_v)
    in_m, _ = stats(in_v)
    out_m, _ = stats(out_v)
    summary[route] = {
        "ttft": ttft_m, "ttft_std": ttft_s,
        "tps": tps_m, "tps_std": tps_s,
        "in_tok": in_m, "out_tok": out_m,
    }

# Check if OpenAI Direct completely failed (all None results)
openai_direct_route = ("direct", "streaming")
openai_direct_failed = False
if openai_direct_route in results:
    openai_direct_rows = results[openai_direct_route]
    if all(r is None for r in openai_direct_rows):
        openai_direct_failed = True
        print("\nWARNING: OpenAI Direct API failed for all requests (likely quota/auth issue)")
        print("Generating report with Bedrock Mantle routes only\n")

# Filter routes for reporting - exclude OpenAI Direct if it completely failed
REPORTING_ROUTES = [r for r in ROUTES if not (openai_direct_failed and r == openai_direct_route)]

# Console summary
print("\n" + "=" * 100)
if openai_direct_failed:
    print("RESULTS SUMMARY — Bedrock Mantle (Responses API)")
    print("Note: OpenAI Direct API unavailable (quota/auth issue)")
else:
    print("RESULTS SUMMARY — Bedrock Mantle (Responses API) vs OpenAI Direct")
print("=" * 100)
print(f"\n{'─'*100}")
print(f"    {'Route':<40} {'TTFT (s)':>14} {'TPS':>14} {'In':>6} {'Out':>6}")
print(f"    {'-'*40} {'-'*14} {'-'*14} {'-'*6} {'-'*6}")
for route in REPORTING_ROUTES:
    s = summary[route]
    lbl = ROUTE_LABELS[route]
    if s["ttft"] != s["ttft"]:
        print(f"    {lbl:<40} {'N/A':>14} {'N/A':>14} {'N/A':>6} {'N/A':>6}")
    else:
        print(
            f"    {lbl:<40} "
            f"{s['ttft']:>5.3f}±{s['ttft_std']:<5.3f}  "
            f"{s['tps']:>5.1f}±{s['tps_std']:<5.1f}  "
            f"{s['in_tok']:>5.0f} {s['out_tok']:>5.0f}"
        )


# ---------------------------------------------------------------------------
# Plot — Single comparison chart (no max_tokens variation)
# ---------------------------------------------------------------------------
COLORS = {
    ("mantle", "basic"):     "#6366f1",   # indigo
    ("mantle", "streaming"): "#818cf8",   # lighter indigo
    ("direct", "streaming"): "#10b981",   # emerald
}

out_dir = os.environ.get("BENCHMARK_OUTPUT_DIR") or os.path.dirname(__file__) or "."
os.makedirs(out_dir, exist_ok=True)
n_routes = len(REPORTING_ROUTES)
width = 0.8 / n_routes
offsets = [(i - (n_routes - 1) / 2) * width for i in range(n_routes)]
tier_chart_paths: dict[int, str] = {}

def _style_ax(ax):
    ax.set_facecolor("#f8fafc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#475569")
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)

def _nan0(v):
    return 0 if v != v else v

# Single comparison chart
x = np.arange(1)  # Single comparison

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor("#f8fafc")
for ax in (ax1, ax2):
    _style_ax(ax)

for i, route in enumerate(REPORTING_ROUTES):
    ttft_m = _nan0(summary[route]["ttft"])
    ttft_s = _nan0(summary[route]["ttft_std"])
    ax1.bar(x + offsets[i], [ttft_m], width, label=ROUTE_LABELS[route],
            color=COLORS[route], zorder=3, alpha=0.9, yerr=[ttft_s],
            error_kw={"ecolor": "#475569", "capsize": 2, "linewidth": 0.8})

    tps_m = _nan0(summary[route]["tps"])
    tps_s = _nan0(summary[route]["tps_std"])
    ax2.bar(x + offsets[i], [tps_m], width, label=ROUTE_LABELS[route],
            color=COLORS[route], zorder=3, alpha=0.9, yerr=[tps_s],
            error_kw={"ecolor": "#475569", "capsize": 2, "linewidth": 0.8})

ax1.set_title("Time to First Token (TTFT)", fontsize=13, fontweight="bold",
               color="#1e293b", pad=12)
ax1.set_ylabel("seconds", color="#475569", fontsize=10)
ax1.set_xticks(x)
ax1.set_xticklabels([display_model_name(OPENAI_MODEL_ID)], fontsize=9, color="#1e293b")
ax1.set_ylim(0, max(0.1, ax1.get_ylim()[1] * 1.15))

ax2.set_title("Throughput (tokens/sec)", fontsize=13, fontweight="bold",
               color="#1e293b", pad=12)
ax2.set_ylabel("tokens / second", color="#475569", fontsize=10)
ax2.set_xticks(x)
ax2.set_xticklabels([display_model_name(OPENAI_MODEL_ID)], fontsize=9, color="#1e293b")
ax2.set_ylim(0, max(1, ax2.get_ylim()[1] * 1.15))

handles = [mpatches.Patch(color=COLORS[r], label=ROUTE_LABELS[r]) for r in REPORTING_ROUTES]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9,
           frameon=False, bbox_to_anchor=(0.5, -0.08), labelcolor="#1e293b")
title = f"Bedrock Mantle — {display_model_name(OPENAI_MODEL_ID)}  (n={N})" if openai_direct_failed else f"Bedrock Mantle vs OpenAI Direct — {display_model_name(OPENAI_MODEL_ID)}  (n={N})"
fig.suptitle(title, fontsize=13, color="#1e293b", y=1.01)
plt.tight_layout()
fname = f"benchmark_mantle_direct.png"
plt.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close(fig)
chart_path = fname
print(f"Saved {fname}")


# ---------------------------------------------------------------------------
# Generate markdown report
# ---------------------------------------------------------------------------
md_path = os.path.join(out_dir, "report.md")
ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

L = []  # lines
title = f"Bedrock Mantle — {display_model_name(OPENAI_MODEL_ID)} Latency Benchmark" if openai_direct_failed else f"Bedrock Mantle vs OpenAI Direct API — {display_model_name(OPENAI_MODEL_ID)} Latency Benchmark"
L.append(f"# {title}\n")
L.append(f"**Date:** {ts}  ")
L.append(f"**Region:** {REGION}  ")
L.append(f"**Runs per route:** {N}  ")
L.append(f"**Prompt:** `{PROMPT}`\n")

if openai_direct_failed:
    L.append("**Note:** OpenAI Direct API was unavailable during this benchmark run (quota/authentication issue). Report contains Bedrock Mantle routes only.\n")

L.append("## Test Matrix\n")
L.append("| Route Label | Endpoint | Mode | Description |")
L.append("|-------------|----------|------|-------------|")
for route in REPORTING_ROUTES:
    endpoint, mode = route
    if route == ("mantle", "basic"):
        L.append("| Mantle Resp Basic | Bedrock Mantle | Non-streaming | Responses API basic request |")
    elif route == ("mantle", "streaming"):
        L.append("| Mantle Resp Stream | Bedrock Mantle | Streaming | Responses API streaming request |")
    elif route == ("direct", "streaming"):
        L.append("| Direct Stream | OpenAI Direct | Streaming | OpenAI Direct API (api.openai.com) |")
L.append("")

L.append("## About Bedrock Mantle\n")
if openai_direct_failed:
    L.append(
        "The Bedrock Mantle endpoint provides the OpenAI Responses API, enabling stateful "
        "conversation management and compatibility with OpenAI SDKs. This benchmark evaluates "
        "both basic (non-streaming) and streaming modes.\n\n"
        "**Note:** The Responses API does not support max_tokens parameter, so all requests "
        "generate responses of natural length based on the model's completion behavior.\n"
    )
else:
    L.append(
        "The Bedrock Mantle endpoint provides the OpenAI Responses API, enabling stateful "
        "conversation management and compatibility with OpenAI SDKs. This benchmark compares "
        "both basic (non-streaming) and streaming modes against the OpenAI Direct API.\n\n"
        "**Note:** The Responses API does not support max_tokens parameter, so all requests "
        "generate responses of natural length based on the model's completion behavior.\n"
    )

L.append("## Model\n")
L.append(f"- Model ID: `{OPENAI_MODEL_ID}`")
L.append(f"- Mantle Endpoint: `{MANTLE_BASE_URL}`")
L.append("")

# Chart
L.append("---\n")
L.append("## Performance Comparison\n")
L.append(f"![Benchmark Results]({chart_path})\n")

# TTFT comparison table
L.append("### TTFT Comparison (seconds — lower is better)\n")
header = "| Route |"
sep = "|---|"
for route in REPORTING_ROUTES:
    header += f" {ROUTE_LABELS_SHORT[route]} |"
    sep += "---:|"
L.append(header)
L.append(sep)

row = f"| {display_model_name(OPENAI_MODEL_ID)} |"
for route in REPORTING_ROUTES:
    s = summary[route]
    if s["ttft"] != s["ttft"]:
        row += " N/A |"
    else:
        row += f" {s['ttft']:.3f} ± {s['ttft_std']:.3f} |"
L.append(row)
L.append("")

# TPS comparison table
L.append("### TPS Comparison (tokens/sec — higher is better)\n")
header = "| Route |"
sep = "|---|"
for route in REPORTING_ROUTES:
    header += f" {ROUTE_LABELS_SHORT[route]} |"
    sep += "---:|"
L.append(header)
L.append(sep)

row = f"| {display_model_name(OPENAI_MODEL_ID)} |"
for route in REPORTING_ROUTES:
    s = summary[route]
    if s["tps"] != s["tps"]:
        row += " N/A |"
    else:
        row += f" {s['tps']:.1f} ± {s['tps_std']:.1f} |"
L.append(row)
L.append("")

# Overhead analysis: Mantle vs OpenAI Direct (only if OpenAI Direct succeeded)
if not openai_direct_failed:
    L.append("### Mantle vs OpenAI Direct Overhead\n")
    L.append("| Route | TTFT | Direct TTFT | Δ TTFT (ms) | TPS | Direct TPS | Δ TPS (%) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    s_direct = summary[("direct", "streaming")]
    for route in REPORTING_ROUTES:
        if route == ("direct", "streaming"):
            continue
        s_route = summary[route]
        lbl = ROUTE_LABELS_SHORT[route]
        if s_route["ttft"] != s_route["ttft"] or s_direct["ttft"] != s_direct["ttft"]:
            L.append(f"| {lbl} | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        d_ttft = (s_route["ttft"] - s_direct["ttft"]) * 1000  # ms
        d_tps = ((s_route["tps"] - s_direct["tps"]) / s_direct["tps"] * 100) if s_direct["tps"] > 0 else 0
        L.append(
            f"| {lbl} "
            f"| {s_route['ttft']:.3f} | {s_direct['ttft']:.3f} "
            f"| {d_ttft:+.0f} "
            f"| {s_route['tps']:.1f} | {s_direct['tps']:.1f} "
            f"| {d_tps:+.1f}% |"
        )
    L.append("")
else:
    # Compare Mantle Basic vs Mantle Streaming instead
    L.append("### Mantle Basic vs Streaming\n")
    L.append("| Metric | Basic | Streaming | Difference |")
    L.append("|---|---:|---:|---:|")
    s_basic = summary[("mantle", "basic")]
    s_stream = summary[("mantle", "streaming")]
    if s_basic["ttft"] == s_basic["ttft"] and s_stream["ttft"] == s_stream["ttft"]:
        d_ttft = (s_basic["ttft"] - s_stream["ttft"]) * 1000
        L.append(f"| TTFT (seconds) | {s_basic['ttft']:.3f} | {s_stream['ttft']:.3f} | {d_ttft:+.0f} ms |")
    if s_basic["tps"] == s_basic["tps"] and s_stream["tps"] == s_stream["tps"]:
        d_tps_pct = ((s_basic["tps"] - s_stream["tps"]) / s_stream["tps"] * 100) if s_stream["tps"] > 0 else 0
        L.append(f"| TPS (tokens/sec) | {s_basic['tps']:.1f} | {s_stream['tps']:.1f} | {d_tps_pct:+.1f}% |")
    L.append("")

# Key takeaways
L.append("---\n")
L.append("## Key Takeaways\n")
L.append("### Mantle Basic vs Streaming\n")
L.append(
    "The basic (non-streaming) mode waits for the entire response before returning, "
    "while streaming mode delivers tokens incrementally. Streaming typically shows better "
    "TTFT (time to first token) as the first token arrives earlier.\n"
)

if not openai_direct_failed:
    L.append("### Mantle vs OpenAI Direct\n")
    L.append(
        "The overhead analysis tables above compare Bedrock Mantle routes against the OpenAI "
        "Direct API baseline. Positive Δ TTFT means Mantle is slower to first token; "
        "negative Δ TPS means lower throughput compared to OpenAI Direct.\n"
    )
    L.append("### When to Use Which\n")
    L.append("| Use Case | Recommendation |")
    L.append("|----------|---------------|")
    L.append("| Lowest possible latency | OpenAI Direct API or Mantle Streaming |")
    L.append("| Stateful conversation management | Mantle Responses API (with `store=true`) |")
    L.append("| AWS-native with IAM auth, VPC endpoints | Mantle (requires Bedrock API key) |")
    L.append("| OpenAI SDK compatibility | Both Mantle and OpenAI Direct |")
    L.append("| Simple request/response (no streaming needed) | Mantle Basic |")
else:
    L.append("### When to Use Which\n")
    L.append("| Use Case | Recommendation |")
    L.append("|----------|---------------|")
    L.append("| Lowest latency within AWS | Mantle Streaming |")
    L.append("| Stateful conversation management | Mantle Responses API (with `store=true`) |")
    L.append("| AWS-native with IAM auth, VPC endpoints | Mantle (requires Bedrock API key) |")
    L.append("| Simple request/response (no streaming needed) | Mantle Basic |")
L.append("")

# Raw data
L.append("---\n")
L.append("## Raw Data\n")
L.append("<details>")
L.append("<summary>Click to expand per-request results</summary>\n")
L.append(
    "| Endpoint | Mode | Run | TTFT (s) | Total (s) | "
    "In Tok | Out Tok | TPS |"
)
L.append("|---|---|---:|---:|---:|---:|---:|---:|")
for endpoint, mode in COMBOS:
    for idx, row in enumerate(results.get((endpoint, mode), []), 1):
        if row is None:
            L.append(f"| {endpoint} | {mode} | {idx} | FAIL | — | — | — | — |")
        else:
            L.append(
                f"| {endpoint} | {mode} | {idx} | "
                f"{row[0]:.3f} | {row[1]:.3f} | {row[2]} | {row[3]} | {row[4]:.1f} |"
            )
L.append("\n</details>\n")

with open(md_path, "w") as f:
    f.write("\n".join(L))

print(f"\nSaved {md_path}")
print("Done.")
