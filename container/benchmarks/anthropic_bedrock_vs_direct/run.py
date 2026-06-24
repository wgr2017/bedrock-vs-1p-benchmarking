"""
LLM Latency Benchmark — Bedrock (LiteLLM + boto3) vs Anthropic Direct API

Compares Claude models across five routes:
  1. LiteLLM  → bedrock/converse/  (ConverseStream)
  2. LiteLLM  → bedrock/invoke/    (InvokeModelWithResponseStream)
  3. boto3    → client.converse_stream()
  4. boto3    → client.invoke_model_with_response_stream()
  5. LiteLLM  → Anthropic Direct API (streaming via api.anthropic.com)

Metrics: TTFT, TPS, input tokens, output tokens
Output token tiers: 100, 500, 1000

Prerequisites:
  pip install litellm boto3 matplotlib numpy anthropic

Authentication:
  Bedrock — boto3 credential chain (instance profile, SSO, named profile, etc.)
  Anthropic Direct — set ANTHROPIC_API_KEY environment variable

Environment Variables:
  ANTHROPIC_MODEL_ID — Claude model ID (defaults to claude-sonnet-4-6)
  ANTHROPIC_API_KEY  — API key for Anthropic Direct route
  BENCHMARK_RUNS     — Number of runs per combination (defaults to 10)

Usage:
  export ANTHROPIC_API_KEY=sk-ant-...
  export ANTHROPIC_MODEL_ID=claude-opus-4-8  # optional
  export BENCHMARK_RUNS=20                    # optional
  python run.py
"""

import json
import os
import random
import statistics
import time
from datetime import datetime, timezone

import boto3
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from region_model_map import get_anthropic_model_id, resolve_bedrock_model_id

try:
    import litellm
except ImportError:
    raise SystemExit("litellm is required.  pip install litellm boto3")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N = int(os.environ.get("BENCHMARK_RUNS", "10"))
if N < 1:
    raise SystemExit(f"BENCHMARK_RUNS must be >= 1, got {N}")
if N > 100:
    print(f"WARNING: BENCHMARK_RUNS={N} is very high. This will take a long time.")

MAX_TOKENS_LIST = [100, 500, 1000]
PROMPT = "generate a 5000 word story"
REGION = os.environ.get(
    "AWS_REGION_NAME", os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
)

AWS_PROFILE_NAME = os.environ.get("AWS_PROFILE")
AWS_ROLE_ARN = os.environ.get("AWS_ROLE_ARN")
AWS_SESSION_NAME = os.environ.get("AWS_SESSION_NAME", "benchmark")

# Anthropic Direct API key
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
if not ANTHROPIC_API_KEY:
    print("WARNING: ANTHROPIC_API_KEY not set — Anthropic Direct route will fail.")

ANTHROPIC_MODEL_ID = get_anthropic_model_id()
BEDROCK_MODEL_ID = resolve_bedrock_model_id(REGION, ANTHROPIC_MODEL_ID)

MODEL_IDS = [BEDROCK_MODEL_ID]

# Five routes: (sdk, api)
ROUTES = [
    ("litellm",  "converse"),
    ("litellm",  "invoke"),
    ("boto3",    "converse"),
    ("boto3",    "invoke"),
    ("litellm",  "anthropic_direct"),
]

ROUTE_LABELS = {
    ("litellm",  "converse"):         "LiteLLM ConverseStream",
    ("litellm",  "invoke"):           "LiteLLM InvokeModel",
    ("boto3",    "converse"):         "boto3 ConverseStream",
    ("boto3",    "invoke"):           "boto3 InvokeModel",
    ("litellm",  "anthropic_direct"): "Anthropic Direct (LiteLLM)",
}

# Shorter labels for tables (to fit in PDF)
ROUTE_LABELS_SHORT = {
    ("litellm",  "converse"):         "LL Converse",
    ("litellm",  "invoke"):           "LL Invoke",
    ("boto3",    "converse"):         "boto3 Converse",
    ("boto3",    "invoke"):           "boto3 Invoke",
    ("litellm",  "anthropic_direct"): "Direct API",
}

# Build full combo list: (sdk, api, model_id, max_tokens)
COMBOS = []
for mid in MODEL_IDS:
    for sdk, api in ROUTES:
        for mt in MAX_TOKENS_LIST:
            COMBOS.append((sdk, api, mid, mt))

# boto3 client
client = boto3.client("bedrock-runtime", region_name=REGION)


# ---------------------------------------------------------------------------
# Request functions — each returns (ttft, total_time, input_tokens, output_tokens)
# ---------------------------------------------------------------------------

def run_litellm_bedrock(model_id: str, api: str, max_tokens: int):
    """LiteLLM → Bedrock (converse or invoke route)."""
    prefix = "bedrock/converse/" if api == "converse" else "bedrock/invoke/"
    model = prefix + model_id

    messages = [{"role": "user", "content": PROMPT}]
    t_start = time.perf_counter()
    ttft = None
    input_tokens = None
    output_tokens = None
    text_chunks = []

    response = litellm.completion(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
        **({"aws_profile_name": AWS_PROFILE_NAME} if AWS_PROFILE_NAME else {}),
        **({"aws_role_name": AWS_ROLE_ARN, "aws_session_name": AWS_SESSION_NAME}
           if AWS_ROLE_ARN else {}),
    )

    for chunk in response:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and delta.content and ttft is None:
            ttft = time.perf_counter() - t_start
        if delta and delta.content:
            text_chunks.append(delta.content)
        if hasattr(chunk, "usage") and chunk.usage is not None:
            pt = getattr(chunk.usage, "prompt_tokens", None)
            ct = getattr(chunk.usage, "completion_tokens", None)
            if pt and pt > 0:
                input_tokens = pt
            if ct and ct > 0:
                output_tokens = ct

    total_time = time.perf_counter() - t_start
    if output_tokens is None:
        output_tokens = len("".join(text_chunks)) // 4
    if input_tokens is None:
        input_tokens = 0
    if ttft is None:
        ttft = total_time
    return ttft, total_time, input_tokens, output_tokens


def run_litellm_anthropic_direct(max_tokens: int):
    """LiteLLM → Anthropic Direct API (streaming via api.anthropic.com)."""
    model = f"anthropic/{ANTHROPIC_MODEL_ID}"

    messages = [{"role": "user", "content": PROMPT}]
    t_start = time.perf_counter()
    ttft = None
    input_tokens = None
    output_tokens = None
    text_chunks = []

    response = litellm.completion(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
        api_key=ANTHROPIC_API_KEY,
    )

    for chunk in response:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and delta.content and ttft is None:
            ttft = time.perf_counter() - t_start
        if delta and delta.content:
            text_chunks.append(delta.content)
        if hasattr(chunk, "usage") and chunk.usage is not None:
            pt = getattr(chunk.usage, "prompt_tokens", None)
            ct = getattr(chunk.usage, "completion_tokens", None)
            if pt and pt > 0:
                input_tokens = pt
            if ct and ct > 0:
                output_tokens = ct

    total_time = time.perf_counter() - t_start
    if output_tokens is None:
        output_tokens = len("".join(text_chunks)) // 4
    if input_tokens is None:
        input_tokens = 0
    if ttft is None:
        ttft = total_time
    return ttft, total_time, input_tokens, output_tokens


def run_boto3_converse(model_id: str, max_tokens: int):
    """boto3 → ConverseStream."""
    messages = [{"role": "user", "content": [{"text": PROMPT}]}]
    t_start = time.perf_counter()
    ttft = None
    input_tokens = None
    output_tokens = None
    text_chunks = []

    resp = client.converse_stream(
        modelId=model_id,
        messages=messages,
        inferenceConfig={"maxTokens": max_tokens},
    )
    for event in resp["stream"]:
        if "contentBlockDelta" in event:
            if ttft is None:
                ttft = time.perf_counter() - t_start
            text_chunks.append(event["contentBlockDelta"]["delta"]["text"])
        if "metadata" in event:
            usage = event["metadata"].get("usage", {})
            input_tokens = usage.get("inputTokens")
            output_tokens = usage.get("outputTokens")

    total_time = time.perf_counter() - t_start
    if output_tokens is None:
        output_tokens = len("".join(text_chunks)) // 4
    if input_tokens is None:
        input_tokens = 0
    if ttft is None:
        ttft = total_time
    return ttft, total_time, input_tokens, output_tokens


def run_boto3_invoke(model_id: str, max_tokens: int):
    """boto3 → InvokeModelWithResponseStream (Anthropic Messages API)."""
    native_request = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": PROMPT}]},
        ],
    }
    t_start = time.perf_counter()
    ttft = None
    input_tokens = None
    output_tokens = None
    text_chunks = []

    resp = client.invoke_model_with_response_stream(
        modelId=model_id,
        body=json.dumps(native_request),
    )
    for event in resp["body"]:
        chunk = json.loads(event["chunk"]["bytes"])
        etype = chunk.get("type")
        if etype == "content_block_delta":
            if ttft is None:
                ttft = time.perf_counter() - t_start
            text_chunks.append(chunk["delta"].get("text", ""))
        if etype == "message_start":
            input_tokens = chunk.get("message", {}).get("usage", {}).get("input_tokens")
        if etype == "message_delta":
            output_tokens = chunk.get("usage", {}).get("output_tokens")

    total_time = time.perf_counter() - t_start
    if output_tokens is None:
        output_tokens = len("".join(text_chunks)) // 4
    if input_tokens is None:
        input_tokens = 0
    if ttft is None:
        ttft = total_time
    return ttft, total_time, input_tokens, output_tokens


def dispatch(sdk, api, model_id, max_tokens):
    if sdk == "litellm" and api == "anthropic_direct":
        return run_litellm_anthropic_direct(max_tokens)
    elif sdk == "litellm":
        return run_litellm_bedrock(model_id, api, max_tokens)
    elif api == "converse":
        return run_boto3_converse(model_id, max_tokens)
    else:
        return run_boto3_invoke(model_id, max_tokens)


def stats(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return float("nan"), float("nan")
    m = statistics.mean(valid)
    s = statistics.stdev(valid) if len(valid) > 1 else 0.0
    return m, s


def short_name(model_id: str) -> str:
    base = model_id.replace("us.", "").replace("anthropic.", "")
    for sfx in ["-v1:0", "-v2:0", "-v1", "-v2"]:
        base = base.replace(sfx, "")
    parts = base.replace("claude-", "").split("-")
    return "-".join(p for p in parts if not (p.isdigit() and len(p) == 8)) or base


def display_model_name(model_id: str) -> str:
    """Convert model ID to display name (e.g., claude-sonnet-4-6 -> Claude Sonnet 4.6)."""
    # Remove common prefixes
    name = model_id.replace("claude-", "")
    parts = name.split("-")

    # Separate model name from version
    model_parts = []
    version_parts = []
    in_version = False

    for part in parts:
        if part.isdigit():
            in_version = True
            version_parts.append(part)
        elif in_version:
            # After we've seen digits, rest are version too (e.g., 20250514)
            version_parts.append(part)
        else:
            model_parts.append(part.capitalize())

    result = "Claude " + " ".join(model_parts)
    if version_parts:
        result += " " + ".".join(version_parts)
    return result


# ---------------------------------------------------------------------------
# Run benchmark
# ---------------------------------------------------------------------------
print(f"Bedrock vs Anthropic Direct Benchmark — {len(COMBOS)} combos × {N} runs = {len(COMBOS)*N} requests")
print(f"Region: {REGION}  |  Tiers: {MAX_TOKENS_LIST}")
print(f"Model (Bedrock): {BEDROCK_MODEL_ID}")
print(f"Model (Anthropic Direct): {ANTHROPIC_MODEL_ID}\n")

# key = (sdk, api, model_id, max_tokens)
# row  = (ttft, total_time, input_tokens, output_tokens, throughput)
results: dict[tuple, list] = {(s, a, m, mt): [] for s, a, m, mt in COMBOS}
counts: dict[tuple, int] = {(s, a, m, mt): 0 for s, a, m, mt in COMBOS}
pool = list(COMBOS)
total = len(COMBOS) * N
done = 0

while pool:
    sdk, api, model_id, max_tokens = random.choice(pool)
    key = (sdk, api, model_id, max_tokens)
    try:
        ttft, total_time, in_tok, out_tok = dispatch(sdk, api, model_id, max_tokens)
        decode = total_time - ttft
        tps = out_tok / decode if decode > 0 else 0
        results[key].append((ttft, total_time, in_tok, out_tok, tps))
    except Exception as e:
        print(f"  ERROR [{sdk}/{api}] {model_id} max={max_tokens}: {e}")
        results[key].append(None)

    counts[key] += 1
    done += 1
    n = counts[key]
    r = results[key][-1]
    tag = f"{sdk}/{api}"
    if r:
        print(
            f"[{done}/{total}] ({n}/{N}) [{tag}] {short_name(model_id)} "
            f"max={max_tokens}  ttft={r[0]:.3f}s  total={r[1]:.3f}s  "
            f"in={r[2]}  out={r[3]}  tps={r[4]:.1f}"
        )
    else:
        print(f"[{done}/{total}] ({n}/{N}) [{tag}] {short_name(model_id)} max={max_tokens}  FAILED")

    if counts[key] >= N:
        pool.remove((sdk, api, model_id, max_tokens))


# ---------------------------------------------------------------------------
# Summarise
# ---------------------------------------------------------------------------
SHORT_MODELS = list(dict.fromkeys(short_name(m) for m in MODEL_IDS))
MID_BY_SHORT = {short_name(m): m for m in MODEL_IDS}

# summary[mt][short][(sdk,api)] = {ttft, ttft_std, tps, tps_std, in_tok, out_tok}
summary: dict[int, dict[str, dict[tuple, dict]]] = {}
for mt in MAX_TOKENS_LIST:
    summary[mt] = {}
    for short in SHORT_MODELS:
        summary[mt][short] = {}
        mid = MID_BY_SHORT[short]
        for route in ROUTES:
            sdk, api = route
            rows = results.get((sdk, api, mid, mt), [])
            ttfts = [r[0] for r in rows if r]
            tps_v = [r[4] for r in rows if r]
            in_v = [r[2] for r in rows if r]
            out_v = [r[3] for r in rows if r]
            ttft_m, ttft_s = stats(ttfts)
            tps_m, tps_s = stats(tps_v)
            in_m, _ = stats(in_v)
            out_m, _ = stats(out_v)
            summary[mt][short][route] = {
                "ttft": ttft_m, "ttft_std": ttft_s,
                "tps": tps_m, "tps_std": tps_s,
                "in_tok": in_m, "out_tok": out_m,
            }

# Console summary
print("\n" + "=" * 100)
print("RESULTS SUMMARY — Bedrock (LiteLLM + boto3) vs Anthropic Direct")
print("=" * 100)
for mt in MAX_TOKENS_LIST:
    print(f"\n{'─'*100}\n  max_tokens = {mt}\n{'─'*100}")
    for short in SHORT_MODELS:
        print(f"\n  {short}")
        print(f"    {'Route':<32} {'TTFT (s)':>14} {'TPS':>14} {'In':>6} {'Out':>6}")
        print(f"    {'-'*32} {'-'*14} {'-'*14} {'-'*6} {'-'*6}")
        for route in ROUTES:
            s = summary[mt][short][route]
            lbl = ROUTE_LABELS[route]
            if s["ttft"] != s["ttft"]:
                print(f"    {lbl:<32} {'N/A':>14} {'N/A':>14} {'N/A':>6} {'N/A':>6}")
            else:
                print(
                    f"    {lbl:<32} "
                    f"{s['ttft']:>5.3f}±{s['ttft_std']:<5.3f}  "
                    f"{s['tps']:>5.1f}±{s['tps_std']:<5.1f}  "
                    f"{s['in_tok']:>5.0f} {s['out_tok']:>5.0f}"
                )


# ---------------------------------------------------------------------------
# Plot — Per-tier overview: single model × 5 routes
# ---------------------------------------------------------------------------
COLORS = {
    ("litellm",  "converse"):         "#6366f1",   # indigo
    ("litellm",  "invoke"):           "#818cf8",   # lighter indigo
    ("boto3",    "converse"):         "#f59e0b",   # amber
    ("boto3",    "invoke"):           "#fbbf24",   # lighter amber
    ("litellm",  "anthropic_direct"): "#10b981",   # emerald
}

out_dir = os.environ.get("BENCHMARK_OUTPUT_DIR") or os.path.dirname(__file__) or "."
os.makedirs(out_dir, exist_ok=True)
n_routes = len(ROUTES)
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

# Since we have a single model, the per-tier chart groups by route on x-axis
x = np.arange(len(SHORT_MODELS))

for mt in MAX_TOKENS_LIST:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#f8fafc")
    for ax in (ax1, ax2):
        _style_ax(ax)

    for i, route in enumerate(ROUTES):
        ttft_m = [_nan0(summary[mt][m][route]["ttft"]) for m in SHORT_MODELS]
        ttft_s = [_nan0(summary[mt][m][route]["ttft_std"]) for m in SHORT_MODELS]
        ax1.bar(x + offsets[i], ttft_m, width, label=ROUTE_LABELS[route],
                color=COLORS[route], zorder=3, alpha=0.9, yerr=ttft_s,
                error_kw={"ecolor": "#475569", "capsize": 2, "linewidth": 0.8})

        tps_m = [_nan0(summary[mt][m][route]["tps"]) for m in SHORT_MODELS]
        tps_s = [_nan0(summary[mt][m][route]["tps_std"]) for m in SHORT_MODELS]
        ax2.bar(x + offsets[i], tps_m, width, label=ROUTE_LABELS[route],
                color=COLORS[route], zorder=3, alpha=0.9, yerr=tps_s,
                error_kw={"ecolor": "#475569", "capsize": 2, "linewidth": 0.8})

    ax1.set_title("Time to First Token (TTFT)", fontsize=13, fontweight="bold",
                   color="#1e293b", pad=12)
    ax1.set_ylabel("seconds", color="#475569", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(SHORT_MODELS, fontsize=9, color="#1e293b")
    ax1.set_ylim(0, max(0.1, ax1.get_ylim()[1] * 1.15))

    ax2.set_title("Throughput (tokens/sec)", fontsize=13, fontweight="bold",
                   color="#1e293b", pad=12)
    ax2.set_ylabel("tokens / second", color="#475569", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SHORT_MODELS, fontsize=9, color="#1e293b")
    ax2.set_ylim(0, max(1, ax2.get_ylim()[1] * 1.15))

    handles = [mpatches.Patch(color=COLORS[r], label=ROUTE_LABELS[r]) for r in ROUTES]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.08), labelcolor="#1e293b")
    fig.suptitle(f"Bedrock vs Anthropic Direct — {display_model_name(ANTHROPIC_MODEL_ID)}  (n={N}, max_tokens={mt})",
                 fontsize=13, color="#1e293b", y=1.01)
    plt.tight_layout()
    fname = f"benchmark_sonnet_direct_{mt}.png"
    plt.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    tier_chart_paths[mt] = fname
    print(f"Saved {fname}")

# ---------------------------------------------------------------------------
# Plot — Per-model chart: 5 routes × 3 token tiers grouped together
# ---------------------------------------------------------------------------
model_chart_paths: dict[str, str] = {}
x_tiers = np.arange(len(MAX_TOKENS_LIST))
tier_labels = [str(mt) for mt in MAX_TOKENS_LIST]

for short in SHORT_MODELS:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor("#f8fafc")
    for ax in (ax1, ax2):
        _style_ax(ax)

    for i, route in enumerate(ROUTES):
        ttft_vals = [_nan0(summary[mt][short][route]["ttft"]) for mt in MAX_TOKENS_LIST]
        ttft_errs = [_nan0(summary[mt][short][route]["ttft_std"]) for mt in MAX_TOKENS_LIST]
        ax1.bar(x_tiers + offsets[i], ttft_vals, width,
                label=ROUTE_LABELS[route], color=COLORS[route],
                zorder=3, alpha=0.9, yerr=ttft_errs,
                error_kw={"ecolor": "#475569", "capsize": 3, "linewidth": 0.8})

        tps_vals = [_nan0(summary[mt][short][route]["tps"]) for mt in MAX_TOKENS_LIST]
        tps_errs = [_nan0(summary[mt][short][route]["tps_std"]) for mt in MAX_TOKENS_LIST]
        ax2.bar(x_tiers + offsets[i], tps_vals, width,
                label=ROUTE_LABELS[route], color=COLORS[route],
                zorder=3, alpha=0.9, yerr=tps_errs,
                error_kw={"ecolor": "#475569", "capsize": 3, "linewidth": 0.8})

    ax1.set_title("TTFT (seconds — lower is better)", fontsize=12, fontweight="bold",
                   color="#1e293b", pad=10)
    ax1.set_ylabel("seconds", color="#475569", fontsize=10)
    ax1.set_xlabel("max_tokens", color="#475569", fontsize=10)
    ax1.set_xticks(x_tiers)
    ax1.set_xticklabels(tier_labels, fontsize=10, color="#1e293b")
    ax1.set_ylim(0, max(0.1, ax1.get_ylim()[1] * 1.2))

    ax2.set_title("TPS (tokens/sec — higher is better)", fontsize=12, fontweight="bold",
                   color="#1e293b", pad=10)
    ax2.set_ylabel("tokens / second", color="#475569", fontsize=10)
    ax2.set_xlabel("max_tokens", color="#475569", fontsize=10)
    ax2.set_xticks(x_tiers)
    ax2.set_xticklabels(tier_labels, fontsize=10, color="#1e293b")
    ax2.set_ylim(0, max(1, ax2.get_ylim()[1] * 1.2))

    handles = [mpatches.Patch(color=COLORS[r], label=ROUTE_LABELS[r]) for r in ROUTES]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.08), labelcolor="#1e293b")
    fig.suptitle(
        f"{short} — Bedrock vs Anthropic Direct × All Routes  (n={N})",
        fontsize=13, fontweight="bold", color="#1e293b", y=1.02,
    )
    plt.tight_layout()
    fname = f"benchmark_sonnet_direct_{short.replace(' ', '_')}.png"
    plt.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    model_chart_paths[short] = fname
    print(f"Saved {fname}")


# ---------------------------------------------------------------------------
# Generate markdown report
# ---------------------------------------------------------------------------
md_path = os.path.join(out_dir, "report.md")
ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

L = []  # lines
L.append(f"# Bedrock vs Anthropic Direct API — {display_model_name(ANTHROPIC_MODEL_ID)} Latency Benchmark\n")
L.append(f"**Date:** {ts}  ")
L.append(f"**Region:** {REGION}  ")
L.append(f"**Runs per combo:** {N}  ")
L.append(f"**Output token limits:** {MAX_TOKENS_LIST}  ")
L.append(f"**Prompt:** `{PROMPT}`\n")

L.append("## Test Matrix\n")
L.append("| Route Label | SDK | API | Backend |")
L.append("|-------------|-----|-----|---------|")
L.append("| LL Converse | LiteLLM | `bedrock/converse/` | Bedrock ConverseStream |")
L.append("| LL Invoke | LiteLLM | `bedrock/invoke/` | Bedrock InvokeModelWithResponseStream |")
L.append("| boto3 Converse | boto3 | `client.converse_stream()` | Bedrock ConverseStream |")
L.append("| boto3 Invoke | boto3 | `client.invoke_model_with_response_stream()` | Bedrock InvokeModelWithResponseStream |")
L.append("| Direct API | LiteLLM | `anthropic/*` | Anthropic Direct API (api.anthropic.com) |")
L.append("")

L.append("## Models\n")
L.append(f"- Bedrock: `{BEDROCK_MODEL_ID}`")
L.append(f"- Anthropic Direct: `{ANTHROPIC_MODEL_ID}`")
L.append("")

# Per-model charts section
L.append("---\n")
L.append("## Per-Token-Tier Comparison (all 5 routes)\n")
L.append(
    f"Each chart below shows {display_model_name(ANTHROPIC_MODEL_ID)} with the X-axis as output token tiers "
    f"({', '.join(str(t) for t in MAX_TOKENS_LIST)}) and five grouped bars for the five routes. "
    "This makes it easy to compare Bedrock routes vs Anthropic Direct at each output length.\n"
)
for short in SHORT_MODELS:
    L.append(f"### {short}\n")
    L.append(f"![{short}]({model_chart_paths[short]})\n")
L.append("")

# Per-tier overview charts + tables
for mt in MAX_TOKENS_LIST:
    L.append("---\n")
    L.append(f"## max_tokens = {mt}\n")
    L.append(f"![Benchmark max_tokens={mt}]({tier_chart_paths[mt]})\n")

    # TTFT comparison table
    L.append("### TTFT Comparison (seconds — lower is better)\n")
    header = "| Model |"
    sep = "|---|"
    for route in ROUTES:
        header += f" {ROUTE_LABELS_SHORT[route]} |"
        sep += "---:|"
    L.append(header)
    L.append(sep)
    for short in SHORT_MODELS:
        row = f"| {short} |"
        for route in ROUTES:
            s = summary[mt][short][route]
            if s["ttft"] != s["ttft"]:
                row += " N/A |"
            else:
                row += f" {s['ttft']:.3f} ± {s['ttft_std']:.3f} |"
        L.append(row)
    L.append("")

    # TPS comparison table
    L.append("### TPS Comparison (tokens/sec — higher is better)\n")
    header = "| Model |"
    sep = "|---|"
    for route in ROUTES:
        header += f" {ROUTE_LABELS_SHORT[route]} |"
        sep += "---:|"
    L.append(header)
    L.append(sep)
    for short in SHORT_MODELS:
        row = f"| {short} |"
        for route in ROUTES:
            s = summary[mt][short][route]
            if s["tps"] != s["tps"]:
                row += " N/A |"
            else:
                row += f" {s['tps']:.1f} ± {s['tps_std']:.1f} |"
        L.append(row)
    L.append("")

    # Overhead analysis: Bedrock routes vs Anthropic Direct
    L.append("### Bedrock vs Anthropic Direct Overhead\n")
    L.append("| Route | TTFT | Direct TTFT | Δ TTFT (ms) | TPS | Direct TPS | Δ TPS (%) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for short in SHORT_MODELS:
        s_direct = summary[mt][short][("litellm", "anthropic_direct")]
        for route in ROUTES:
            if route == ("litellm", "anthropic_direct"):
                continue
            s_route = summary[mt][short][route]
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

# Key takeaways
L.append("---\n")
L.append("## Key Takeaways\n")
L.append("### Bedrock vs Anthropic Direct\n")
L.append(
    "The overhead analysis tables above compare each Bedrock route against the Anthropic "
    "Direct API baseline. Positive Δ TTFT means the Bedrock route is slower to first token; "
    "negative Δ TPS means lower throughput compared to Anthropic Direct.\n"
)
L.append("### LiteLLM vs boto3 (Bedrock only)\n")
L.append(
    "LiteLLM adds a thin translation layer on top of boto3. Compare the LiteLLM Bedrock "
    "routes against the boto3 routes to see the SDK overhead.\n"
)
L.append("### ConverseStream vs InvokeModel\n")
L.append(
    "Both APIs hit the same Bedrock infrastructure. Any differences are within noise. "
    "Choose based on API ergonomics: Converse is simpler and unified; InvokeModel gives "
    "you the raw Anthropic Messages API format.\n"
)
L.append("### When to Use Which\n")
L.append("| Use Case | Recommendation |")
L.append("|----------|---------------|")
L.append("| Multi-provider routing, fallbacks, cost tracking | LiteLLM |")
L.append("| Lowest possible latency, no AWS dependencies | Anthropic Direct API |")
L.append("| AWS-native with IAM auth, VPC endpoints, CloudTrail | Bedrock (boto3 or LiteLLM) |")
L.append("| Unified request format across models | ConverseStream (either SDK) |")
L.append("| Anthropic-native features (prompt caching, etc.) | InvokeModel or Anthropic Direct |")
L.append("")

# Raw data
L.append("---\n")
L.append("## Raw Data\n")
L.append("<details>")
L.append("<summary>Click to expand per-request results</summary>\n")
L.append(
    "| SDK | API | Model | max_tokens | Run | TTFT (s) | Total (s) | "
    "In Tok | Out Tok | TPS |"
)
L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
for sdk, api, mid, mt in COMBOS:
    short = short_name(mid)
    lbl = f"{sdk}/{api}"
    for idx, row in enumerate(results.get((sdk, api, mid, mt), []), 1):
        if row is None:
            L.append(f"| {sdk} | {api} | {short} | {mt} | {idx} | FAIL | — | — | — | — |")
        else:
            L.append(
                f"| {sdk} | {api} | {short} | {mt} | {idx} | "
                f"{row[0]:.3f} | {row[1]:.3f} | {row[2]} | {row[3]} | {row[4]:.1f} |"
            )
L.append("\n</details>\n")

with open(md_path, "w") as f:
    f.write("\n".join(L))

print(f"\nSaved {md_path}")
print("Done.")
