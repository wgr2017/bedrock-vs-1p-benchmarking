"""Registry of benchmarks. Each entry produces one Fargate task definition.

Adding a new benchmark = add a directory under container/benchmarks/<name>/
with a run.py, then add an entry here. No other changes required.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str                          # used as BENCHMARK_NAME env var (matches dir under benchmarks/)
    description: str
    secret_env_keys: tuple[str, ...] = field(default_factory=tuple)
    cpu: int = 2048                    # Fargate vCPU units (2 vCPU)
    memory_mib: int = 8192             # 8 GB
    ephemeral_storage_gib: int = 21    # min for Fargate is 21
    timeout_minutes: int = 60


BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        name="anthropic_bedrock_vs_direct",
        description="Claude models — Bedrock (LiteLLM + boto3) vs Anthropic Direct API.",
        secret_env_keys=(),  # API keys now passed as Step Function input
    ),
    BenchmarkSpec(
        name="openai_bedrock_vs_direct",
        description="OpenAI models — Bedrock Mantle (Responses API) vs OpenAI Direct API.",
        secret_env_keys=(),  # API keys now passed as Step Function input
    ),
)
