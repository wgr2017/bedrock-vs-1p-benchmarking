"""Region → Bedrock cross-region inference profile mapping."""

import os


def get_anthropic_model_id() -> str:
    """Get Anthropic model ID from env var, defaulting to claude-sonnet-4-6."""
    return os.environ.get("ANTHROPIC_MODEL_ID", "claude-sonnet-4-6")


def resolve_bedrock_model_id(region: str, model_id: str) -> str:
    """Resolve Bedrock cross-region inference profile for a given Anthropic model.

    Args:
        region: AWS region (e.g., us-east-1, eu-west-1)
        model_id: Anthropic model ID (e.g., claude-sonnet-4-6, claude-opus-4-8)

    Returns:
        Bedrock cross-region inference profile ID
    """
    prefix = region.split("-", 1)[0]

    # Map region prefix to cross-region profile prefix
    region_mapping = {
        "us": "us",
        "eu": "eu",
        "ap": "apac",
    }

    profile_prefix = region_mapping.get(prefix)
    if not profile_prefix:
        raise SystemExit(
            f"Region '{region}' is not supported. "
            f"Supported region prefixes: {sorted(region_mapping)}"
        )

    return f"{profile_prefix}.anthropic.{model_id}"
