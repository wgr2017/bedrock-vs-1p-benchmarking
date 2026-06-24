"""Region → Bedrock cross-region inference profile mapping for OpenAI models."""

import os


# Bedrock cross-region inference profiles for OpenAI models
# Reference: https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html
#
# To add a new model:
# 1. Add the model ID as a key in this dictionary
# 2. Map region prefixes (us, eu) to the Bedrock cross-region inference profile ID
# 3. The format is typically: {region_prefix}.openai.{model_id}
#
# Example for a new model:
# "gpt-5": {
#     "us": "us.openai.gpt-5",
#     "eu": "eu.openai.gpt-5",
# },
OPENAI_BEDROCK_MODELS = {
    "gpt-5.4": "openai.gpt-5.4",
    "gpt-5.5": "openai.gpt-5.5",
}


def get_openai_model_id() -> str:
    """Get OpenAI model ID from env var, defaulting to gpt-4o."""
    return os.environ.get("OPENAI_MODEL_ID", "gpt-4o")


def resolve_bedrock_model_id(region: str, model_id: str) -> str:
    """Resolve Bedrock model ID for a given OpenAI model.

    Args:
        region: AWS region (e.g., us-east-1, eu-west-1) - not used, kept for compatibility
        model_id: OpenAI model ID (e.g., gpt-5.4, gpt-5.5)

    Returns:
        Bedrock model ID (e.g., openai.gpt-5.4)

    Raises:
        SystemExit: If model is not configured
    """
    if model_id not in OPENAI_BEDROCK_MODELS:
        available = ", ".join(sorted(OPENAI_BEDROCK_MODELS.keys()))
        raise SystemExit(
            f"Model '{model_id}' is not configured for Bedrock. "
            f"Available models: {available}"
        )

    return OPENAI_BEDROCK_MODELS[model_id]
