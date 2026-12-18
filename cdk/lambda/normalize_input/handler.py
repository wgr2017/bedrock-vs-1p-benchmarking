"""Normalize Step Function input by adding default values for optional parameters."""

import json


def handler(event, context):
    """
    Add default empty strings for missing optional parameters.
    This prevents JSONPath errors when accessing non-existent fields.

    API keys are read from Secrets Manager by ECS, never from this input.
    Any key fields a caller still sends are dropped here so they do not
    flow into later states or ECS task overrides.
    """
    # Set defaults for all optional parameters
    normalized = {
        "benchmarkType": event.get("benchmarkType", ""),
        "anthropicModelId": event.get("anthropicModelId", ""),
        "openaiModelId": event.get("openaiModelId", ""),
        "benchmarkRuns": event.get("benchmarkRuns", "10"),
    }

    return normalized
