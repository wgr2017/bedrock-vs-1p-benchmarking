"""Normalize Step Function input by adding default values for optional parameters."""

import json


def handler(event, context):
    """
    Add default empty strings for missing optional parameters.
    This prevents JSONPath errors when accessing non-existent fields.
    """
    # Set defaults for all optional parameters
    normalized = {
        "benchmarkType": event.get("benchmarkType", ""),
        "anthropicModelId": event.get("anthropicModelId", ""),
        "openaiModelId": event.get("openaiModelId", ""),
        "anthropicApiKey": event.get("anthropicApiKey", ""),
        "openaiApiKey": event.get("openaiApiKey", ""),
        "bedrockApiKey": event.get("bedrockApiKey", ""),
        "benchmarkRuns": event.get("benchmarkRuns", "10"),
    }

    return normalized
