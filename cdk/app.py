#!/usr/bin/env python3
"""CDK app entry point.

Region is taken from CDK_DEFAULT_REGION (set by the CLI from your AWS_PROFILE
or AWS_REGION). The stack is identical across regions; deploy it once per
region you want to benchmark in.
"""

import os

import aws_cdk as cdk

from stacks import BenchmarkingStack


app = cdk.App()

region = os.environ.get("CDK_DEFAULT_REGION") or os.environ.get("AWS_REGION")
account = os.environ.get("CDK_DEFAULT_ACCOUNT")

if not region:
    raise SystemExit(
        "CDK_DEFAULT_REGION (or AWS_REGION) must be set. "
        "Run with `AWS_REGION=eu-west-1 cdk deploy ...` or configure your profile."
    )

stack_name = f"BenchmarkingStack-{region}"

BenchmarkingStack(
    app, stack_name,
    env=cdk.Environment(account=account, region=region),
    description="LLM latency benchmarking pipeline (Step Functions -> Fargate -> S3).",
)

app.synth()
