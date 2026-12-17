# LLM Latency Benchmarking — Step Functions + Fargate

One-click deploy a benchmarking pipeline (per AWS region) that runs latency
benchmarks against Bedrock and direct provider APIs, produces a polished PDF
report, and returns a presigned URL.

## Layout

```
benchmarking/
├── container/                            # what runs inside Fargate
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── buildspec.yml                     # CodeBuild build instructions
│   ├── entrypoint.py                     # benchmark → PDF → S3 upload
│   ├── md_to_pdf.py                      # pandoc + xelatex conversion
│   └── benchmarks/
│       └── anthropic_bedrock_vs_direct/
│           ├── run.py                    # the actual benchmark
│           └── region_model_map.py
└── cdk/                                  # IaC
    ├── app.py
    ├── cdk.json
    ├── requirements.txt
    ├── lambda/
    │   ├── codebuild_trigger/handler.py  # auto-build image on deploy
    │   └── presign/handler.py            # presigned URL for the PDF
    └── stacks/
        ├── benchmarks_registry.py        # add new benchmarks here
        └── benchmarking_stack.py
```

## Prerequisites

- Python 3.12+
- Node 20/22/24 (for the CDK CLI; install with `npm i -g aws-cdk`)
- Docker (only required if you want to build/test the image locally — CodeBuild does it for the deploy)
- AWS credentials with permission to deploy CloudFormation, ECR, ECS, Step Functions,
  Lambda, S3, Secrets Manager, IAM, and CodeBuild
- Bedrock model access enabled in the target region for the Claude model the
  script uses (e.g. `anthropic.claude-sonnet-4-6` cross-region inference profile)

## One-click deploy (per region)

```bash
cd cdk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export AWS_REGION=us-east-1   # or eu-west-1, ap-southeast-2, etc.

# First time in this account+region only:
npx cdk bootstrap

# Deploy (no API keys required at deployment - set them in Secrets Manager after)
npx cdk deploy
```

### Set your API keys (once per region)

The deploy creates one Secrets Manager secret per API key, filled with a random
placeholder. Put the real values in before your first run:

```bash
STACK="BenchmarkingStack-$AWS_REGION"

# Anthropic benchmark
aws secretsmanager put-secret-value --region "$AWS_REGION" \
  --secret-id "$STACK/ANTHROPIC_API_KEY" --secret-string 'sk-ant-...'

# OpenAI benchmark
aws secretsmanager put-secret-value --region "$AWS_REGION" \
  --secret-id "$STACK/OPENAI_API_KEY" --secret-string 'sk-proj-...'
aws secretsmanager put-secret-value --region "$AWS_REGION" \
  --secret-id "$STACK/BEDROCK_API_KEY" --secret-string 'bedrock-...'
```

The secret names are also in the stack's CloudFormation outputs. ECS reads
the latest value each time a task starts, so you can rotate a key without
redeploying.

This single `cdk deploy` will:

1. Create a fresh VPC, ECR repo, S3 bucket, Secrets Manager secret, ECS cluster.
2. Upload the `container/` directory as a CodeBuild source asset.
3. Run a CodeBuild project that builds the Docker image (with pandoc + xelatex
   baked in) and pushes it to ECR.
4. Create one Fargate task definition per benchmark in `benchmarks_registry.py`.
5. Create a Step Function: `Choice(benchmarkType) → ECS RunTask → Presign → Output`.

To deploy in another region, just re-run `cdk deploy` with `AWS_REGION` set.
Each region gets its own self-contained stack named
`BenchmarkingStack-<region>`.

## Triggering a benchmark

Find the state machine ARN in the CloudFormation outputs (or the console) and
start an execution:

```bash
aws stepfunctions start-execution \
  --region "$AWS_REGION" \
  --state-machine-arn arn:aws:states:...:stateMachine:BenchmarkStateMachine... \
  --input '{
    "benchmarkType": "anthropic_bedrock_vs_direct",
    "anthropicModelId": "claude-sonnet-4-6",
    "benchmarkRuns": "10"
  }'
```

### Input parameters

- `benchmarkType` (required): Name of the benchmark to run
  - `anthropic_bedrock_vs_direct` - Claude models
  - `openai_bedrock_vs_direct` - OpenAI models
- `anthropicModelId` (optional, for Anthropic benchmark): Anthropic model ID (defaults to `claude-sonnet-4-6`)
  - Examples: `claude-sonnet-4-6`, `claude-opus-4-8`, `claude-haiku-4-5`
  - The model must be available in Bedrock as a cross-region inference profile in your region
- `openaiModelId` (optional, for OpenAI benchmark): OpenAI model ID (defaults to `gpt-5.4`)
  - Examples: `gpt-5.4`, `gpt-5.5`
- `benchmarkRuns` (optional): Number of runs per combination (defaults to `10`)
  - Higher values give more statistically significant results but take longer
  - Each combination (route × max_tokens) is tested this many times

### Examples

**Anthropic Claude Sonnet 4.6:**
```bash
aws stepfunctions start-execution \
  --state-machine-arn <arn> \
  --input '{
    "benchmarkType": "anthropic_bedrock_vs_direct",
    "anthropicModelId": "claude-sonnet-4-6",
    "benchmarkRuns": "10"
  }'
```

**Anthropic Claude Opus 4.8:**
```bash
aws stepfunctions start-execution \
  --state-machine-arn <arn> \
  --input '{
    "benchmarkType": "anthropic_bedrock_vs_direct",
    "anthropicModelId": "claude-opus-4-8",
    "benchmarkRuns": "10"
  }'
```

**OpenAI GPT-5.4 (Mantle Responses API):**
```bash
aws stepfunctions start-execution \
  --state-machine-arn <arn> \
  --input '{
    "benchmarkType": "openai_bedrock_vs_direct",
    "openaiModelId": "gpt-5.4",
    "benchmarkRuns": "10"
  }'
```

**OpenAI GPT-5.5 (Mantle Responses API):**
```bash
aws stepfunctions start-execution \
  --state-machine-arn <arn> \
  --input '{
    "benchmarkType": "openai_bedrock_vs_direct",
    "openaiModelId": "gpt-5.5",
    "benchmarkRuns": "10"
  }'
```

**Note:** The OpenAI benchmark now uses the Bedrock Mantle endpoint with the Responses API, comparing:
- Mantle Basic (non-streaming)
- Mantle Streaming
- OpenAI Direct API (streaming)

**Security:** API keys live only in Secrets Manager. ECS injects them into the
benchmark container when the task starts, through the task execution role,
which can read only that benchmark's secrets. Keys never appear in the
CloudFormation template, the Step Functions execution input or history, or
ECS task overrides. Do not put API keys in the execution input: the
`NormalizeInput` step drops any key fields it receives.

When the execution finishes, the output JSON contains:

```json
{
  "benchmarkType": "anthropic_bedrock_vs_direct",
  "executionName": "abc123",
  "presignedUrl": "https://...s3.amazonaws.com/...report.pdf?X-Amz-...",
  "expiresAtIso": "...",
  "s3Uri": "s3://results-bucket/abc123/report.pdf"
}
```

The presigned URL is valid for 7 days (S3 SigV4 maximum). Raw `.md` and
`.png` artifacts are also uploaded to `s3://<bucket>/<execution>/raw_artifacts.tar.gz`.

## Adding a new benchmark

1. Create `container/benchmarks/<your_benchmark>/run.py` that produces
   `report.md` and any `.png` files in the directory given by env var
   `BENCHMARK_OUTPUT_DIR`.
2. Append a `BenchmarkSpec` entry to `cdk/stacks/benchmarks_registry.py`,
   listing any extra secret env keys the script needs.
3. `cdk deploy` again. The image rebuilds, a new task definition is created,
   and the Step Function gains a new branch. The existing benchmark is
   unaffected.
4. If the benchmark uses a new secret env key, set its value with
   `aws secretsmanager put-secret-value --secret-id "BenchmarkingStack-<region>/<ENV_KEY>" --secret-string '<value>'`.

## Region → model mapping

`container/benchmarks/anthropic_bedrock_vs_direct/region_model_map.py` resolves
the Bedrock cross-region inference profile based on the Fargate task's region
prefix (`us-*`, `eu-*`, `ap-*`). Unsupported regions fail fast.

## Cleanup

```bash
npx cdk destroy
```

Removes the stack including ECR images, S3 results, and the secrets.
Secrets Manager keeps a deleted secret for 30 days before it is gone for good.
