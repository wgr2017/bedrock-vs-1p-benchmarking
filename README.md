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

# Deploy (no API keys required at deployment - they're passed at runtime)
npx cdk deploy
```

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
    "anthropicApiKey": "sk-ant-...",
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
- `anthropicApiKey` (required for Anthropic benchmark): Anthropic API key
  - Format: `sk-ant-...`
- `openaiModelId` (optional, for OpenAI benchmark): OpenAI model ID (defaults to `gpt-5.4`)
  - Examples: `gpt-5.4`, `gpt-5.5`
- `openaiApiKey` (required for OpenAI benchmark): OpenAI API key
  - Format: `sk-proj-...`
- `bedrockApiKey` (required for OpenAI benchmark): Bedrock API key for Mantle endpoint
  - Obtain from AWS Bedrock console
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
    "anthropicApiKey": "sk-ant-...",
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
    "anthropicApiKey": "sk-ant-...",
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
    "openaiApiKey": "sk-proj-...",
    "bedrockApiKey": "bedrock-...",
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
    "openaiApiKey": "sk-proj-...",
    "bedrockApiKey": "bedrock-...",
    "benchmarkRuns": "10"
  }'
```

**Note:** The OpenAI benchmark now uses the Bedrock Mantle endpoint with the Responses API, comparing:
- Mantle Basic (non-streaming)
- Mantle Streaming
- OpenAI Direct API (streaming)

**Security:** API keys are passed as Step Function input parameters and injected as environment variables at runtime. They are not stored in Secrets Manager or visible in CloudFormation.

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
3. If the benchmark uses a new secret env key, supply its value via
   `cdk deploy -c <env_key_lowercase>=<value>`.
4. `cdk deploy` again. The image rebuilds, a new task definition is created,
   and the Step Function gains a new branch. The existing benchmark is
   unaffected.

## Region → model mapping

`container/benchmarks/anthropic_bedrock_vs_direct/region_model_map.py` resolves
the Bedrock cross-region inference profile based on the Fargate task's region
prefix (`us-*`, `eu-*`, `ap-*`). Unsupported regions fail fast.

## Cleanup

```bash
npx cdk destroy
```

Removes the stack including ECR images, S3 results, and the secret.
