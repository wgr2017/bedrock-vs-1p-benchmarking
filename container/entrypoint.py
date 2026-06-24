"""Container entrypoint: run a named benchmark, convert to PDF, upload to S3.

Required env vars:
  BENCHMARK_NAME       - subdir under benchmarks/ (e.g. anthropic_bedrock_vs_direct)
  RESULTS_BUCKET       - S3 bucket to upload results to
  RESULTS_PREFIX       - S3 key prefix (e.g. an execution id)

Optional:
  AWS_REGION           - resolved automatically by Fargate; passed through
"""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

import boto3


def fail(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def run_step(label: str, cmd: list[str], cwd: str, env: dict) -> None:
    print(f"\n>>> {label}: {' '.join(cmd)}\n", flush=True)
    rc = subprocess.call(cmd, cwd=cwd, env=env)
    if rc != 0:
        fail(f"{label} failed with exit code {rc}")


def main() -> None:
    benchmark = os.environ.get("BENCHMARK_NAME")
    bucket = os.environ.get("RESULTS_BUCKET")
    prefix = os.environ.get("RESULTS_PREFIX", "").strip("/")

    if not benchmark:
        fail("BENCHMARK_NAME is not set")
    if not bucket:
        fail("RESULTS_BUCKET is not set")
    if not prefix:
        fail("RESULTS_PREFIX is not set")

    container_root = os.path.dirname(os.path.abspath(__file__))
    benchmark_dir = os.path.join(container_root, "benchmarks", benchmark)
    if not os.path.isdir(benchmark_dir):
        fail(f"Benchmark directory not found: {benchmark_dir}")

    output_dir = tempfile.mkdtemp(prefix="benchmark_")
    print(f"Output directory: {output_dir}")

    env = os.environ.copy()
    env["BENCHMARK_OUTPUT_DIR"] = output_dir

    run_step("benchmark", [sys.executable, "run.py"], cwd=benchmark_dir, env=env)
    run_step(
        "pdf_conversion",
        [sys.executable, os.path.join(container_root, "md_to_pdf.py")],
        cwd=output_dir,
        env=env,
    )

    pdf_path = os.path.join(output_dir, "report.pdf")
    if not os.path.isfile(pdf_path):
        fail(f"PDF was not produced at {pdf_path}")

    raw_tar_path = os.path.join(output_dir, "raw_artifacts.tar.gz")
    with tarfile.open(raw_tar_path, "w:gz") as tar:
        for entry in os.listdir(output_dir):
            if entry in ("report.pdf", "raw_artifacts.tar.gz"):
                continue
            tar.add(os.path.join(output_dir, entry), arcname=entry)

    s3 = boto3.client("s3")
    pdf_key = f"{prefix}/report.pdf"
    raw_key = f"{prefix}/raw_artifacts.tar.gz"

    print(f"\nUploading s3://{bucket}/{pdf_key}")
    s3.upload_file(pdf_path, bucket, pdf_key, ExtraArgs={"ContentType": "application/pdf"})

    print(f"Uploading s3://{bucket}/{raw_key}")
    s3.upload_file(raw_tar_path, bucket, raw_key, ExtraArgs={"ContentType": "application/gzip"})

    print(f"\nResultPdfBucket={bucket}")
    print(f"ResultPdfKey={pdf_key}")
    print(f"ResultRawKey={raw_key}")

    shutil.rmtree(output_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
