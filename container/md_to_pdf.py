"""Convert report.md (with embedded PNGs) to report.pdf via pandoc + xelatex.

Reads BENCHMARK_OUTPUT_DIR for report.md and writes report.pdf alongside it.
"""

import os
import subprocess
import sys


def main() -> int:
    out_dir = os.environ.get("BENCHMARK_OUTPUT_DIR")
    if not out_dir:
        print("BENCHMARK_OUTPUT_DIR is not set", file=sys.stderr)
        return 1

    md_path = os.path.join(out_dir, "report.md")
    pdf_path = os.path.join(out_dir, "report.pdf")

    if not os.path.isfile(md_path):
        print(f"Markdown report not found at {md_path}", file=sys.stderr)
        return 1

    cmd = [
        "pandoc",
        md_path,
        "-o", pdf_path,
        "--pdf-engine=xelatex",
        "--from=gfm+raw_html",
        "--resource-path", out_dir,
        "-V", "geometry:margin=0.75in",
        "-V", "geometry:paperwidth=11in",
        "-V", "geometry:paperheight=8.5in",
        "-V", "colorlinks=true",
        "-V", "linkcolor=blue",
        "-V", "mainfont=DejaVu Sans",
        "-V", "monofont=DejaVu Sans Mono",
        "-V", "fontsize=10pt",
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    if result.returncode != 0:
        return result.returncode

    print(f"Wrote {pdf_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
