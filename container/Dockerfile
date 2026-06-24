FROM public.ecr.aws/docker/library/python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

# Pandoc + a full TeX install gives the most polished PDF output.
# texlive-xetex provides xelatex; the recommended/extra packages cover
# images, fonts, and tables; fonts-dejavu for matplotlib + xelatex.
RUN apt-get update && apt-get install -y --no-install-recommends \
        pandoc \
        texlive-xetex \
        texlive-latex-recommended \
        texlive-latex-extra \
        texlive-fonts-recommended \
        texlive-fonts-extra \
        lmodern \
        fonts-dejavu \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY entrypoint.py /app/entrypoint.py
COPY md_to_pdf.py /app/md_to_pdf.py
COPY benchmarks /app/benchmarks

ENV PYTHONPATH=/app

ENTRYPOINT ["python", "/app/entrypoint.py"]
