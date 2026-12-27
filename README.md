# NIH SPARK PubMed/PMC Task 2

Author: Aariah Nash <aariahno@gmail.com>

This is an offline system for synthesizing answers to biomedical research questions from PubMed abstracts and PubMed Central full-text articles. Every answer cites verbatim passages from the indexed corpus. The current version is a deterministic extractive baseline and is still being developed for the challenge.

## How it works

1. **Corpus acquisition.** The ingester downloads one PubMed baseline shard or one group of PMC articles at a time, stores selected sentences in a compressed SQLite index, and deletes the downloaded files. PubMed and PMC are accessed anonymously over HTTPS. PMC articles are limited to the official challenge ID list.
2. **Retrieval.** The system removes general question wording, recognizes common biomedical synonyms, and searches SQLite FTS5 with BM25. It reranks passages using corpus-weighted term coverage and phrase and title matches. Passages that omit essential parts of the question are discarded. The index keeps the article ID, title, publication year, selected sentences, section labels, and available study details.
3. **Answer generation.** The system selects relevant evidence from different articles and looks for opposing findings about the same subject and outcome. When it finds a disagreement, it presents both passages with the publication year and any recorded study type and sample size. If there is insufficient evidence, it returns `Unanswerable`.
4. **Validation.** A local validator checks the JSONL structure, citation order, PMC membership, and whether each excerpt exists in the index.

Inference uses only Python's standard library and a prebuilt index. It does not call an external service or use a language model. Python 3.11 or newer with SQLite FTS5 is required.

## Build an index

Place the official `Challenge_PMCIDs.txt` in `materials/`. Use a separate output directory for each compact index.

Small test run:

```bash
python3 -m spark ingest --output-dir corpus-data/test \
  --pubmed pubmed27n0001.xml.gz \
  --pmc --pmc-limit 50 --pmc-sample \
  --pmcids materials/Challenge_PMCIDs.txt --test
```

Full corpus:

```bash
python3 -m spark ingest --output-dir corpus-data/full \
  --pubmed all --pmc \
  --pmcids materials/Challenge_PMCIDs.txt \
  --max-disk-gb 30
```

The default disk limit is 15 GiB for normal runs and 1 GiB with `--test`. Test mode rejects limits above 2 GiB. The ingester also leaves at least 2 GiB free on the filesystem by default (`--min-free-gb`). If a limit is reached, it exits with code 3 and removes temporary downloads. Rerun the same command to resume from `ingest-state.json`; the SQLite database holds the authoritative checkpoint if the process stops between writing the two.

PMC articles that are missing, retracted, or lack full text are recorded in the checkpoint. The ingester prefers published PMC versions over author manuscripts.

### Storage measurements

| Sample | Indexed articles | Index size | Bytes per article |
|---|---:|---:|---:|
| PubMed `pubmed27n0001.xml.gz`, mostly 1970s, plus 49 PMC articles | 30,049 | 11,362,304 bytes | 378.13 |
| PubMed `pubmed27n0601.xml.gz`, mostly 2009–2010 | 30,000 | 14,278,656 bytes | 475.96 |
| PubMed `pubmed27n1201.xml.gz`, mostly 2024 | 29,967 | 15,564,800 bytes | 519.40 |
| PMC, 50 requested articles spread across the list | 49 | 131,072 bytes | 2,674.94 |
| PMC, 500 requested articles spread across the list | 498 | 819,200 bytes | 1,644.98 |

The small PMC indexes include fixed SQLite overhead. Estimating 30,000 records for each of 1,306 PubMed files and using the largest PubMed sample gives approximately 19.8 GiB for the full index, or 24.7 GiB with a 25% margin. This exceeds the default 15 GiB ingestion limit, so a full run needs an explicitly higher `--max-disk-gb`.

The compact index discards much of each article to save space. Some older PMC articles store their full text as preformatted text, which the current parser does not extract; those records remain searchable by title.

To index files that are already on disk, the original passage-level indexer is still available:

```bash
python3 -m spark index --index corpus-data/local.sqlite \
  --pubmed corpus-data/pubmed27n0001.xml.gz \
  --pmc corpus-data/PMC8261291.1.xml \
  --pmcids materials/Challenge_PMCIDs.txt
```

## Generate and validate answers

The current question input is a local JSONL format:

```json
{"info_need_id": "q1", "info_need": "How does vitamin D supplementation affect fractures?"}
```

This input format will need to be adapted to the evaluation questions when NIH releases them.

```bash
python3 -m spark run --index corpus-data/test/index.sqlite \
  --questions questions.jsonl --output submissions/run1.jsonl \
  --team-id YOUR_PORTAL_ID --submission-id run1 \
  --pmcids materials/Challenge_PMCIDs.txt --config config.json

python3 -m spark.validate submissions/run1.jsonl --strict \
  --index corpus-data/test/index.sqlite \
  --pmcids materials/Challenge_PMCIDs.txt \
  --questions questions.jsonl --config config.json

python3 -m spark checksums spark config.json corpus-data/test/index.sqlite --output SHA256SUMS
```

The challenge description and the sample submission use different names for the source identifier in each reference. Set `identifier_field` in `config.json` to `"record_id"` (the default, matching the sample) or `"citation"` (matching the description). The `--identifier-field` option overrides this setting for one run.

The local validator does not replace NIH's official validation script.

## Tests

```bash
python3 -m unittest discover -s tests -t . -v
python3 -m spark.container smoke
```

Tests that inspect the supplied challenge files are skipped when those files are absent. All other tests use synthetic fixtures and do not need network access.

### Local retrieval benchmark

`benchmarks/retrieval.json` contains 15 locally written biomedical questions: six with a single consistent finding, four with differing findings, and five that the sample corpus cannot answer. The questions refer to public PubMed and PMC records. Build a compact index containing those records, then run:

```bash
python3 scripts/benchmark_retrieval.py --index corpus-data/benchmark-index.sqlite \
  --output corpus-data/benchmark-results.json
```

This is a small development benchmark, not an official NIH evaluation.

## Container

```bash
docker build -t spark-task2 .
docker run --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp \
  spark-task2
```

The default command runs a synthetic offline smoke test.

```bash
mkdir -p submissions
docker run --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp \
  -v "$PWD/corpus-data/test:/data:ro" \
  -v "$PWD/materials/Challenge_PMCIDs.txt:/ids/Challenge_PMCIDs.txt:ro" \
  -v "$PWD/submissions:/output" \
  spark-task2 run --index /data/index.sqlite --questions /data/questions.jsonl \
  --output /output/run1.jsonl --team-id YOUR_PORTAL_ID --submission-id run1 \
  --pmcids /ids/Challenge_PMCIDs.txt --config /app/config.json
```

The container runs as user 10001. The mounted output directory must be writable by that user, and mounted input files must be readable. Build the index before starting the container. The image itself does not contain the corpus index.

`.github/workflows/ci-docker.yml` runs the tests, builds the image, and checks offline inference with both identifier formats on a standard GitHub-hosted runner.

## Prepare a public source repository

```bash
python3 scripts/export_public.py ../spark-pubmed-task2-public
```

This copies only source code, tests, and public documentation. It excludes the supplied challenge documents, extracted notes, corpus data, and generated submissions.

## Data and licensing

The source code is released under the MIT License. See [LICENSE](LICENSE). The license does not cover third-party PubMed or PMC content.

PubMed and PMC data are provided by the U.S. National Library of Medicine. PMC articles remain subject to their individual licenses. This project is an independent challenge entry and is not endorsed by NIH or NLM. No third-party Python packages or pretrained models are included.

## AI-assisted development disclosure

This project was developed with substantial assistance from an AI coding agent, including writing and revising the code, tests, container configuration, and documentation. The resulting system does not use a hosted AI service when generating answers.
