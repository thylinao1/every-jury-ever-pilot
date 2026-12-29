#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/build_corpus_cache.py
python3 scripts/pilot_extract_and_eval.py --models regex qwen4:35b deepseek-v4.1-flash gpt-oss-120b glm-5.3-flash --workers 2
python3 scripts/pilot_extract_and_eval.py --models qwen4:35b --verify-pass --workers 2
python3 scripts/aggregate_benchmark.py
