"""Write JSON Schemas for every experiment and evaluation record to docs/schemas/.

The schemas are generated from the Pydantic models that write the records, so they
cannot drift from the code. tests/test_schemas.py fails if a file is out of date.

    python -m scripts.export_schemas
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from app.evaluation.experiments import SttExperimentRecord
from app.evaluation.runner import E2ERecord, LlmRecord, RunManifest, SttRecord, TtsRecord
from app.pipeline.metadata import PipelineMetadata

SCHEMA_DIR = Path("docs/schemas")

# file stem -> (model, where the records are written)
SCHEMAS: dict[str, tuple[type[BaseModel], str]] = {
    "pipeline_turn": (PipelineMetadata, "PIPELINE_LOG_PATH (default data/pipeline/turns.jsonl), one line per turn"),
    "valmiki_experiment_record": (SttExperimentRecord, "STT_EXPERIMENT_LOG_PATH (default data/experiments/valmiki_stt.jsonl)"),
    "eval_manifest": (RunManifest, "data/eval/runs/<run_id>/manifest.json"),
    "eval_stt_record": (SttRecord, "data/eval/runs/<run_id>/stt.jsonl"),
    "eval_llm_record": (LlmRecord, "data/eval/runs/<run_id>/llm.jsonl"),
    "eval_tts_record": (TtsRecord, "data/eval/runs/<run_id>/tts.jsonl"),
    "eval_e2e_record": (E2ERecord, "data/eval/runs/<run_id>/e2e.jsonl"),
}


def render(model: type[BaseModel], location: str) -> str:
    schema = model.model_json_schema()
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$comment": f"Generated from {model.__module__}.{model.__name__} by scripts/export_schemas.py. Written to: {location}",
        **schema,
    }
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


def expected_files() -> dict[Path, str]:
    return {SCHEMA_DIR / f"{stem}.schema.json": render(model, where) for stem, (model, where) in SCHEMAS.items()}


def main() -> None:
    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in expected_files().items():
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
