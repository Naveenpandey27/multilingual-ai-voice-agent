"""The published JSON Schemas in docs/schemas/ match the record models."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.export_schemas import expected_files

EXAMPLES = Path("docs/schemas/examples")


def test_published_schemas_are_up_to_date() -> None:
    for path, content in expected_files().items():
        assert path.is_file(), f"{path} missing: run python -m scripts.export_schemas"
        assert path.read_text(encoding="utf-8") == content, f"{path} is stale: run python -m scripts.export_schemas"


def test_examples_validate_against_their_models() -> None:
    from app.evaluation.experiments import SttExperimentRecord
    from app.pipeline.metadata import PipelineMetadata

    PipelineMetadata.model_validate(json.loads((EXAMPLES / "pipeline_turn.example.json").read_text(encoding="utf-8")))
    SttExperimentRecord.model_validate(
        json.loads((EXAMPLES / "valmiki_experiment_record.example.json").read_text(encoding="utf-8"))
    )
