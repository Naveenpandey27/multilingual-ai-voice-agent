"""Endpoints for running and reviewing Valmiki speech-to-text experiments."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile

from app.api.dependencies import AgentDep, SettingsDep, get_container
from app.api.routes import read_audio_upload
from app.api.schemas import ErrorResponse
from app.api.security import RateLimited, require_api_token
from app.container import ServiceContainer
from app.core.errors import ConfigurationError
from app.evaluation.experiments import (
    ExperimentLog,
    ExperimentSummary,
    SttExperimentRecord,
    TestCategory,
    records_to_jsonl,
    summarize,
)
from app.evaluation.stt_experiment import SttExperimentRunner
from app.language.detector import Language

router = APIRouter(
    prefix="/api/v1/experiments/valmiki",
    tags=["experiments"],
    responses={"default": {"model": ErrorResponse}},
    dependencies=[Depends(require_api_token)],
)


def get_experiment_log(
    container: Annotated[ServiceContainer, Depends(get_container)],
) -> ExperimentLog:
    assert container.experiment_log is not None
    return container.experiment_log


LogDep = Annotated[ExperimentLog, Depends(get_experiment_log)]


@router.post("", response_model=SttExperimentRecord, dependencies=[RateLimited])
async def run_experiment(
    agent: AgentDep,
    settings: SettingsDep,
    log: LogDep,
    file: Annotated[UploadFile, File(description="Audio recording to transcribe")],
    category: Annotated[TestCategory, Form()] = TestCategory.OTHER,
    reference_text: Annotated[
        str | None, Form(max_length=20000, description="What was actually said, for WER/CER")
    ] = None,
    expected_language: Annotated[Language | None, Form()] = None,
    tags: Annotated[str | None, Form(description="Comma-separated, e.g. 'female,noisy'")] = None,
    notes: Annotated[str | None, Form(max_length=2000)] = None,
    experiment: Annotated[str, Form(pattern=r"^[A-Za-z0-9_.-]{1,64}$")] = "valmiki-stt",
) -> SttExperimentRecord:
    """Transcribe a recording with Valmiki and store a structured experiment record.

    Transcription failures such as timeouts, rate limits or rejected audio are recorded
    with ``status: "error"`` and returned with HTTP 200, because the failure is itself
    a result. Invalid uploads and missing configuration still return error responses.
    """
    if agent.stt is None:
        raise ConfigurationError("Speech-to-text is not configured (SONEX_API_KEY).")
    audio = await read_audio_upload(file, settings)
    runner = SttExperimentRunner(agent.stt, log, experiment=experiment)
    return await runner.run(
        audio,
        category=category,
        reference_text=reference_text,
        expected_language=expected_language,
        tags=(tags or "").split(","),
        notes=notes,
    )


@router.get("/records", response_model=list[SttExperimentRecord])
async def list_records(
    log: LogDep,
    experiment: str | None = None,
    category: TestCategory | None = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[SttExperimentRecord]:
    """Most recent experiment records, optionally filtered."""
    return await log.read(experiment=experiment, category=category, limit=limit)


@router.get("/summary", response_model=ExperimentSummary)
async def get_summary(log: LogDep, experiment: str | None = None) -> ExperimentSummary:
    """Accuracy, language-detection and latency statistics, overall and per category."""
    return summarize(await log.read(experiment=experiment))


@router.get("/export", response_class=Response)
async def export_records(log: LogDep, experiment: str | None = None) -> Response:
    """Download all records as JSON Lines."""
    records = await log.read(experiment=experiment)
    return Response(
        content=records_to_jsonl(records),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="valmiki_stt.jsonl"'},
    )
