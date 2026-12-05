"""FastAPI dependency providers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.container import ServiceContainer
from app.core.config import Settings
from app.pipeline.voice_agent import VoiceAgent


def get_container(request: Request) -> ServiceContainer:
    """The service container created during application startup."""
    container: ServiceContainer = request.app.state.container
    return container


def get_agent(container: Annotated[ServiceContainer, Depends(get_container)]) -> VoiceAgent:
    return container.agent


def get_app_settings(container: Annotated[ServiceContainer, Depends(get_container)]) -> Settings:
    return container.settings


AgentDep = Annotated[VoiceAgent, Depends(get_agent)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
