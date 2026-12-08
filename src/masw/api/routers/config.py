"""The processing settings: sigpipe's line processings, one schema for PAC's forms. A form starts
from a mode's preset, switches a stage to another step from that step's defaults, and sends the
processing it made, checked against the profile before any work."""

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from masw.io.paths import INPUT_DIR
from masw.models.processing import ProcessingRequest
from masw.presets import preset
from sigpipe.applications.line.processing import LineError, LineProcessing, check_line
from sigpipe.io.profile_folder import ProfileError, profile_folder, read_profile
from sigpipe.objects.acquisition.profile import ProcessingMode
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.dispersion import StackImagesLinear, StackImagesRoot
from sigpipe.pipelines.steps.records import (
    FilterIIR,
    Mute,
    NormalizeOnebit,
    SelectionFK,
    Shift,
    StackLinear,
    StackPhaseWeighted,
    StackRoot,
    WhitenOnebit,
    WhitenOnebitApodized,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["config"])

# The steps a form may switch a stage to.
FORM_STEPS: tuple[type[Step], ...] = (
    Shift,
    Mute,
    FilterIIR,
    SelectionFK,
    WhitenOnebit,
    WhitenOnebitApodized,
    NormalizeOnebit,
    StackLinear,
    StackPhaseWeighted,
    StackRoot,
    StackImagesLinear,
    StackImagesRoot,
)


class PresetAnswer(BaseModel):
    processing: LineProcessing  # the mode's preset
    steps: dict[str, dict[str, Any]]  # each form step's defaults, a field without one absent


def step_defaults(step: type[Step]) -> dict[str, Any]:
    """`step`'s fields that have a default, with it."""
    return to_jsonable_python(
        {
            name: field.default
            for name, field in step.model_fields.items()
            if not field.is_required()
        }
    )


@router.get("/presets/{mode}")
def get_preset(mode: ProcessingMode) -> PresetAnswer:
    return PresetAnswer(
        processing=preset(mode), steps={step.__name__: step_defaults(step) for step in FORM_STEPS}
    )


def check_request(request: ProcessingRequest) -> None:
    """Raises a 422 with every problem, one per line, before any work."""
    try:
        check_line(request.processing, read_profile(profile_folder(INPUT_DIR, request.profile)))
    except (ProfileError, LineError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/config")
def validate_config(request: ProcessingRequest) -> dict[str, object]:
    check_request(request)
    logger.info("Validated %s config", request.processing.mode.value)
    return {"valid": True, "mode": request.processing.mode}
