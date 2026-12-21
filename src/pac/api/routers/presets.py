"""The processing presets: sigpipe's profile processings, one schema for PAC's forms. A form starts
from a mode's preset, switches a stage to another step from that step's defaults, and sends the
processing it made, checked against the profile before any work (pac.api.checks)."""

from typing import Any

from fastapi import APIRouter
from pydantic_core import to_jsonable_python
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.dispersion import StackImagesLinear, StackImagesRoot
from sigpipe.pipelines.steps.records import (
    IIR_MAX_FREQUENCY_NYQUIST_FRACTION,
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

from pac.models.processing import Preset
from pac.presets import preset

router = APIRouter(tags=["presets"])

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
def get_preset(mode: ProcessingMode) -> Preset:
    return Preset(
        processing=preset(mode),
        steps={step.__name__: step_defaults(step) for step in FORM_STEPS},
        iir_max_frequency_nyquist_fraction=IIR_MAX_FREQUENCY_NYQUIST_FRACTION,
    )
