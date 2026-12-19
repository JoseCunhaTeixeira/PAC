"""The Seismic inversion page's data: its form's starting values (InversionDefaults), and a
run's windows inverted (InversionRunConfig)."""

from pydantic import Field, NonNegativeInt
from sigpipe.objects.inversion.inversion import (
    AnyPrior,
    FixedLayers,
    FreeLayers,
    LayerPrior,
    Sampling,
)
from sigpipe.objects.model import Model

from pac.models.request import Request, RunFolder, WorkerCount


class InversionRunConfig(Request):
    folder: RunFolder
    positions_m: list[float] = Field(min_length=1)
    modes: list[NonNegativeInt] = Field(min_length=1)
    prior: AnyPrior  # sigpipe's: the one inversion schema of PAC and PACo
    sampling: Sampling
    workers: WorkerCount


class InversionDefaults(Model):
    """The inversion form's starting values: sigpipe's."""

    free_layers: FreeLayers
    fixed_layers: FixedLayers  # a layer over the half-space, which may be faster
    sampling: Sampling
    # How many iterations a chain runs between two models it keeps (sigpipe's SAVE_EVERY): the
    # burn-in leaves one at least.
    iterations_per_kept_model: int
    # The fewest iterations a chain may run with sigpipe's own burn-in (none given): one model
    # kept after it (sigpipe's fewest_iteration_count).
    fewest_iteration_count: int
    layer: LayerPrior  # a layer the form adds above the half-space
    # The highest Vp/Vs sigpipe's forward model is checked at: above it, the form warns.
    highest_checked_compressional_to_shear_ratio: float
