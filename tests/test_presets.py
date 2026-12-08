"""PAC's presets: the processing its forms start a line from in each mode."""

import pytest

from masw.presets import preset
from sigpipe.objects.acquisition.profile import ProcessingMode


@pytest.mark.parametrize("mode", list(ProcessingMode))
def test_each_preset_reads_as_its_mode(mode: ProcessingMode) -> None:
    processing = preset(mode)

    assert processing.mode == mode and processing.windows.steps
    # Each record as recorded, detrended, saved for its windows and drawn: neither muted nor
    # filtered until a line asks.
    steps = [step.step for step in processing.records.steps]
    assert steps == ["DetrendConstant", "DetrendLinear", "Save", "Plot"]
