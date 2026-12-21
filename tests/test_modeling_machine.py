"""What this machine offers a profile's modeling (pac.runners.modeling.machine): its cores, and
SPECFEM2D's programs as sigpipe finds them, or how to install them."""

import os
from pathlib import Path

import pytest
from paco.settings import default_workers
from sigpipe.algorithms.forward.waveform.fullwave import programs
from sigpipe.objects.forward.modeling import PML_ELEMENT_COUNT, POINTS_PER_WAVELENGTH

from pac.runners.modeling import machine

from .modeling import TESTED, executable, fake_programs


def test_the_machine_offers_the_specfem2d_sigpipe_finds(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = fake_programs(nowhere / "build" / "bin", TESTED)
    monkeypatch.setenv(programs.VARIABLE, str(folder))
    found = machine()
    assert found.core_count == os.cpu_count()
    assert found.specfem2d is not None and found.specfem2d.source == "variable"
    assert found.specfem2d.folder == folder
    assert (found.specfem2d.version, found.specfem2d.commit, found.specfem2d.cuda) == (
        programs.SPECFEM2D_VERSION,
        programs.SPECFEM2D_COMMIT,
        False,
    )
    assert found.specfem2d.build_name == f"{programs.SPECFEM2D_VERSION}-{programs.SPECFEM2D_COMMIT}"
    # sigpipe's word on it: where, its release, CPU or GPU.
    assert found.specfem2d_check == programs.describe(found.specfem2d)
    assert str(found.specfem2d.folder) in found.specfem2d_check
    assert programs.SPECFEM2D_VERSION in found.specfem2d_check and "CPU" in found.specfem2d_check


def test_the_machine_tells_a_cuda_build_and_its_gpu_s_limit(
    nowhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = fake_programs(nowhere / "build" / "bin", TESTED | {"cuda": True})
    monkeypatch.setenv(programs.VARIABLE, str(folder))
    found = machine()
    assert found.specfem2d is not None and found.specfem2d.cuda
    assert "A CUDA build for NVIDIA GPUs" in found.specfem2d_check
    assert 'absorbing_boundary "stacey" or "none"' in found.specfem2d_check


@pytest.mark.usefixtures("nowhere")
def test_the_machine_tells_what_sigpipe_validated_of_specfem2d_s_settings() -> None:
    # Found or not, the values sigpipe's checks hold at: the page's cautions below them.
    found = machine()
    assert found.validated_points_per_wavelength == POINTS_PER_WAVELENGTH
    assert found.validated_pml_element_count == PML_ELEMENT_COUNT


@pytest.mark.usefixtures("nowhere")
def test_the_machine_without_specfem2d_says_how_to_install_it() -> None:
    found = machine()
    assert found.core_count == os.cpu_count() and found.specfem2d is None
    assert "python -m sigpipe.specfem2d install" in found.specfem2d_check


def test_a_docker_that_does_not_answer_is_told_not_raised(nowhere: Path) -> None:
    # A docker in the PATH's only folder, which refuses every question.
    executable(
        nowhere / "empty" / "docker", 'echo "Cannot connect to the Docker daemon" >&2; exit 1'
    )
    found = machine()
    assert found.specfem2d is None
    assert "Docker does not answer" in found.specfem2d_check
    assert "python -m sigpipe.specfem2d install" in found.specfem2d_check


@pytest.mark.usefixtures("nowhere")
def test_the_machine_offers_its_default_cores() -> None:
    # PACo's rule: the cores less one, no more than the memory holds, at least one.
    assert machine().default_workers == default_workers()
