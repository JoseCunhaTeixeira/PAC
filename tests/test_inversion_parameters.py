"""The inversion form's prior and sampling are checked before any job starts."""

from typing import Any

from fastapi.testclient import TestClient

from pac.api.main import app
from pac.models.inversion import InversionRunConfig
from sigpipe.objects.inversion.inversion import FixedLayers, Sampling

client = TestClient(app)


def _config(**sampling: Any) -> dict[str, Any]:  # noqa: ANN401
    """A run config as the inversion form sends it: the layers given, a layer over the
    half-space (no thickness), and the chains' effort."""
    return {
        "folder": "demo",
        "positions_m": [10.0],
        "modes": [0],
        "prior": {
            "layering": "fixed",
            "layers": [
                {
                    "min_shear_velocity_m_per_s": 100,
                    "max_shear_velocity_m_per_s": 1_000,
                    "min_thickness_m": 1,
                    "max_thickness_m": 10,
                },
                {
                    "min_shear_velocity_m_per_s": 100,
                    "max_shear_velocity_m_per_s": 2_000,
                    "min_thickness_m": None,
                    "max_thickness_m": None,
                },
            ],
        },
        "sampling": {"iteration_count": 2_000, "burn_in_count": 500, "chain_count": 5} | sampling,
        "workers": 1,
    }


def test_a_fixed_prior_and_its_sampling_are_read_as_sent() -> None:
    config = InversionRunConfig.model_validate(_config())

    assert isinstance(config.prior, FixedLayers)
    assert config.prior.layers[-1].is_half_space
    assert config.sampling == Sampling(iteration_count=2_000, burn_in_count=500, chain_count=5)


def test_a_burn_in_that_leaves_nothing_to_sample_is_refused() -> None:
    response = client.post("/jobs/inversion", json=_config(burn_in_count=10_000))

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "sampling"]
    assert (
        "iteration_count (2000) must exceed burn_in_count (10000) by at least 150" in error["msg"]
    )


def test_the_old_names_are_refused_by_name() -> None:
    # A form of an older PAC, sending the chains' effort by its old names: refused, naming each.
    response = client.post("/jobs/inversion", json=_config(n_iterations=1_000))

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "sampling", "n_iterations"]
    assert error["type"] == "extra_forbidden"

    # The fixed layering's layers by their old name, the same.
    config = _config()
    config["prior"]["vs_layers"] = config["prior"]["layers"]
    response = client.post("/jobs/inversion", json=config)

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "prior", "fixed", "vs_layers"]
    assert error["type"] == "extra_forbidden"


def test_an_older_pages_settings_are_refused_never_run_with_the_defaults() -> None:
    # An older page's form, its settings under parameters (InversionParameters' fields): its
    # prior and its sampling missing, and its parameters unknown, each named so, never sigpipe's
    # defaults in their place.
    config = {key: value for key, value in _config().items() if key not in ("prior", "sampling")}
    old = {"layering": "free", "n_iterations": 2_000, "n_burnin_iterations": 500, "n_chains": 5}
    response = client.post("/jobs/inversion", json=config | {"parameters": old})

    assert response.status_code == 422
    assert [(error["type"], error["loc"]) for error in response.json()["detail"]] == [
        ("missing", ["body", "prior"]),
        ("missing", ["body", "sampling"]),
        ("extra_forbidden", ["body", "parameters"]),
    ]
