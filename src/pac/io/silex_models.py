"""The Silex models PAC's petro page inverts with: those sigpipe bundles, and a site's own, imported
as a zip of the model's folder and kept in PAC's data (SILEX_MODELS_DIR, a folder each, named by
its card). sigpipe checks a model (check_silex_model, which says each problem in a sentence); PAC
copies it, names it and finds its folder from its name. The one a run's page starts from covers
the most of its curves, as PACo's chat chooses it (covering_model)."""

import logging
import re
import shutil
import tempfile
import threading
import zipfile
from io import BytesIO
from pathlib import Path

from paco.assistant.inversion import covering_silex_model
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    CARD_FILE,
    MODEL_FILES,
    bundled_silex_model_folder,
    check_silex_model,
    list_bundled_silex_models,
)

from pac.io.paths import SILEX_MODELS_DIR, run_path
from pac.models.modeling import NAME_MAX_LENGTH, NAME_PATTERN
from pac.models.petro_inversion import SilexModel, SilexModelSource

logger = logging.getLogger(__name__)

# The folder macOS adds to a zip of a folder, beside it: its own files, not the model's.
MACOS_FOLDER = "__MACOSX"
# One import at a time: a name is taken when its model is listed, and only then.
_IMPORTING = threading.Lock()


class NameTaken(ValueError):
    """The model to import is named as one PAC lists already; or the model to remove is a bundled
    one, which stays."""


def list_models() -> list[SilexModel]:
    """The bundled models, then the imported ones, each by name; an imported model sigpipe's check
    refuses (its files changed by hand) is logged and left out."""
    entries: list[SilexModel] = []
    for name, (source, folder) in _folders().items():
        try:
            entries.append(SilexModel(source=source, card=check_silex_model(folder)))
        except ValueError as error:
            logger.warning("Silex model %s (%s) left out: %s", name, source, error)
    return entries


def covering_model(folder: str) -> str | None:
    """The name of the model listed (list_models) covering the mode 0 of the most windows of run
    `folder`, the first listed of those covering as many (PACo's covering_silex_model, as its
    chat chooses the petrophysics' model); None where none covers any. run_path's errors where
    `folder` is no run."""
    card = covering_silex_model(run_path(folder), [model.card for model in list_models()])
    return None if card is None else card.name


def model_folder(name: str) -> Path:
    """The folder of Silex model `name`, bundled or imported; ValueError naming the models there
    are when it is neither."""
    folders = _folders()
    if name not in folders:
        raise ValueError(f"Unknown Silex model {name!r}. Available: {', '.join(folders)}.")
    return folders[name][1]


def import_model(archive: bytes) -> SilexModel:
    """The Silex model in `archive`, a zip of its folder (the folder itself, or its files), checked
    (check_silex_model, then its name a folder's: ValueError saying each problem) and copied into
    SILEX_MODELS_DIR under its card's name; NameTaken when a model of that name is listed, bundled
    or imported (an imported one removed first, remove_model)."""
    SILEX_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SILEX_MODELS_DIR, prefix=".importing-") as scratch:
        unzipped = Path(scratch) / "zipped"
        unzipped.mkdir()
        try:
            with zipfile.ZipFile(BytesIO(archive)) as zipped:
                zipped.extractall(unzipped)
        except zipfile.BadZipFile as error:
            raise ValueError(
                "The upload is not a zip file. Zip the Silex model's folder and upload it again."
            ) from error
        folder = _zipped_folder(unzipped)
        card = check_silex_model(folder)
        # Its folder's name: one of SILEX_MODELS_DIR's own, as a drawing's.
        if not re.fullmatch(NAME_PATTERN, card.name):
            raise ValueError(
                f"A model's name, in its {CARD_FILE}, has no slash and does not begin with a dot. "
                f"Got {card.name!r}."
            )
        if len(card.name) > NAME_MAX_LENGTH:
            raise ValueError(
                f"A model's name, in its {CARD_FILE}, has {NAME_MAX_LENGTH} characters at most; "
                f"this one has {len(card.name)}."
            )
        with _IMPORTING:
            if taken := _folders().get(card.name):
                again = "Remove it first, or rename" if taken[0] == "imported" else "Rename"
                raise NameTaken(
                    f"A Silex model named {card.name!r} already exists ({taken[0]}). {again} "
                    f"this one in its {CARD_FILE}."
                )
            folder.rename(SILEX_MODELS_DIR / card.name)
    return SilexModel(source="imported", card=card)


def remove_model(name: str) -> None:
    """Imported Silex model `name` removed from PAC's data (its folder gone): one corrected is
    imported again under its name. LookupError where no model has that name; NameTaken for a
    bundled one, which stays."""
    with _IMPORTING:
        listed = _folders().get(name)
        if listed is None:
            raise LookupError(f"No Silex model named {name}.")
        source, folder = listed
        if source == "bundled":
            raise NameTaken(f"Silex model {name} comes with PAC. It stays.")
        shutil.rmtree(folder)
    logger.info("Silex model %s removed", name)


def _folders() -> dict[str, tuple[SilexModelSource, Path]]:
    """Each model's folder by its name, with where it comes from: the bundled models, then the
    imported ones (a folder of SILEX_MODELS_DIR holding a model's files) not named as a bundled
    one."""
    folders: dict[str, tuple[SilexModelSource, Path]] = {
        name: ("bundled", bundled_silex_model_folder(name)) for name in list_bundled_silex_models()
    }
    if SILEX_MODELS_DIR.is_dir():
        for folder in sorted(SILEX_MODELS_DIR.iterdir()):
            if all((folder / file).is_file() for file in MODEL_FILES):
                folders.setdefault(folder.name, ("imported", folder))
    return folders


def _zipped_folder(unzipped: Path) -> Path:
    """The model's folder in what a zip held: the folder zipped when it is the one thing there,
    else the zip's own files."""
    entries = [entry for entry in unzipped.iterdir() if entry.name != MACOS_FOLDER]
    return entries[0] if len(entries) == 1 and entries[0].is_dir() else unzipped
