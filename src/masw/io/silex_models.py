"""The Silex models PAC's petro page inverts with: those sigpipe bundles, and a site's own, imported
as a zip of the model's folder and kept in PAC's data (SILEX_MODELS_DIR, a folder each, named by
its card). sigpipe checks a model (check_silex_model, which says each problem in a sentence); PAC
copies it, names it and finds its folder from its name."""

import logging
import tempfile
import threading
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from masw.io.paths import SILEX_MODELS_DIR
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    CARD_FILE,
    MODEL_FILES,
    bundled_silex_model_dir,
    check_silex_model,
    list_bundled_silex_models,
)
from sigpipe.objects.inversion.silex import SilexCard

logger = logging.getLogger(__name__)

type Source = Literal["bundled", "imported"]
# The folder macOS adds to a zip of a folder, beside it: its own files, not the model's.
MACOS_FOLDER = "__MACOSX"
# One import at a time: a name is taken when its model is listed, and only then.
_IMPORTING = threading.Lock()


class NameTaken(ValueError):
    """The model to import is named as one PAC lists already."""


class SilexModelEntry(BaseModel):
    """A Silex model the petro page can invert with: where it comes from, and what it was trained
    on (its card, which names it)."""

    model_config = ConfigDict(frozen=True)

    source: Source
    card: SilexCard


def list_models() -> list[SilexModelEntry]:
    """The bundled models, then the imported ones, each by name; an imported model sigpipe's check
    refuses (its files changed by hand) is logged and left out."""
    entries: list[SilexModelEntry] = []
    for name, (source, folder) in _folders().items():
        try:
            entries.append(SilexModelEntry(source=source, card=check_silex_model(folder)))
        except ValueError as error:
            logger.warning("Silex model %s (%s) left out: %s", name, source, error)
    return entries


def model_folder(name: str) -> Path:
    """The folder of Silex model `name`, bundled or imported; ValueError naming the models there
    are when it is neither."""
    folders = _folders()
    if name not in folders:
        raise ValueError(f"Unknown Silex model {name!r}. Available: {', '.join(folders)}.")
    return folders[name][1]


def import_model(archive: bytes) -> SilexModelEntry:
    """The Silex model in `archive`, a zip of its folder (the folder itself, or its files), checked
    (check_silex_model: ValueError saying each problem) and copied into SILEX_MODELS_DIR under its
    card's name; NameTaken when a model of that name is listed, bundled or imported."""
    SILEX_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SILEX_MODELS_DIR, prefix=".importing-") as scratch:
        unzipped = Path(scratch) / "zipped"
        unzipped.mkdir()
        try:
            with zipfile.ZipFile(BytesIO(archive)) as zipped:
                zipped.extractall(unzipped)
        except zipfile.BadZipFile as error:
            raise ValueError("The upload is not a zip of a Silex model's folder.") from error
        folder = _zipped_folder(unzipped)
        card = check_silex_model(folder)
        with _IMPORTING:
            if taken := _folders().get(card.name):
                raise NameTaken(
                    f"A Silex model is named {card.name!r} already ({taken[0]}): name this one "
                    f"otherwise in its {CARD_FILE}."
                )
            folder.rename(SILEX_MODELS_DIR / card.name)
    return SilexModelEntry(source="imported", card=card)


def _folders() -> dict[str, tuple[Source, Path]]:
    """Each model's folder by its name, with where it comes from: the bundled models, then the
    imported ones (a folder of SILEX_MODELS_DIR holding a model's files) not named as a bundled
    one."""
    folders: dict[str, tuple[Source, Path]] = {
        name: ("bundled", bundled_silex_model_dir(name)) for name in list_bundled_silex_models()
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
