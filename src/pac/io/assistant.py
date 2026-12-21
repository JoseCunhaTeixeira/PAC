"""What PAC's chat reads of PACo's assistant: a profile's questions and their sets' pictures, files
of its sessions' folders in the processing folder (<profile>/assistant/<session>/, as PACo writes
them), and nothing else of the processing folder."""

from pathlib import Path

from paco.assistant.questions import QUESTIONS_FOLDER, Question
from paco.assistant.session import SESSIONS_FOLDER
from paco.assistant.sets import PICTURES_FOLDER

from pac.io.paths import PROCESSING_DIR


def question(file: str) -> Question:
    """The question in `file` (<profile>/assistant/<session>/questions/<number>.json, a question
    event's text), as PACo wrote it."""
    return Question.load(_session_file(file, QUESTIONS_FOLDER, ".json"))


def picture_path(file: str) -> Path:
    """The picture in `file`: its question's session and its own file (<question.session>/
    <picture.file>: <profile>/assistant/<session>/pictures/<key>.png)."""
    return _session_file(file, PICTURES_FOLDER, ".png")


def _session_file(file: str, folder: str, suffix: str) -> Path:
    """File `file` of the processing folder: a file (`suffix`) in `folder` of a profile's session's
    folder, at any depth (a picks' picture: pictures/<run id>/<window>.png). ValueError for any
    other (one leading out of the processing folder too), FileNotFoundError for one not there."""
    root = PROCESSING_DIR.resolve()
    path = (PROCESSING_DIR / file).resolve()
    parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
    if len(parts) < 5 or (parts[1], parts[3], path.suffix) != (SESSIONS_FOLDER, folder, suffix):
        raise ValueError(f"Not a file of the assistant's {folder}: {file}")
    if not path.is_file():
        raise FileNotFoundError(2, "No such file", file)
    return path
