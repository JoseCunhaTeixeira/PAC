"""How every route answers what sigpipe and PAC refuse, one way for all of them (answered), a
name a route takes in its path that must be a name of its folder's own (PathName), and a run in
its path (RunPath)."""

from collections.abc import Callable
from typing import Annotated

import fastapi
from fastapi import HTTPException

from pac.bookkeeping.locks import RunBusy
from pac.io.dispersion_images import NoCurveFound
from pac.models.modeling import NAME_PATTERN
from pac.models.request import RUN_FOLDER_PATTERN

# A drawing's name, or a file's, in a route's path: a name of its folder's own.
type PathName = Annotated[str, fastapi.Path(pattern=NAME_PATTERN)]
# A run in a route's path, as a body names it (RunFolder): no other spelling of its folder.
type RunPath = Annotated[str, fastapi.Path(pattern=RUN_FOLDER_PATTERN)]


def answered[T](do: Callable[[], T], refused_status: int = 404) -> T:
    """`do()`, what it refuses as the page reads it: a run another program writes (RunBusy) 409,
    no curve found in a pick (NoCurveFound) 422, any other ValueError or a file not there
    (FileNotFoundError: no such run, window or record: 404; a drawing, a profile or a file refused:
    422) `refused_status`, and any other OSError (a permission, a full disk: the server's failure)
    500, each its reason as the detail. A run's file from an earlier PAC (FileUnreadable) is
    answered app-wide (pac.api.main)."""
    try:
        return do()
    except RunBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except NoCurveFound as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=refused_status, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
