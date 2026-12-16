from typing import Annotated, Any

from fastapi import File, Form
from pydantic import BeforeValidator
from starlette.datastructures import UploadFile


def _read_upload(value: Any) -> Any:
    # FastAPI passes UploadFile objects through when a file is nested in a form model.
    return value.file.read() if isinstance(value, UploadFile) else value


FileForm = Annotated[bytes, File(...), BeforeValidator(_read_upload)]
StrForm = Annotated[str, Form()]
IntForm = Annotated[int, Form()]
FloatForm = Annotated[float, Form()]
BoolForm = Annotated[bool, Form()]
