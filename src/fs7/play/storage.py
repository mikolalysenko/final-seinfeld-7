"""Publish a complete save by replacing its file on the same filesystem."""

import os
import tempfile
from pathlib import Path


def write_save(path: Path, data: bytes, *, replace: bool = True) -> None:
    reserved = False
    if not replace:
        # Claim the target name exclusively without os.link(), which stalls on
        # the mini's macOS NFS mount even on a closed file descriptor (T620).
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.close(fd)
        reserved = True
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".saving-", delete=False) as output:
            tmp = Path(output.name)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp, path)
        tmp = None
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        if reserved:
            path.unlink(missing_ok=True)
        raise
