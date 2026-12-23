# Copyright (c) Panocular AI.
#
# What the coordinators' payloads share: each begins with a JSON line that names its
# format, {"format": "<name>/<version>", ...}, and carries data only -- JSON and the raw
# bytes of arrays, never objects. A reader takes the one format it knows.

import re


class WireFormatError(RuntimeError):
    """Two sites of a run write and read different formats. Retrying can't help."""


#: The first bytes of a payload that are enough to name its format.
FORMAT_HEAD = 80


def check_format(payload: bytes, want: str) -> None:
    """Raise WireFormatError, naming both formats, unless ``payload`` is a ``want``."""
    head = bytes(payload[:FORMAT_HEAD])
    if named := re.match(rb'\{"format": "([\w./-]{1,64})"', head):
        got = named[1].decode()
    elif head[:4] == b"PK\x03\x04":
        got = "torch.save"
    else:
        got = "pickle" if head[:1] == b"\x80" else "unknown"
    if got != want:
        raise WireFormatError(
            f"expected the format {want!r}, got {got!r}; "
            "run the same engine version on every site"
        )
