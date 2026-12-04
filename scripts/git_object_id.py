"""Validation for full Git object IDs."""

import re


_FULL_OBJECT_ID = re.compile(r"^(?:[0-9a-f]{64}|[0-9a-f]{40})$")


def is_full_object_id(value: object) -> bool:
    return isinstance(value, str) and _FULL_OBJECT_ID.fullmatch(value) is not None
