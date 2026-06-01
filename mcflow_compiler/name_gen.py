"""
Generates short, unique, ordered names for compiled subfiles.

Sequence: 0, 1, ..., 9, a, b, ..., z, 00, 01, ..., 0z, 10, ...

This gives a compact, filesystem-friendly, lexicographically ordered
naming scheme for an unlimited number of generated subfunctions.
"""


def _to_base36(n: int) -> str:
    if n < 0:
        raise ValueError("n must be non-negative")
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    if n == 0:
        return "0"
    result = ""
    while n:
        result = digits[n % 36] + result
        n //= 36
    return result


class NameGen:
    """Stateful counter that hands out base-36 names in order.

    Each ExecuteBlock that requires a subfunction consumes one name.
    Create a fresh NameGen per compiled function scope so sibling
    subfunctions are numbered independently.
    """

    def __init__(self) -> None:
        self._counter = 0

    def next(self) -> str:
        name = _to_base36(self._counter)
        self._counter += 1
        return name

    def reset(self) -> None:
        self._counter = 0
