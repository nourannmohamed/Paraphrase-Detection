"""The fixed 24-symbol observation vocabulary."""

from ..config import OBSERVATION_NAMES, Observation


def observation_name(value: int | Observation) -> str:
    return OBSERVATION_NAMES[int(value)]


def observation_id(value: str | Observation | int) -> int:
    if isinstance(value, str):
        return Observation[value].value
    return int(value)
