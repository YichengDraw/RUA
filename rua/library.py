"""Prompts for reusable symbolic programs over observed entities."""

from .program import GUIDE, compact
from .relations import GUIDE as RELATIONS


def learn_prompt(scene: dict) -> str:
    return "\n".join(
        (
            GUIDE,
            RELATIONS,
            "Guard the instruction and required observation fields with a top-level if. "
            "Select entities from current descriptions. Use the declared symbols and parameters.",
            compact(scene),
        )
    )
