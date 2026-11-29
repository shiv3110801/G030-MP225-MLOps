"""Mask the two verified bad readings in the original training data."""

import pandas as pd

from .audit import AC, LEAK, SENTINEL

STUCK_ROOMS_START = "2026-04-05"
STUCK_ROOMS_END = "2026-04-27"


def clean_train(frame):
    """Return a cleaned copy. The model fits medians on its training rows."""
    cleaned = frame.drop(columns=LEAK).copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"])
    cleaned[AC] = cleaned[AC].mask(cleaned[AC].eq(SENTINEL))
    stuck_rooms = cleaned["date"].between(STUCK_ROOMS_START, STUCK_ROOMS_END)
    cleaned["rooms"] = cleaned["rooms"].mask(stuck_rooms)
    return cleaned
