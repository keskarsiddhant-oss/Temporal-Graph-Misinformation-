"""
Relative-to-root timestamp normalisation (README Section 2.1, Q3, Section
7.2). Every dataset parser routes its timestamp handling through this
module -- including datasets that are already relative-to-root natively
(Twitter15/16) -- so the conversion interface is consistent even where the
conversion itself is a no-op, per Section 7.2's requirement.

Unit convention: relative time is expressed in SECONDS everywhere in this
project. PHEME's `created_at` fields are absolute and converted to a
relative-seconds offset from the cascade root here. Twitter15/16's native
tree time-delay field is in MINUTES (confirmed, README Section 3.3/3.4)
and is converted to seconds for consistency with PHEME, not left as
minutes, so the two datasets' relative_time values are directly comparable
in the same unit.
"""

from __future__ import annotations

from datetime import datetime

# Twitter API v1.1's `created_at` format, e.g. "Wed Jan 07 11:06:08 +0000 2015"
# (confirmed directly from the acquired PHEME archive, README Section 3.2).
TWITTER_CREATED_AT_FORMAT = "%a %b %d %H:%M:%S %z %Y"


def parse_twitter_created_at(created_at: str) -> datetime:
    """Parses a raw Twitter API v1.1 `created_at` string into a
    timezone-aware datetime."""
    return datetime.strptime(created_at, TWITTER_CREATED_AT_FORMAT)


def relative_seconds_from_created_at(event_created_at: str, root_created_at: str) -> float:
    """
    PHEME's timestamp normalisation (README Section 2.1, Q3): subtracts
    the cascade root's `created_at` from an event's `created_at`,
    returning the difference in seconds. Negative values are returned
    as-is rather than clamped, so a caller can detect and flag ordering
    anomalies (e.g. a "reaction" timestamped before its own root) instead
    of having them silently hidden.
    """
    event_time = parse_twitter_created_at(event_created_at)
    root_time = parse_twitter_created_at(root_created_at)
    return (event_time - root_time).total_seconds()


def minutes_to_relative_seconds(delay_minutes: float) -> float:
    """
    Twitter15/16's timestamp normalisation (README Section 2.1, Q3): the
    native `tree/*.txt` time-delay field is already relative-to-root, in
    minutes -- this converts it to seconds for unit consistency with
    PHEME's relative_seconds_from_created_at, without changing what it
    represents (still relative-to-root, still the same underlying
    quantity, just rescaled).
    """
    return delay_minutes * 60.0
