"""Keep one busy source from filling the email."""
from collections import Counter
from typing import Callable, Iterable, List, Mapping, Optional, TypeVar


T = TypeVar("T")


def limit_per_source(
    items: Iterable[T],
    source: Callable[[T], str],
    limit: int,
    taken: Optional[Mapping[str, int]] = None,
) -> List[T]:
    """The first `limit` items of each source, in the same order.

    `taken` counts what each source has already used of its limit.
    """
    counts = Counter(taken or {})
    kept = []
    for item in items:
        if counts[source(item)] < limit:
            counts[source(item)] += 1
            kept.append(item)
    return kept
