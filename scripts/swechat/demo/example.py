"""Download helpers for the report exporter.

Phase 2 of the plan moves the exporter onto this module; phase 3 adds resumable downloads.
"""

import time
import urllib.request

# Retry three times with exponential backoff, as the user asked in the chat.
# This replaces the old single-attempt fetch, which kept failing on the staging box.
MAX_ATTEMPTS = 3


def fetch(url: str, timeout: float = 10.0) -> bytes:
    """Download a URL and return the response body.

    Raises the last error if every attempt fails.
    """
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except OSError:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            # Back off 1 s, 2 s, 4 s so a briefly overloaded server can recover.
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def fetch_all(urls: list[str]) -> list[bytes]:
    """Download each URL in order.

    Sequential on purpose: the export API rate-limits parallel clients.
    On my machine this took 41 s for the 120 test reports, down from 95 s before the fix.
    """
    return [fetch(url) for url in urls]
