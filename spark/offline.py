"""Block Python-level network access during inference.

Container deployment must also disable networking; this guard is an additional check.
"""
from contextlib import contextmanager
import sys

_depth = 0
_installed = False
_EVENTS = {
    "socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
    "socket.gethostbyaddr", "socket.sendto", "socket.sendmsg",
    "urllib.Request", "http.client.connect",
}


def _audit(event, args):
    if _depth and event in _EVENTS:
        raise PermissionError(f"network access is disabled during inference ({event})")


@contextmanager
def offline():
    global _depth, _installed
    if not _installed:
        sys.addaudithook(_audit)
        _installed = True
    _depth += 1
    try:
        yield
    finally:
        _depth -= 1
