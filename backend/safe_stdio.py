"""Thread-safe stdout/stderr guard against revoked PTYs (macOS EIO) and noisy third-party SDKs."""
from __future__ import annotations

import contextlib
import errno
import sys
import threading
from typing import Any, Iterable, Iterator

_SAFE_IO_ERRNOS = frozenset(
    err
    for err in (
        getattr(errno, "EIO", None),
        getattr(errno, "EPIPE", None),
        getattr(errno, "EBADF", None),
    )
    if isinstance(err, int)
)

_INSTALL_LOCK = threading.Lock()


class _SafeStdioProxy:
    """Wrap a stdio stream so per-thread suppression and revoked-PTY writes never raise EIO."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._local = threading.local()
        self._broken = False

    def _is_suppressed(self) -> bool:
        return int(getattr(self._local, "suppress_depth", 0)) > 0

    def _push_suppress(self) -> None:
        cur = int(getattr(self._local, "suppress_depth", 0))
        self._local.suppress_depth = cur + 1

    def _pop_suppress(self) -> None:
        cur = int(getattr(self._local, "suppress_depth", 0))
        self._local.suppress_depth = max(0, cur - 1)

    def write(self, data: str) -> int:
        if self._is_suppressed() or self._broken:
            return len(data)
        try:
            written = self._stream.write(data)
            return len(data) if written is None else int(written)
        except OSError as exc:
            if exc.errno in _SAFE_IO_ERRNOS:
                self._broken = True
                return len(data)
            raise

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        if self._is_suppressed() or self._broken:
            return
        try:
            self._stream.flush()
        except OSError as exc:
            if exc.errno in _SAFE_IO_ERRNOS:
                self._broken = True
                return
            raise

    def isatty(self) -> bool:
        if self._broken:
            return False
        try:
            return bool(self._stream.isatty())
        except OSError:
            return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def install_safe_stdio() -> None:
    """Install EIO/EPIPE-safe proxies on sys.stdout and sys.stderr (idempotent)."""
    with _INSTALL_LOCK:
        if sys.stdout is not None and not isinstance(sys.stdout, _SafeStdioProxy):
            sys.stdout = _SafeStdioProxy(sys.stdout)
        if sys.stderr is not None and not isinstance(sys.stderr, _SafeStdioProxy):
            sys.stderr = _SafeStdioProxy(sys.stderr)


@contextlib.contextmanager
def suppress_thread_stdout() -> Iterator[None]:
    """Silence sys.stdout only on the calling thread while running noisy third-party SDK calls."""
    current = sys.stdout
    if isinstance(current, _SafeStdioProxy):
        current._push_suppress()
        try:
            yield
        finally:
            current._pop_suppress()
        return

    proxy = _SafeStdioProxy(current)
    proxy._push_suppress()
    sys.stdout = proxy
    try:
        yield
    finally:
        proxy._pop_suppress()
        if sys.stdout is proxy:
            sys.stdout = current
