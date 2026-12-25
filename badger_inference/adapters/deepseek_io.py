"""Optional macOS cache bypass for the native V4.1 expert reader only."""

import fcntl
import os
import weakref


def reader_fd(plan, fd):
    # A dup shares status with the vendor handle. Reopen the verified file so
    # MLX, the original loader and Engram reads retain their original policy.
    if os.getenv("BADGER_DEEPSEEK_NOCACHE") != "1":
        return fd
    if not hasattr(fcntl, "F_NOCACHE"):
        raise RuntimeError("BADGER_DEEPSEEK_NOCACHE requires Darwin F_NOCACHE")
    handles = getattr(plan, "_badger_handles", None)
    if handles is None:
        handles = plan._badger_handles = {}
    if fd not in handles:
        name = next(name for name, source in plan._fds.items() if source == fd)
        own = os.open(plan.path / name, os.O_RDONLY)
        try:
            if not os.path.samestat(os.fstat(fd), os.fstat(own)):
                raise RuntimeError("Expert shard changed during load")
            fcntl.fcntl(own, fcntl.F_NOCACHE, 1)
            weakref.finalize(plan, os.close, own)
        except BaseException:
            os.close(own)
            raise
        handles[fd] = own
    return handles[fd]
