"""The Recycle Bin: the one place PRISM's own code moves a file or a folder there.

A person can put back what stands there, so what is deleted for them goes there and is never erased. The function is
looked up in this module at each call, never bound to a name elsewhere: the suites put a guard in its place, which moves
nothing.
"""
from PySide6.QtCore import QFile


def move_to_recycle_bin(path) -> bool:
    """Move ``path``, a file or a whole folder, to the Recycle Bin. What the system answers: whether it went, False for a
    path that is not there, one another program holds, and a drive that has no Recycle Bin. A caller that says what
    became of a folder looks at the folder."""
    answer = QFile.moveToTrash(str(path))
    return bool(answer[0] if isinstance(answer, tuple) else answer)      # with the place it went to, or without
