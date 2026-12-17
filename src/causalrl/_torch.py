"""A private CPU random stream for torch sampling, so seeding never leaks into the caller's process.

Every seeded torch draw in the library runs inside :func:`private_cpu_rng`: the process-global
stream is forked, replaced by the private one for the body, and restored afterwards, so a fit or a
sample is a function of its own seed and not of when it ran. Only the CPU stream is forked; the
library samples on CPU, and forking the CUDA streams would initialise the CUDA driver (and fail on a
machine whose driver is present but unusable).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import torch

__all__ = ["private_cpu_rng"]


@contextmanager
def private_cpu_rng(
    seed: int | None = None, *, state: torch.Tensor | None = None
) -> Generator[None]:
    """Run the body on a private CPU stream seeded by ``seed``, or resumed from ``state``.

    With neither, the stream starts from a fresh :class:`torch.Generator`'s fixed default state, so
    repeated unseeded calls draw the same values. Read ``torch.random.get_rng_state()`` inside the
    body to carry the stream forward.
    """
    generator = torch.Generator()  # type: ignore[reportPrivateImportUsage]
    if state is not None:
        generator.set_state(state)
    elif seed is not None:
        generator.manual_seed(seed)
    with torch.random.fork_rng(devices=[]):  # type: ignore[reportUnknownMemberType]
        torch.random.set_rng_state(generator.get_state())  # type: ignore[reportUnknownMemberType]
        yield
