"""Progress bars and step banners for SLURM / CLI logs."""

from __future__ import annotations

import logging
import sys
from typing import Iterable, Optional, TypeVar

from tqdm import tqdm

T = TypeVar("T")

logger = logging.getLogger("matra")


def begin_step(name: str, detail: str = "") -> None:
    extra = f" — {detail}" if detail else ""
    msg = f"=== STEP {name}{extra} ==="
    logger.info(msg)
    print(msg, file=sys.stderr, flush=True)


def end_step(name: str, detail: str = "") -> None:
    extra = f" — {detail}" if detail else ""
    msg = f"=== DONE {name}{extra} ==="
    logger.info(msg)
    print(msg, file=sys.stderr, flush=True)


def pbar(iterable: Iterable[T], desc: str, total: Optional[int] = None) -> Iterable[T]:
    return tqdm(
        iterable,
        desc=desc,
        total=total,
        file=sys.stderr,
        mininterval=2.0,
        dynamic_ncols=True,
        smoothing=0.05,
    )
