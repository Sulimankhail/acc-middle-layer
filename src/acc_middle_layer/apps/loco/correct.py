"""LOCO stage 4: correction -- write every fitted group back so that its
fitted error is cancelled: relative groups before / (1 + fraction p),
absolute (skew) before - fraction p scale. A separate, explicit step:
fitting never changes the machine. Returns (and saves) a Correction model."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

from ...core.models import Correction, GroupChange, LocoResult


async def apply(cs, result: LocoResult, *, fraction: float = 1.0, result_file: Optional[str] = None,
                out: Optional[Path] = None) -> Correction:
    changes = []
    for g, p in zip(result.groups, result.fitted_relative):
        before = float(await cs.read(ReadCommand(id=g.device, property=g.property)))
        after = before / (1 + fraction * p) if g.mode == "relative" else before - fraction * p * g.scale
        await cs.update(Command(id=g.device, property=g.property, value=after,
                                behaviour_on_error=BehaviourOnError.stop))
        changes.append(GroupChange(device=g.device, property=g.property, before=before, after=after, fitted=p))
    c = Correction(facility=result.facility, result=result_file, fraction=fraction, changes=changes)
    if out is not None:
        c.save(out)
    return c
