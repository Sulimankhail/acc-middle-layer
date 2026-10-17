"""Design view <-> device view (the paper's Command Rewriter pattern), with
dt4acc-lib's CommandRewriter over a facility's Liaison Manager and
Translation Service."""
from __future__ import annotations

from typing import List, Sequence

from dt4acc_lib.model.utils.command import Command, TransactionCommand


def to_device_view(rewriter, steps: Sequence[TransactionCommand]) -> List[TransactionCommand]:
    """Design-view plan (lattice element, property) -> device-view plan."""
    return [TransactionCommand(transaction=[c for cmd in s.transaction for c in rewriter.forward(cmd)])
            for s in steps]


def to_design_view(rewriter, steps: Sequence[TransactionCommand]) -> List[TransactionCommand]:
    """Device-view plan (device, property) -> what it does in the lattice."""
    return [TransactionCommand(transaction=[c for cmd in s.transaction for c in rewriter.inverse(cmd)])
            for s in steps]


def lattice_effect(rewriter, cmd: Command) -> List[Command]:
    return list(rewriter.inverse(cmd))
