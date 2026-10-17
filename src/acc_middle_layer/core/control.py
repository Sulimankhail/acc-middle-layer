"""The ControlSystem protocol: the update primitive, asynchronously.

Every control-system layer (tango, epics, sim) implements it; engines and
applications only ever talk to this.
"""
from __future__ import annotations

from typing import Any, Dict, Protocol, Sequence, runtime_checkable

from dt4acc_lib.model.utils.command import Command, ReadCommand


@runtime_checkable
class ControlSystem(Protocol):
    async def read(self, cmd: ReadCommand) -> Any:
        """Present value of one device property."""

    async def update(self, cmd: Command) -> None:
        """update(dev_id, prop_id, value): returns once the control system
        accepted the setpoint (not once its effect is visible)."""

    async def settle(self, observables: Sequence[ReadCommand], *, stable: float, timeout: float
                     ) -> Dict[ReadCommand, Any]:
        """Return the observables once they reflect the preceding updates:
        changed and then unchanged for ``stable`` seconds; if they do not
        change within ``timeout`` they are taken as current."""

    async def close(self) -> None:
        ...
