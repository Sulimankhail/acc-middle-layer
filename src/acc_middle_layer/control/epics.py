"""EPICS control system (p4p, PV Access; pythonSoftIOC / QSRV serve CA
records over PVA too).

Commands come in the Liaison Manager's device view (device, liaison
property); the PV is ``{prefix}:{device}:{field}`` with ``field_of`` mapping
a liaison property to the record's field name (e.g. ``set_current`` ->
``set``), unknown ones used as given. ``settle`` as the Tango layer: poll
until changed and then stable for ``stable`` s.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
from dt4acc_lib.model.utils.command import Command, ReadCommand


class EpicsControlSystem:
    def __init__(self, prefix: str = "", field_of: Optional[Mapping[str, str]] = None, *,
                 provider: str = "pva", timeout: float = 30.0, poll: float = 0.1):
        from p4p.client.asyncio import Context

        self.prefix, self.field_of = prefix, dict(field_of or {})
        self.ctx = Context(provider, nt=False)
        self.timeout, self.poll = timeout, poll

    def pv(self, device: str, prop: str) -> str:
        name = f"{device}:{self.field_of.get(prop, prop)}"
        return f"{self.prefix}:{name}" if self.prefix else name

    async def read(self, cmd: ReadCommand) -> Any:
        v = await asyncio.wait_for(self.ctx.get(self.pv(cmd.id, cmd.property)), self.timeout)
        v = v.value if hasattr(v, "value") else v
        return np.asarray(v) if isinstance(v, (list, np.ndarray)) else v

    async def update(self, cmd: Command) -> None:
        await asyncio.wait_for(self.ctx.put(self.pv(cmd.id, cmd.property), cmd.value), self.timeout)

    async def _snapshot(self, observables):
        return {o: np.asarray(await self.read(o)) for o in observables}

    async def settle(self, observables: Sequence[ReadCommand], *, stable: float = 3.0, timeout: float = 10.0
                     ) -> Dict[ReadCommand, Any]:
        loop = asyncio.get_running_loop()
        last = await self._snapshot(observables)
        t_change, t_end = None, loop.time() + timeout
        while True:
            await asyncio.sleep(self.poll)
            now = await self._snapshot(observables)
            if any(now[o].shape != last[o].shape or not np.array_equal(now[o], last[o]) for o in observables):
                last, t_change = now, loop.time()
            elif t_change is not None and loop.time() - t_change >= stable:
                return last
            elif t_change is None and loop.time() >= t_end:
                return last

    async def close(self) -> None:
        self.ctx.close()
