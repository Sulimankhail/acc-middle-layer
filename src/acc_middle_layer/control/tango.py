"""Tango control system (PyTango asyncio).

Commands come in the device view of the Liaison Manager (device name,
liaison property, e.g. ``set_current``); ``attribute_of`` maps a liaison
property to the Tango attribute that holds it on the facility's devices
(e.g. ``set_current`` -> ``current_set``), unknown ones are used as given.

* no client-side polling: on the dt4acc twin polling reads compete with a
  write for the device's serialization monitor;
* client timeout 30 s: a twin write waits while the 6D optics are being
  recalculated;
* settle: poll the observables until they changed and then stayed the same
  for ``stable`` s (a twin recalculates every ~2.3 s; "any change" is not
  enough, a late update of the previous step also counts as a change).
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
from dt4acc_lib.model.utils.command import Command, ReadCommand


class TangoControlSystem:
    def __init__(self, attribute_of: Optional[Mapping[str, str]] = None, *,
                 timeout_ms: int = 30000, poll: float = 0.1):
        self.attribute_of = dict(attribute_of or {})
        self.timeout_ms, self.poll = timeout_ms, poll
        self._proxies: Dict[str, Any] = {}

    async def _proxy(self, device: str):
        if device not in self._proxies:
            import tango.asyncio

            dp = await tango.asyncio.DeviceProxy(device)
            dp.set_timeout_millis(self.timeout_ms)
            self._proxies[device] = dp
        return self._proxies[device]

    def _attr(self, prop: str) -> str:
        return self.attribute_of.get(prop, prop)

    async def read(self, cmd: ReadCommand) -> Any:
        dp = await self._proxy(cmd.id)
        return (await dp.read_attribute(self._attr(cmd.property))).value

    async def update(self, cmd: Command) -> None:
        dp = await self._proxy(cmd.id)
        await dp.write_attribute(self._attr(cmd.property), cmd.value)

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
        self._proxies.clear()
