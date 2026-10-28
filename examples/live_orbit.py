"""Live closed orbit of a running BESSY II twin: x and y at the BPMs along the
ring, as the change since the plot started (or absolute with --absolute), the
tunes in the title. For watching a measurement (steerer response, LOCO) as it
runs. Needs p4p and matplotlib with a GUI backend.

    DT4ACC_PREFIX=BLOCO python examples/live_orbit.py [--absolute] [--period 0.3]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from p4p.client.thread import Context


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default=os.environ.get("DT4ACC_PREFIX", ""))
    p.add_argument("--absolute", action="store_true", help="the orbit itself, not its change")
    p.add_argument("--period", type=float, default=0.3, help="s between updates")
    a = p.parse_args()
    ctx = Context("pva", nt=False)

    def get(name):
        return ctx.get(f"{a.prefix}:{name}" if a.prefix else name, timeout=5)["value"]

    names = list(get("beam:orbit:names"))
    s_of = dict(zip(get("survey:names"), get("survey:s")))
    bpm = [k for k, n in enumerate(names) if n.startswith("BPMZ")]
    s = np.array([s_of.get(names[k], np.nan) for k in bpm])

    def orbit():
        return np.asarray(get("beam:orbit:x"))[bpm] * 1e3, np.asarray(get("beam:orbit:y"))[bpm] * 1e3

    ref = orbit()
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    lines = []
    for ax, plane in zip(axes, ("x", "y")):
        line, = ax.plot(s, np.zeros_like(s), "o-", ms=3, lw=0.8)
        lines.append(line)
        ax.set_ylabel(f"{'' if a.absolute else 'Δ'}{plane} [mm]")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("s [m]")

    def update(_):
        try:
            now = orbit()
            qx, qy = get("TUNEZR:flq:rdH"), get("TUNEZR:flq:rdV")
        except Exception as exc:  # noqa: BLE001 -- keep the window, show why
            fig.suptitle(f"{a.prefix}: {exc}")
            return lines
        for ax, line, v, r in zip(axes, lines, now, ref):
            y = v if a.absolute else v - r
            line.set_ydata(y)
            lim = max(np.nanmax(np.abs(y)) * 1.2, 1e-4)
            ax.set_ylim(-lim, lim)
        dx, dy = (np.sqrt(np.nanmean((v - r) ** 2)) for v, r in zip(now, ref))
        fig.suptitle(f"BESSY II twin {a.prefix}: orbit at {len(bpm)} BPMs{'' if a.absolute else ' - at start'}; "
                     f"rms Δx {dx:.4f} mm, Δy {dy:.4f} mm; tunes {qx:.4f} / {qy:.4f}")
        return lines

    anim = FuncAnimation(fig, update, interval=int(a.period * 1000), cache_frame_data=False)  # noqa: F841
    plt.show()


if __name__ == "__main__":
    main()
