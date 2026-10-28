"""Diagnostics and inspection plots of a LOCO fit after the fact: residuals
per BPM and steerer (outliers), parameter errors and correlation, the
sensitivity map, the response matrices, dispersion (if measured).

    python examples/loco_diagnostics.py results/<facility>/<run>/loco_result.json --facility bessyii \
        [--dispersion .../dispersion.json] [--jacobian jac.json.gz] [--lattice FILE] [--out DIR]
"""
import argparse
import importlib
from pathlib import Path

from acc_middle_layer.apps.loco import diagnostics, plots
from acc_middle_layer.core.models import Dispersion, LocoJacobian, LocoResult, OrbitResponse


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("result")
    p.add_argument("--facility", choices=("maxiv_r1", "bessyii"), required=True)
    p.add_argument("--response", default=None, help="default: the result's")
    p.add_argument("--dispersion", default=None)
    p.add_argument("--jacobian", default=None)
    p.add_argument("--lattice", default=None)
    p.add_argument("--out", default=None, help="default: next to the result, plots/")
    a = p.parse_args()
    fac = importlib.import_module(f"acc_middle_layer.facility.{a.facility}")
    result = LocoResult.load(a.result)
    resp_file = a.response or result.response
    resp = OrbitResponse.load(resp_file)
    _, lm, ts = fac.managers()
    d = diagnostics.from_result(result, resp, fac.setup("sim", lattice_file=a.lattice), fac.lattice(a.lattice), lm, ts,
                                dispersion=Dispersion.load(a.dispersion) if a.dispersion else None,
                                jacobian=LocoJacobian.load(a.jacobian) if a.jacobian else None,
                                result_file=a.result, response_file=resp_file)
    out = Path(a.out) if a.out else Path(a.result).parent / "plots"
    out.mkdir(parents=True, exist_ok=True)
    print(d.save(out.parent / "loco_diagnostics.json"))
    for f in plots.diagnostics(result, resp, d, out):
        print(f)


if __name__ == "__main__":
    main()
