"""Plots of a LOCO campaign (examples/loco_correction.py) from its data
models: beta beating per state, fitted vs injected, chi2. Needs only
numpy, pydantic and matplotlib.

    python examples/plot_loco_campaign.py results/<facility>/<run>/campaign.json [OUT_DIR]
"""
import sys
from pathlib import Path

from acc_middle_layer.apps.loco.plots import campaign
from acc_middle_layer.core.models import LocoCampaign

if __name__ == "__main__":
    path = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else path.parent / "plots"
    for f in campaign(LocoCampaign.load(path), out, path.parent):
        print(f)
