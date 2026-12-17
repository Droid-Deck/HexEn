"""Convert the selected PE as data. Never load or execute the DLL."""
import argparse
import json
from pathlib import Path
import sys
from scripts import convert_dlss5_weights as c

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("chip", choices=["gpu", "v73", "v79"])
parser.add_argument("--weights", type=Path, default=Path("nvngx_dlssnr.dll"))
parser.add_argument("--output", type=Path, default=Path("model"))
parser.add_argument("--detail", action="store_true")
args = parser.parse_args()
model = args.output.resolve()
c.v35a.TeacherV35PresetABuilder.batch_windows = args.chip == "gpu"
# Keep the existing W4 schedule and slot name for both field sizes.
if not args.detail:
    c.RES_SPECS["320"] = (128, 64, 128, 64)
sys.argv = ["export", "--skip-dep-check", "--weights", str(args.weights.resolve()),
            "--preset", "preset-a", "--resolutions", "320", "--export-only",
            "--output", str(model)]
c.main()
session = json.loads((model / "session.json").read_text())
session["graph_options"]["opt_level"] = 3
session["graph_options"]["vtcm_mb"] = 4 if args.chip == "v73" else 8
session["graphs"][0]["graph_options"]["opt_level"] = 3
(model / "session.json").write_text(json.dumps(session))
tensors = (model / "graphs/g_320/tensors.txt").read_text().splitlines()
ends = [s for s in tensors if s and s.split()[1] in ("1", "2")]
if len(ends) != 2:
    raise ValueError("Expected two endpoints")
(model / "tensors.txt").write_text("\n".join(ends) + "\n")
