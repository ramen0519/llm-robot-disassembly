"""Create the synthetic desktop STEP and its two normal input previews in WSL."""
from pathlib import Path
import subprocess
import sys
import tempfile


DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parents[1]
sys.path.insert(0, str(ROOT))

from caseplanner.geometry import prepare
from caseplanner.images import Scene


def main():
    step = DEMO / "three_parts.step"
    if not step.exists():
        subprocess.run(["/usr/bin/python3", "-B", str(DEMO / "make_example.py")], check=True)

    # Render the same assembled transforms and camera directions as tools/run_disassembly.py.
    cache = ROOT / ".runtime"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        prepared = Path(temporary) / "input"
        prepare(step, prepared, "desktop_demo")
        scene = Scene(prepared)
        scene.render(scene.assembled, DEMO / "top.png")
        scene.render(scene.assembled, DEMO / "oblique.png", direction=(1, 1, 1))


if __name__ == "__main__":
    main()
