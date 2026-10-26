"""Paths to third-party model files used by the simulation"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PANDA_DIR = REPO_ROOT / "third_party" / "franka_emika_panda"
PANDA_SCENE_XML = PANDA_DIR / "scene.xml"
