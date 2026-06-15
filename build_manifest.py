"""Scan figures/ and write figures.json (used by the web app)."""

import json
from pathlib import Path

ROOT = Path(__file__).parent
files = sorted(p.name for p in (ROOT / "figures").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
manifest = [f"figures/{name}" for name in files]
(ROOT / "figures.json").write_text(json.dumps(manifest, indent=2))
print(f"wrote {len(manifest)} entries to figures.json")
