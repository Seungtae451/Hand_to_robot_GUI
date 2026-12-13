#!/usr/bin/env python3
"""List every installed Python distribution in this environment with its licence and flag anything that is not
clearly permissive (MIT / BSD / Apache / ISC / PSF / zlib / HPND / Unlicense / CNRI). Run with the env's python:

    .venv/bin/python scripts/license_audit.py            # every package
    .venv/bin/python scripts/license_audit.py --short    # only the flagged ones
"""
import re
import sys
from importlib import metadata

OK = re.compile(r"\b(MIT|BSD|Apache|ISC|PSF|Python Software Foundation|zlib|HPND|MIT-CMU|Unlicense|CNRI|0BSD|"
                r"Historical Permission|BSL-1\.0|Boost)\b", re.I)
BAD = re.compile(r"\b(GPL|LGPL|AGPL|MPL|Mozilla|EPL|CDDL|CC[- ]BY|Non[- ]?Commercial|Proprietary|NVIDIA)\b", re.I)
KNOWN = {  # licences we checked by hand where the metadata is empty or odd
    "pyopengl": "BSD-style (PyOpenGL licence)", "scipy": "BSD-3-Clause", "tokenizers": "Apache-2.0",
    "safetensors": "Apache-2.0", "omegaconf": "BSD-3-Clause", "hydra-core": "MIT", "iopath": "MIT",
    "sam-2": "Apache-2.0", "depth-anything-3": "Apache-2.0", "wan": "Apache-2.0", "mediapipe": "Apache-2.0",
    "torch": "BSD-3-Clause", "torchvision": "BSD-3-Clause", "triton": "MIT",
}


def lic(d):
    m = d.metadata
    name = (m.get("Name") or "").lower()
    if name in KNOWN:
        return KNOWN[name]
    parts = [m.get("License-Expression") or ""]
    lic_field = (m.get("License") or "").strip()
    if lic_field and len(lic_field) < 120:
        parts.append(lic_field)
    parts += [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License")]
    return " | ".join(p for p in parts if p) or "?"


rows, flagged = [], []
for d in sorted(metadata.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
    name = d.metadata.get("Name") or "?"
    if name.lower() in ("pip", "setuptools", "wheel"):
        continue
    L = lic(d)
    bad = bool(BAD.search(L)) or not OK.search(L)
    if name.lower().startswith(("nvidia-", "cuda-toolkit")):
        L, bad = "NVIDIA proprietary (CUDA runtime libraries, NVIDIA EULA)", True
    rows.append((name, d.version, L, bad))
    if bad:
        flagged.append(name)
w = max(len(r[0]) for r in rows)
short = "--short" in sys.argv
for name, ver, L, bad in rows:
    if short and not bad:
        continue
    print(f"{'!!' if bad else 'ok'}  {name:<{w}}  {ver:<12} {L[:90]}")
print(f"\n{len(rows)} packages, {len(flagged)} to review: {', '.join(flagged) or 'none'}")
sys.exit(1 if flagged else 0)
