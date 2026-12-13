"""Download the GPU model weights into models/.   python -m h2r.gpu.download sam2 da3 vace

SAM 2.1 checkpoints come from Meta's download server, DA3-BASE and Wan2.1-VACE-1.3B from Hugging Face (set
HF_ENDPOINT for a mirror). All three are Apache-2.0 and need no account or licence acceptance.
"""
from __future__ import annotations

import sys


def main(argv=None):
    from . import da3_camera, sam2_mask, vace_inpaint

    what = (argv if argv is not None else sys.argv[1:]) or ["sam2", "da3", "vace"]
    ok = True
    for w in what:
        try:
            if w == "sam2":
                for size in ("base_plus", "tiny"):
                    print("ok ", sam2_mask.download(size), flush=True)
            elif w == "da3":
                print("ok ", da3_camera.download(), flush=True)
            elif w == "vace":
                print("VACE 1.3B weights (about 19 GB incl. the T5 text encoder) ...", flush=True)
                print("ok ", vace_inpaint.download(), flush=True)
            else:
                print("unknown:", w)
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"!!  {w}: {exc}\n    Copy the files into models/ by hand (see README, GPU section) and re-run.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
