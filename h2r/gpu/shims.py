"""Stand-ins for modules that the GPU projects import but our code paths never use.

SAM2, Depth Anything 3 and Wan2.1 import packages at module level that would break the licence rule if installed
(opencv bundles FFmpeg, easydict is LGPL-3.0, tqdm is MPL-2.0 + MIT, imageio-ffmpeg, decord, evo GPL-3.0, ...) or
that are only needed for their demos (gradio, open3d, moviepy). When such a module is not installed, a stub is put in
sys.modules. A stub only fails if something actually calls into it, with a message naming the module.
A few small pieces that *are* used are implemented here: cv2.resize (DA3 input resizing, done with Pillow),
easydict.EasyDict (Wan configs) and a pass-through tqdm.
"""
from __future__ import annotations

import importlib.util
import sys
import types


class _Missing:
    def __init__(self, name):
        self._name = name

    def __call__(self, *a, **k):
        raise RuntimeError(f"'{self._name}' is a stub in Hand to Robot GUI (licence rule); this code path is not "
                           f"supported. Please report which step needed it.")

    def __getattr__(self, item):
        return _Missing(f"{self._name}.{item}")

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __mro_entries__(self, bases):
        return (object,)


class _StubModule(types.ModuleType):
    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _Missing(f"{self.__name__}.{item}")


def _stub(name, **attrs):
    m = _StubModule(name)
    m.__path__ = []  # allow "import name.sub"
    m.__spec__ = importlib.util.spec_from_loader(name, loader=None)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, m)
    return m


def _have(name):
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class _StubFinder:
    """Meta-path finder: any submodule of a stubbed package (e.g. evo.core.trajectory) becomes a stub too."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        parent = name.rpartition(".")[0]
        if parent and isinstance(sys.modules.get(parent), _StubModule):
            return importlib.util.spec_from_loader(name, _StubLoader())
        return None


class _StubLoader:
    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


# ---- small real implementations
def _cv2_attrs():
    import numpy as np
    from PIL import Image

    INTER = {"INTER_NEAREST": 0, "INTER_LINEAR": 1, "INTER_CUBIC": 2, "INTER_AREA": 3, "INTER_LANCZOS4": 4}
    pil = {0: Image.NEAREST, 1: Image.BILINEAR, 2: Image.BICUBIC, 3: Image.BOX, 4: Image.LANCZOS}

    def resize(src, dsize, fx=None, fy=None, interpolation=1):
        a = np.asarray(src)
        w, h = dsize if dsize and dsize[0] else (int(round(a.shape[1] * fx)), int(round(a.shape[0] * fy)))
        if a.dtype == np.uint8:
            return np.asarray(Image.fromarray(a).resize((w, h), pil.get(interpolation, Image.BILINEAR)))
        chans = [a] if a.ndim == 2 else [a[..., c] for c in range(a.shape[2])]
        out = [np.asarray(Image.fromarray(c.astype(np.float32), mode="F").resize((w, h), pil.get(interpolation, Image.BILINEAR)))
               for c in chans]
        r = out[0] if a.ndim == 2 else np.stack(out, -1)
        return r.astype(a.dtype)

    return dict(resize=resize, **INTER)


class EasyDict(dict):
    """Minimal replacement for easydict.EasyDict (attribute access to a dict)."""

    def __init__(self, d=None, **kw):
        super().__init__()
        for k, v in dict(d or {}, **kw).items():
            self[k] = v

    def __setitem__(self, k, v):
        if isinstance(v, dict) and not isinstance(v, EasyDict):
            v = EasyDict(v)
        super().__setitem__(k, v)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v

    def update(self, d=None, **kw):
        for k, v in dict(d or {}, **kw).items():
            self[k] = v


class _Tqdm:
    def __init__(self, iterable=None, *a, total=None, **k):
        self.iterable = iterable
        self.total = total
        self.n = 0

    def __iter__(self):
        for x in self.iterable or ():
            self.n += 1
            yield x

    def __len__(self):
        return len(self.iterable) if self.iterable is not None else (self.total or 0)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def update(self, n=1):
        self.n += n

    def set_description(self, *a, **k):
        pass

    def set_postfix(self, *a, **k):
        pass

    def close(self):
        pass

    def write(self, s, *a, **k):
        print(s)


def install():
    """Install stubs for the modules listed here that are not installed. Safe to call many times."""
    if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _StubFinder())
    # stubs made elsewhere (hands.py) without a spec: importlib.util.find_spec(name) raises ValueError on them
    for name, mod in list(sys.modules.items()):
        if mod is not None and getattr(mod, "__spec__", 0) is None and getattr(mod, "__file__", None) is None \
                and name != "__main__":
            mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)
    cv2 = sys.modules.get("cv2")
    if cv2 is not None and getattr(cv2, "__file__", None) is None:   # a stub (e.g. from hands.py): complete it
        for k, v in _cv2_attrs().items():
            if not hasattr(cv2, k) or isinstance(getattr(cv2, k, None), _Missing):
                setattr(cv2, k, v)
    elif not _have("cv2"):
        _stub("cv2", **_cv2_attrs())
    if not _have("easydict"):
        _stub("easydict", EasyDict=EasyDict)
    if not _have("tqdm"):
        t = _stub("tqdm", tqdm=_Tqdm, trange=lambda *a, **k: _Tqdm(range(*a)))
        for sub in ("tqdm.auto", "tqdm.std", "tqdm.notebook"):
            _stub(sub, tqdm=_Tqdm, trange=t.trange)
    for name in ("imageio", "imageio_ffmpeg", "decord", "open3d", "moviepy", "moviepy.editor", "plyfile", "evo",
                 "e3nn", "gradio", "matplotlib", "matplotlib.pyplot", "matplotlib.cm", "sounddevice", "dashscope",
                 "pillow_heif", "fastapi", "uvicorn", "typer", "pycolmap", "xfuser", "qwen_vl_utils",
                 "pycocotools", "certifi"):
        if name in sys.modules:
            continue
        top = name.split(".")[0]
        top_is_stub = isinstance(sys.modules.get(top), _StubModule)
        if top_is_stub or not _have(top):
            if name == "certifi":
                _stub(name, where=lambda: "/etc/ssl/certs/ca-certificates.crt")
            else:
                _stub(name)


def _sdpa_flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None,
                          causal=False, window_size=(-1, -1), deterministic=False, dtype=None, version=None):
    """Drop-in for wan.modules.attention.flash_attention using PyTorch SDPA (q, k, v: B, L, heads, C)."""
    import torch
    import torch.nn.functional as F

    out_dtype = q.dtype
    dtype = dtype or torch.bfloat16
    if q.dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    if q_scale is not None:
        q = q * q_scale
    mask = None
    if k_lens is not None:
        lk = k.size(1)
        mask = (torch.arange(lk, device=k.device)[None, :] < k_lens.to(k.device)[:, None])[:, None, None, :]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                       dropout_p=dropout_p, is_causal=causal and mask is None, scale=softmax_scale)
    return o.transpose(1, 2).contiguous().to(out_dtype)


def patch_wan_attention():
    """Wan2.1's DiT calls flash_attention, which asserts that the flash-attn package is installed. When it is not,
    use PyTorch's scaled_dot_product_attention instead (same maths, a bit slower)."""
    import wan.modules.attention as A
    import wan.modules.model as M

    if getattr(A, "FLASH_ATTN_2_AVAILABLE", False) or getattr(A, "FLASH_ATTN_3_AVAILABLE", False):
        return False
    M.flash_attention = _sdpa_flash_attention
    return True
