from __future__ import annotations

import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

HFLIP_PROB = 0.50
ROTATE_PROB = 0.50
MAX_ROTATE_DEG = 5.0
ROTATION_PADDING_MODE = "zeros"

CLASS_TO_IDX = {"non_peritoneum": 0, "peritoneum": 1}
IDX_TO_CLASS = {0: "non_peritoneum", 1: "peritoneum"}

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _load_scipy(path: Path):
    from scipy.io import loadmat
    d = loadmat(path)
    return {
        k: v for k, v in d.items()
        if not k.startswith("__")
        and isinstance(v, np.ndarray)
        and np.issubdtype(v.dtype, np.number)
    }

def _load_h5(path: Path):
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                try:
                    arr = np.array(obj)
                    if np.issubdtype(arr.dtype, np.number):
                        out[name] = arr
                except Exception:
                    pass
        f.visititems(visitor)
    return out

def load_mat_image(path, mat_key="Newimage_N"):
    path = Path(path)

    try:
        candidates = _load_scipy(path)
    except (NotImplementedError, ValueError, OSError):
        candidates = _load_h5(path)

    if not candidates:
        raise ValueError(f"No numeric arrays found in {path}")

    # Support alternative MAT variable names without embedding data.
    key_order = []
    for key in (mat_key, "Newimage_N", "img"):
        if key and key not in key_order:
            key_order.append(key)

    selected_key = None
    arr = None

    for key in key_order:
        if key in candidates:
            candidate = np.squeeze(np.asarray(candidates[key]))
            if candidate.ndim == 2:
                selected_key = key
                arr = candidate
                break

    # Final safe fallback: if there is exactly one 2-D numeric array,
    # use it even when its variable name is different.
    if arr is None:
        two_d = []
        for key, value in candidates.items():
            candidate = np.squeeze(np.asarray(value))
            if candidate.ndim == 2:
                two_d.append((key, candidate))

        if len(two_d) == 1:
            selected_key, arr = two_d[0]
        else:
            raise KeyError(
                f"Could not uniquely identify a 2-D OCT image in {path.name}; "
                f"preferred key={mat_key!r}, available keys={list(candidates.keys())}"
            )

    if arr.ndim != 2:
        raise ValueError(
            f"{path.name}: selected key {selected_key!r} is not 2-D; "
            f"shape={arr.shape}"
        )

    if np.iscomplexobj(arr):
        arr = np.abs(arr)

    arr = arr.astype(np.float32, copy=False)

    if not np.isfinite(arr).all():
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            raise ValueError(f"All values invalid: {path}")
        arr = np.nan_to_num(
            arr,
            nan=float(np.median(finite)),
            posinf=float(finite.max()),
            neginf=float(finite.min()),
        )

    return arr

def percentile_normalize(arr):
    lo, hi = np.percentile(arr, [1.0, 99.0])

    if hi <= lo:
        lo, hi = float(np.min(arr)), float(np.max(arr))

    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)

    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo)
    return arr.astype(np.float32)

def prepare_input(x, image_size=224):
    x = F.interpolate(
        x.unsqueeze(0),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)

    # grayscale -> 3 channels for ImageNet-pretrained ResNet18
    x = x.repeat(3, 1, 1)

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=x.dtype,
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=x.dtype,
    ).view(3, 1, 1)

    return (x - mean) / std

class MildAug:
    """Training-only conservative geometric OCT augmentation.

    Input: float32 grayscale tensor [1, H, W] normalized to [0,1].
    Flip and rotation are independent Bernoulli draws, never used in EvalDataset.
    """
    def __init__(
        self,
        hflip=HFLIP_PROB,
        rotate_prob=ROTATE_PROB,
        max_rotate_deg=MAX_ROTATE_DEG,
        padding_mode=ROTATION_PADDING_MODE,
    ):
        self.hflip = float(hflip)
        self.rotate_prob = float(rotate_prob)
        self.max_rotate_deg = float(max_rotate_deg)
        self.padding_mode = str(padding_mode)
        for name, prob in (("hflip", self.hflip), ("rotate_prob", self.rotate_prob)):
            if not 0 <= prob <= 1:
                raise ValueError(f"{name} must be between 0 and 1: {prob}")
        if not 0 <= self.max_rotate_deg <= 15:
            raise ValueError("For OCT, use conservative rotation angles <= 15 degrees")
        if self.padding_mode not in ("zeros", "border", "reflection"):
            raise ValueError(f"Bad rotation padding mode: {self.padding_mode}")

    @staticmethod
    def _u(a, b):
        return float(torch.empty(1).uniform_(float(a), float(b)).item())

    def _rotate_small(self, x, angle_degrees):
        # Tensor x: [1,H,W]. Rotate spatial content via affine_grid/grid_sample.
        # No PIL or extra torchvision dependency and preserves shape.
        # mode=bilinear for continuous OCT intensities.
        angle = torch.tensor(angle_degrees * np.pi / 180.0, device=x.device, dtype=x.dtype)
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        theta = torch.zeros((1, 2, 3), device=x.device, dtype=x.dtype)
        h, w = x.shape[-2:]
        theta[0,0,0],theta[0,0,1] = cosine, -sine * h / w
        theta[0,1,0],theta[0,1,1] = sine * w / h, cosine
        grid = F.affine_grid(theta, size=(1, 1, x.shape[-2], x.shape[-1]), align_corners=False)
        out = F.grid_sample(
            x.unsqueeze(0), grid, mode="bilinear",
            padding_mode=self.padding_mode, align_corners=False,
        )
        return out.squeeze(0)

    def __call__(self, x):
        # 1) Conservative geometric transforms. Orientation-depth axis preserved.
        x = torch.clamp(x, 0.0, 1.0)
        if torch.rand(1).item() < self.hflip:
            x = torch.flip(x, dims=[2])  # width only; never vertical flip
        if self.max_rotate_deg > 0 and torch.rand(1).item() < self.rotate_prob:
            angle = self._u(-self.max_rotate_deg, self.max_rotate_deg)
            x = self._rotate_small(x, angle)

        return torch.clamp(x, 0.0, 1.0)

class TrainDataset(Dataset):
    def __init__(
        self,
        records,
        mat_key="Newimage_N",
        image_size=224,
        augmentor=None,
    ):
        self.records = list(records)
        self.mat_key = mat_key
        self.image_size = int(image_size)
        self.augmentor = augmentor or MildAug()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        path = Path(r["path"])
        y = int(r["label"])

        arr = percentile_normalize(
            load_mat_image(path, self.mat_key)
        )

        x = torch.from_numpy(arr).unsqueeze(0)
        x = self.augmentor(x)
        x = prepare_input(x, self.image_size)

        return x, y, str(path)

class EvalDataset(Dataset):
    def __init__(
        self,
        records,
        mat_key="Newimage_N",
        image_size=224,
    ):
        self.records = list(records)
        self.mat_key = mat_key
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        path = Path(r["path"])
        y = int(r["label"])

        arr = percentile_normalize(
            load_mat_image(path, self.mat_key)
        )

        x = torch.from_numpy(arr).unsqueeze(0)

        x = prepare_input(x, self.image_size)

        return x, y, str(path)
