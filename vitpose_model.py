"""mmcv/mmpose-free ViTPose wrapper for HaMeR.

Drop-in replacement for the original ``vitpose_model.ViTPoseModel`` that used
``mmpose.apis`` (mmpose 0.x / mmcv 1.3.9).  The ViT-H backbone, the
TopdownHeatmapSimpleHead and the top-down test pipeline (bbox -> center/scale,
affine crop, flip test, heatmap decoding) are re-implemented here in plain
PyTorch + NumPy + OpenCV, so this works with any modern stack
(torch 2.x, mmcv 2.x / mmpose 1.x installed or not).

It loads the same checkpoint HaMeR ships
(``_DATA/vitpose_ckpts/vitpose+_huge/wholebody.pth``) and reproduces the
mmpose outputs: 133 COCO-WholeBody keypoints per person, ``[x, y, score]`` in
image pixels.  Hands are ``keypoints[-42:-21]`` (left) and ``keypoints[-21:]``
(right), exactly as before.
"""
from __future__ import annotations

import ctypes
import gc
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

# Checkpoint lookup: $VITPOSE_CKPT, else <CACHE_DIR_HAMER or ./_DATA>/vitpose_ckpts/...
ROOT_DIR = "./"
_DEFAULT_REL = "vitpose_ckpts/vitpose+_huge/wholebody.pth"


def _default_ckpt() -> str:
    if os.environ.get("VITPOSE_CKPT"):
        return os.environ["VITPOSE_CKPT"]
    if os.environ.get("CACHE_DIR_HAMER"):
        return os.path.join(os.environ["CACHE_DIR_HAMER"], _DEFAULT_REL)
    return os.path.join(ROOT_DIR, "_DATA", _DEFAULT_REL)


# --------------------------------------------------------------------------
# Host-memory helpers. On Jetson, CPU and GPU share one RAM pool, so every
# transient CPU copy of the weights competes with the GPU copy.
# --------------------------------------------------------------------------
def _libc():
    try:
        return ctypes.CDLL("libc.so.6")
    except OSError:  # not glibc (macOS, Windows, musl)
        return None


def limit_malloc_caching(threshold_bytes: int = 1 << 20) -> None:
    """Allocate blocks >= threshold with mmap so freeing them returns RAM to the OS at once.

    glibc otherwise raises its mmap threshold after large frees and keeps the freed
    weight buffers in its heap, where the GPU cannot use them. Call before loading models.
    """
    libc = _libc()
    if libc is not None:
        libc.mallopt(-3, int(threshold_bytes))  # M_MMAP_THRESHOLD (fixing it also stops the dynamic raise)


def release_host_memory() -> None:
    """Free unreferenced objects and hand freed heap memory back to the OS."""
    gc.collect()
    libc = _libc()
    if libc is not None:
        libc.malloc_trim(0)


def load_checkpoint(path: str, weights_only: bool = True):
    """torch.load memory-mapped from disk: tensors are read on demand rather than copied
    into RAM, so unused entries (optimizer state, MoE experts) cost nothing.
    Falls back to a normal load for legacy (non-zip) checkpoints."""
    try:
        return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=True)
    except (RuntimeError, TypeError):
        return torch.load(path, map_location="cpu", weights_only=weights_only)


# --------------------------------------------------------------------------
# Model (state_dict compatible with mmpose's TopDown(ViT, TopdownHeatmapSimpleHead))
# --------------------------------------------------------------------------
class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(q, k, v)  # scale = head_dim**-0.5, same as ViTPose
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 16, embed_dim: int = 1280):
        super().__init__()
        # ViTPose: padding = 4 + 2 * (ratio // 2 - 1) = 2 for ratio=1
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, padding=2)

    def forward(self, x):
        x = self.proj(x)
        hp, wp = x.shape[2], x.shape[3]
        return x.flatten(2).transpose(1, 2), (hp, wp)


class ViT(nn.Module):
    def __init__(self, img_size=(256, 192), patch_size=16, embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4.0):
        super().__init__()
        self.patch_embed = PatchEmbed(patch_size, embed_dim)
        num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.last_norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x):
        B = x.shape[0]
        x, (hp, wp) = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        for blk in self.blocks:
            x = blk(x)
        x = self.last_norm(x)
        return x.permute(0, 2, 1).reshape(B, -1, hp, wp)


class HeatmapHead(nn.Module):
    """TopdownHeatmapSimpleHead: 2x (deconv4x4 s2 -> BN -> ReLU) + 1x1 conv."""

    def __init__(self, in_channels=1280, out_channels=133, deconv_filters=(256, 256)):
        super().__init__()
        layers = []
        c = in_channels
        for f in deconv_filters:
            layers += [
                nn.ConvTranspose2d(c, f, kernel_size=4, stride=2, padding=1, output_padding=0, bias=False),
                nn.BatchNorm2d(f),
                nn.ReLU(inplace=True),
            ]
            c = f
        self.deconv_layers = nn.Sequential(*layers)
        self.final_layer = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x):
        return self.final_layer(self.deconv_layers(x))


class ViTPoseTopDown(nn.Module):
    def __init__(self, num_keypoints: int = 133, **vit_kwargs):
        super().__init__()
        self.backbone = ViT(**vit_kwargs)
        self.keypoint_head = HeatmapHead(self.backbone.last_norm.normalized_shape[0], num_keypoints)

    def forward(self, x):
        return self.keypoint_head(self.backbone(x))


# --------------------------------------------------------------------------
# Top-down pipeline helpers (ported 1:1 from mmpose 0.x)
# --------------------------------------------------------------------------
# COCO-WholeBody flip pairs (from configs/_base_/datasets/coco_wholebody.py)
COCO_WHOLEBODY_FLIP_PAIRS = (
    [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16],
     [17, 20], [18, 21], [19, 22]]
    + [[23 + i, 39 - i] for i in range(8)]
    + [[40 + i, 49 - i] for i in range(5)]
    + [[54, 58], [55, 57], [59, 68], [60, 67], [61, 66], [62, 65], [63, 70], [64, 69],
       [71, 77], [72, 76], [73, 75], [78, 82], [79, 81], [83, 87], [84, 86], [88, 90]]
    + [[91 + i, 112 + i] for i in range(21)]
)


def _get_3rd_point(a, b):
    d = a - b
    return b + np.array([-d[1], d[0]], dtype=np.float32)


def get_affine_transform(center, scale, output_size, inv=False):
    """mmpose.core.post_processing.get_affine_transform with rot=0, shift=0."""
    scale_tmp = np.asarray(scale) * 200.0
    src_w = scale_tmp[0]
    dst_w, dst_h = output_size
    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + np.array([0.0, src_w * -0.5])
    src[2] = _get_3rd_point(src[0], src[1])
    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = np.array([dst_w * 0.5, dst_h * 0.5]) + np.array([0.0, dst_w * -0.5])
    dst[2] = _get_3rd_point(dst[0], dst[1])
    if inv:
        return cv2.getAffineTransform(np.float32(dst), np.float32(src))
    return cv2.getAffineTransform(np.float32(src), np.float32(dst))


def box_xyxy_to_cs(box_xyxy, image_size=(192, 256), padding=1.25):
    """mmpose _xyxy2xywh (+1 convention) followed by _box2cs."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    x, y, w, h = x1, y1, x2 - x1 + 1, y2 - y1 + 1
    aspect = image_size[0] / image_size[1]
    center = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float32)
    if w > aspect * h:
        h = w * 1.0 / aspect
    elif w < aspect * h:
        w = h * aspect
    scale = np.array([w / 200.0, h / 200.0], dtype=np.float32) * padding
    return center, scale


def decode_heatmaps(heatmaps: np.ndarray, centers: np.ndarray, scales: np.ndarray):
    """keypoints_from_heatmaps(post_process='default', use_udp=False)."""
    N, K, H, W = heatmaps.shape
    flat = heatmaps.reshape(N, K, -1)
    idx = np.argmax(flat, 2).reshape(N, K, 1)
    maxvals = np.amax(flat, 2).reshape(N, K, 1)
    preds = np.tile(idx, (1, 1, 2)).astype(np.float32)
    preds[:, :, 0] = preds[:, :, 0] % W
    preds[:, :, 1] = preds[:, :, 1] // W
    preds = np.where(np.tile(maxvals, (1, 1, 2)) > 0.0, preds, -1)

    # +/- 0.25 shift toward the higher neighbour (vectorised version of the mmpose loop)
    px = preds[..., 0].astype(np.int64)
    py = preds[..., 1].astype(np.int64)
    ok = (px > 1) & (px < W - 1) & (py > 1) & (py < H - 1)
    pxc = np.clip(px, 1, W - 2)
    pyc = np.clip(py, 1, H - 2)
    n_i, k_i = np.meshgrid(np.arange(N), np.arange(K), indexing="ij")
    dx = heatmaps[n_i, k_i, pyc, pxc + 1] - heatmaps[n_i, k_i, pyc, pxc - 1]
    dy = heatmaps[n_i, k_i, pyc + 1, pxc] - heatmaps[n_i, k_i, pyc - 1, pxc]
    shift = np.stack([np.sign(dx), np.sign(dy)], axis=-1) * 0.25
    preds = preds + np.where(ok[..., None], shift, 0.0).astype(np.float32)

    # transform_preds back to the image
    s = scales * 200.0
    out = np.empty_like(preds)
    out[..., 0] = preds[..., 0] * (s[:, 0:1] / W) + centers[:, 0:1] - s[:, 0:1] * 0.5
    out[..., 1] = preds[..., 1] * (s[:, 1:2] / H) + centers[:, 1:2] - s[:, 1:2] * 0.5
    return out, maxvals


# --------------------------------------------------------------------------
# Public wrapper (same interface HaMeR's demo / inference scripts use)
# --------------------------------------------------------------------------
class ViTPoseModel(object):
    MODEL_DICT = {
        "ViTPose+-G (multi-task train, COCO)": {
            "model": None,  # resolved at init (see _default_ckpt)
            "image_size": (192, 256),  # (w, h)
            "num_keypoints": 133,
        },
    }
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, device: str | torch.device, ckpt_path: str | None = None, fp16: bool = False,
                 flip_test: bool = True, batch_size: int = 16):
        self.device = torch.device(device)
        self.model_name = "ViTPose+-G (multi-task train, COCO)"
        self.ckpt_path = ckpt_path or self.MODEL_DICT[self.model_name]["model"] or _default_ckpt()
        self.flip_test = flip_test
        self.batch_size = batch_size
        self.dtype = torch.float16 if (fp16 and self.device.type == "cuda") else torch.float32
        self.image_size = self.MODEL_DICT[self.model_name]["image_size"]
        self.flip_pairs = COCO_WHOLEBODY_FLIP_PAIRS
        self.model = self._load_model(self.model_name)

    def _load_model(self, name: str) -> nn.Module:
        cfg = self.MODEL_DICT[name]
        w, h = cfg["image_size"]
        if not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(f"ViTPose checkpoint not found: {self.ckpt_path} (set VITPOSE_CKPT)")
        # Low-memory load: the checkpoint is memory-mapped and the model is created
        # empty directly on the target device in the target dtype, so the weights are
        # copied once (file -> device). Loading the whole file and building the model
        # on the CPU first held ~6 GB of host RAM, enough to OOM a 16 GB Jetson.
        ckpt = load_checkpoint(self.ckpt_path, weights_only=True)
        sd = ckpt.get("state_dict", ckpt)
        # The ViTPose+ checkpoint also carries MoE expert weights (mlp.experts.*);
        # the wholebody ViT config (and mmpose's non-strict load) ignores them.
        sd = {k: v for k, v in sd.items() if ".mlp.experts." not in k}
        with torch.device("meta"):
            model = ViTPoseTopDown(num_keypoints=cfg["num_keypoints"], img_size=(h, w))
        # .to(dtype) only casts floating-point tensors, as before (BN num_batches_tracked stays int)
        model = model.to(self.dtype).to_empty(device=self.device)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # Every parameter and buffer must come from the checkpoint: to_empty leaves them uninitialised
        if missing or unexpected:
            raise RuntimeError(f"ViTPose checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        del ckpt, sd
        release_host_memory()
        return model.eval()

    def set_model(self, name: str) -> None:
        if name != self.model_name:
            self.model_name = name
            self.model = self._load_model(name)

    @torch.no_grad()
    def _heatmaps(self, crops: torch.Tensor) -> np.ndarray:
        out = []
        for i in range(0, crops.shape[0], self.batch_size):
            x = crops[i:i + self.batch_size]
            hm = self.model(x).float()
            if self.flip_test:
                hm_f = self.model(x.flip(3)).float()
                perm = list(range(hm_f.shape[1]))
                for a, b in self.flip_pairs:
                    perm[a], perm[b] = b, a
                hm_f = hm_f[:, perm].flip(3)
                hm_f[..., 1:] = hm_f[..., :-1].clone()  # shift_heatmap=True
                hm = (hm + hm_f) * 0.5
            out.append(hm.cpu().numpy())
        return np.concatenate(out, axis=0)

    def predict_pose(
        self,
        image: np.ndarray,
        det_results: list[np.ndarray],
        box_score_threshold: float = 0.5,
    ) -> list[dict[str, np.ndarray]]:
        """image: HxWx3 uint8; det_results: [ (N,5) array of x1,y1,x2,y2,score ].

        Channel handling matches the original mmpose wrapper exactly: it did
        ``image[:, :, ::-1]`` and mmpose's LoadImageFromFile then converted
        "BGR->RGB" again, so the network saw the array in the order it was
        passed in.  We feed it unchanged.
        """
        bboxes = np.asarray(det_results[0], dtype=np.float32).reshape(-1, 5)
        bboxes = bboxes[bboxes[:, 4] > box_score_threshold]
        if len(bboxes) == 0:
            return []

        w_in, h_in = self.image_size
        centers, scales, crops = [], [], []
        for b in bboxes:
            c, s = box_xyxy_to_cs(b, self.image_size)
            trans = get_affine_transform(c, s, (w_in, h_in))
            crops.append(cv2.warpAffine(image, trans, (w_in, h_in), flags=cv2.INTER_LINEAR))
            centers.append(c)
            scales.append(s)
        crops = (np.stack(crops).astype(np.float32) / 255.0 - self.MEAN) / self.STD
        x = torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous().to(self.device, self.dtype)

        heatmaps = self._heatmaps(x)
        preds, maxvals = decode_heatmaps(heatmaps, np.stack(centers), np.stack(scales))

        results = []
        for b, p, m in zip(bboxes, preds, maxvals):
            kp = np.concatenate([p, m], axis=1).astype(np.float32)
            results.append({"bbox": b.copy(), "keypoints": kp})
        return results

    def predict_pose_and_visualize(self, image, det_results, box_score_threshold, kpt_score_threshold,
                                   vis_dot_radius, vis_line_thickness):
        out = self.predict_pose(image, det_results, box_score_threshold)
        vis = self.visualize_pose_results(image, out, kpt_score_threshold, vis_dot_radius, vis_line_thickness)
        return out, vis

    def visualize_pose_results(self, image, pose_results, kpt_score_threshold: float = 0.3,
                               vis_dot_radius: int = 4, vis_line_thickness: int = 1) -> np.ndarray:
        """Simple keypoint overlay (no mmcv). Returns a copy of ``image``."""
        vis = np.ascontiguousarray(image.copy())
        for res in pose_results:
            x1, y1, x2, y2 = [int(v) for v in res["bbox"][:4]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), vis_line_thickness)
            for i, (x, y, s) in enumerate(res["keypoints"]):
                if s > kpt_score_threshold:
                    color = (255, 128, 0) if 91 <= i < 112 else (0, 128, 255) if i >= 112 else (0, 255, 0)
                    cv2.circle(vis, (int(x), int(y)), vis_dot_radius, color, -1)
        return vis
