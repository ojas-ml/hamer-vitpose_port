from pathlib import Path
import time
import torch
import argparse
import os
import cv2
import numpy as np
from tqdm import tqdm

from hamer.utils import recursive_to
from hamer.datasets.vitdet_dataset import ViTDetDataset

# WildHands is optional: imported lazily in main() only when --wildhands_ckpt is given.
WildHandsDataset = None

# mmcv/mmpose-free ViTPose (pure PyTorch port, see vitpose_model.py)
from vitpose_model import ViTPoseModel, limit_malloc_caching, load_checkpoint, release_host_memory

# detectron2 imports
import detectron2.data.transforms as T
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import CfgNode, instantiate
from detectron2.data import MetadataCatalog
from detectron2.modeling import build_model
from omegaconf import OmegaConf

VIDEO_EXTS = {".mp4"}

# YOLO hand masks are stored bit-packed to keep RAM and .pt size ~8x smaller.
# Layout of payload["yolo_masks_packed"]: uint8 [N, 2, H, ceil(W / 8)], packed with
# np.packbits along axis YOLO_MASK_PACK_AXIS (= 3, the width axis of [N, 2, H, W]),
# bitorder YOLO_MASK_PACK_BITORDER. The exact original mask is recovered by unpack_yolo_masks().
YOLO_MASK_PACK_AXIS = 3
YOLO_MASK_PACK_BITORDER = "big"


def pack_frame_masks(masks: np.ndarray) -> np.ndarray:
    """bool [2, H, W] -> uint8 [2, H, ceil(W/8)], packed along the width axis."""
    return np.packbits(masks, axis=-1, bitorder=YOLO_MASK_PACK_BITORDER)


def unpack_yolo_masks(payload: dict) -> torch.Tensor:
    """Recover the exact bool hand masks [N, 2, H, W] from a saved payload."""
    packed = payload["yolo_masks_packed"]
    packed = packed.numpy() if isinstance(packed, torch.Tensor) else np.asarray(packed)
    h, w = (int(v) for v in payload["frame_hw"])
    masks = np.unpackbits(
        packed,
        axis=int(payload["yolo_masks_pack_axis"]),
        count=w,
        bitorder=payload["yolo_masks_pack_bitorder"],
    ).astype(bool)
    assert masks.shape[-2:] == (h, w), (masks.shape, (h, w))
    return torch.from_numpy(masks)


def _rotate_2d(pt_2d, rot_rad):
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    return np.array([pt_2d[0] * cs - pt_2d[1] * sn, pt_2d[0] * sn + pt_2d[1] * cs], dtype=np.float32)


def _gen_trans_from_patch_cv(c_x, c_y, src_width, src_height, dst_width, dst_height, scale, rot, inv=False):
    """Same as wildhands.common.data_utils.gen_trans_from_patch_cv (vendored to drop the dependency)."""
    src_w, src_h = src_width * scale, src_height * scale
    src_center = np.array([c_x, c_y], dtype=np.float32)
    rot_rad = np.pi * rot / 180
    src_downdir = _rotate_2d(np.array([0, src_h * 0.5], dtype=np.float32), rot_rad)
    src_rightdir = _rotate_2d(np.array([src_w * 0.5, 0], dtype=np.float32), rot_rad)
    dst_center = np.array([dst_width * 0.5, dst_height * 0.5], dtype=np.float32)
    dst_downdir = np.array([0, dst_height * 0.5], dtype=np.float32)
    dst_rightdir = np.array([dst_width * 0.5, 0], dtype=np.float32)
    src = np.stack([src_center, src_center + src_downdir, src_center + src_rightdir]).astype(np.float32)
    dst = np.stack([dst_center, dst_center + dst_downdir, dst_center + dst_rightdir]).astype(np.float32)
    trans = cv2.getAffineTransform(dst, src) if inv else cv2.getAffineTransform(src, dst)
    return trans.astype(np.float32)


def generate_patch_image_clean(cvimg, bbox, scale, rot, out_shape, interpl_strategy):
    """Same as wildhands.common.data_utils.generate_patch_image_clean."""
    bb_c_x, bb_c_y, bb_width, bb_height = (float(v) for v in bbox[:4])
    trans = _gen_trans_from_patch_cv(bb_c_x, bb_c_y, bb_width, bb_height, out_shape[1], out_shape[0], scale, rot)
    img_patch = cv2.warpAffine(cvimg, trans, (int(out_shape[1]), int(out_shape[0])), flags=interpl_strategy)
    inv_trans = _gen_trans_from_patch_cv(bb_c_x, bb_c_y, bb_width, bb_height, out_shape[1], out_shape[0], scale, rot, inv=True)
    return img_patch.astype(np.float32), trans, inv_trans


def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length=5000.0):
    """Same as hamer.utils.renderer.cam_crop_to_full (inlined: renderer.py imports pyrender/EGL)."""
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2.0, img_h / 2.0
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / bs
    tx = (2 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2 * (cy - h_2) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


class DefaultPredictor_Lazy:
    """Predictor supporting GPU (.cuda()) or CPU based on target device."""

    def __init__(self, cfg, device: torch.device):
        self.device = device
        if isinstance(cfg, CfgNode):
            self.cfg = cfg.clone()
            self.model = build_model(self.cfg)
            test_dataset = cfg.DATASETS.TEST[0] if len(cfg.DATASETS.TEST) else None

            checkpointer = DetectionCheckpointer(self.model)
            checkpointer.load(cfg.MODEL.WEIGHTS)

            self.aug = T.ResizeShortestEdge(
                [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST], cfg.INPUT.MAX_SIZE_TEST
            )
            self.input_format = cfg.INPUT.FORMAT
        else:  # new LazyConfig
            self.cfg = cfg
            self.model = instantiate(cfg.model)
            test_dataset = OmegaConf.select(cfg, "dataloader.test.dataset.names", default=None)
            if isinstance(test_dataset, (list, tuple)):
                test_dataset = test_dataset[0]

            checkpointer = DetectionCheckpointer(self.model)
            checkpointer.load(OmegaConf.select(cfg, "train.init_checkpoint", default=""))

            mapper = instantiate(cfg.dataloader.test.mapper)
            self.aug = mapper.augmentations
            self.input_format = mapper.image_format

        self.model.to(self.device)
        self.model.eval()
        if test_dataset:
            self.metadata = MetadataCatalog.get(test_dataset)
        assert self.input_format in ["RGB", "BGR"], self.input_format

    def __call__(self, original_image):
        with torch.no_grad():
            if self.input_format == "RGB":
                original_image = original_image[:, :, ::-1]
            height, width = original_image.shape[:2]
            image = self.aug(T.AugInput(original_image)).apply_image(original_image)
            image = torch.as_tensor(image.astype("float32").transpose(2, 0, 1)).to(self.device)
            inputs = {"image": image, "height": height, "width": width}
            predictions = self.model([inputs])[0]
            return predictions


def to_rot_matrix_3x3(rot_data: np.ndarray) -> np.ndarray:
    arr = np.squeeze(np.asarray(rot_data, dtype=np.float32))
    if arr.shape == (3, 3):
        return arr
    if arr.shape == (3,):
        rot_mat, _ = cv2.Rodrigues(arr.astype(np.float64))
        return rot_mat.astype(np.float32)
    raise ValueError(f"Unsupported rotation shape: {rot_data.shape}")


def patch_kp2d_to_full_image(
    kp2d_norm: np.ndarray,
    box_center: np.ndarray,
    box_size: float,
    patch_res: int,
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    input_res = max(orig_h, orig_w)
    scale = patch_res / float(input_res)
    pad_x = (input_res - orig_w) / 2.0
    pad_y = (input_res - orig_h) / 2.0

    kp_patch = (kp2d_norm + 0.5) * float(box_size) + (
        box_center[None, :] - 0.5 * float(box_size)
    )
    kp_orig = np.empty_like(kp_patch, dtype=np.float32)
    kp_orig[:, 0] = kp_patch[:, 0] / scale - pad_x
    kp_orig[:, 1] = kp_patch[:, 1] / scale - pad_y
    return kp_orig


def find_videos(video_dir: Path) -> list[Path]:
    return sorted(
        p for p in video_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def resolve_hand_slot(cls_id: int, names_map, left_label: str, right_label: str):
    """Map YOLO class ID/name to hand slot 0 ('left'), 1 ('right'), or None."""
    if isinstance(names_map, dict):
        label = str(names_map.get(cls_id, "")).strip().lower()
    elif isinstance(names_map, (list, tuple)) and 0 <= cls_id < len(names_map):
        label = str(names_map[cls_id]).strip().lower()
    else:
        label = ""

    left_norm = left_label.strip().lower()
    right_norm = right_label.strip().lower()

    if label == left_norm:
        return 0
    if label == right_norm:
        return 1
    if "left" in label and "right" not in label:
        return 0
    if "right" in label and "left" not in label:
        return 1
    return None


def extract_yolo_hand_masks(
    yolo_model,
    frame_bgr: np.ndarray,
    f_present: np.ndarray,
    orig_h: int,
    orig_w: int,
    device: torch.device,
    left_label: str,
    right_label: str,
    conf_thresh: float,
) -> np.ndarray:
    """
    Return full binary hand masks of shape [2, orig_h, orig_w] (bool).
    Only populates slots where f_present[slot] is True and YOLO predicts that hand.
    """
    out_masks = np.zeros((2, orig_h, orig_w), dtype=bool)
    if yolo_model is None or not bool(f_present.any()):
        return out_masks

    yolo_device = 0 if device.type == "cuda" else "cpu"
    with torch.no_grad():
        results = yolo_model.predict(
            source=frame_bgr,
            conf=conf_thresh,
            device=yolo_device,
            verbose=False,
            retina_masks=True,  # masks at original frame size with letterbox padding removed
        )

    if not results:
        return out_masks

    res = results[0]
    if res.masks is None or res.masks.data is None or res.boxes is None or res.boxes.cls is None:
        return out_masks

    masks_tensor = res.masks.data  # [N, mh, mw]
    cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
    names_map = res.names if getattr(res, "names", None) is not None else getattr(yolo_model, "names", {})

    for idx, cls_id in enumerate(cls_ids):
        if idx >= masks_tensor.shape[0]:
            break
        slot = resolve_hand_slot(int(cls_id), names_map, left_label, right_label)
        if slot is None or not bool(f_present[slot]):
            continue

        m = masks_tensor[idx]
        if m.shape[-2] != orig_h or m.shape[-1] != orig_w:
            m_resized = torch.nn.functional.interpolate(
                m.unsqueeze(0).unsqueeze(0).float(),
                size=(orig_h, orig_w),
                mode="nearest",
            ).squeeze(0).squeeze(0)
            m_bool = (m_resized > 0.5).detach().cpu().numpy()
        else:
            m_bool = (m > 0.5).detach().cpu().numpy()

        out_masks[slot] |= m_bool

    return out_masks


def run_on_video(
    video_path: Path,
    out_pt_path: Path,
    args,
    device: torch.device,
    model,
    model_cfg,
    cfg,
    detector,
    cpm,
    yolo_model=None,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, args.skip_frames + 1)
    expected_processed = ((total_frames + step - 1) // step) if total_frames > 0 else None

    frame_indices = []
    hand_present_list = []
    joints_3d_list = []
    glob_rot_list = []
    joints_2d_img_list = []
    cam_trans_list = []
    yolo_masks_list = []

    frame_idx = 0
    left_hits = 0
    right_hits = 0
    video_start_t = time.perf_counter()
    pbar = tqdm(
        total=expected_processed,
        desc=f"Frame ({video_path.name})",
        unit="proc_frame",
        leave=False,
        dynamic_ncols=True,
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_frame_idx = frame_idx
            if args.max_frames is not None and len(frame_indices) >= args.max_frames:
                break

            # Skip frames according to --skip_frames
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            f_present = np.zeros((2,), dtype=bool)
            f_joints_3d = np.zeros((2, 21, 3), dtype=np.float32)
            f_glob_rot = np.zeros((2, 3, 3), dtype=np.float32)
            f_joints_2d_img = np.zeros((2, 21, 2), dtype=np.float32)
            f_cam_trans = np.zeros((2, 3), dtype=np.float32)

            # Square images are convenient since different models have different input sizes
            cv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h_cur, w_cur = cv_img.shape[:2]
            if orig_w <= 0 or orig_h <= 0:
                orig_w, orig_h = w_cur, h_cur

            input_res = max(cv_img.shape[:2])
            image = generate_patch_image_clean(
                cv_img,
                [cv_img.shape[1] / 2, cv_img.shape[0] / 2, input_res, input_res],
                1.0,
                0.0,
                [args.render_res, args.render_res],
                cv2.INTER_CUBIC,
            )[0]
            img = image.clip(0, 255)
            img_cv2 = img.astype(np.uint8)[..., ::-1]

            intrx = None
            if args.wildhands_ckpt is not None:
                px, py = args.principal
                if px == -1 and py == -1:
                    px = cv_img.shape[1] / 2
                    py = cv_img.shape[0] / 2
                intrx = np.array([[args.focal_length, 0, px], [0, args.focal_length, py], [0, 0, 1]])

                scale = args.render_res / input_res
                px = px - (cv_img.shape[1] - input_res) / 2
                py = py - (cv_img.shape[0] - input_res) / 2
                intrx[0, 2] = px * scale
                intrx[1, 2] = py * scale
                intrx[0, 0] *= scale
                intrx[1, 1] *= scale

            # Detect humans in image
            det_out = detector(img_cv2)
            img = img_cv2.copy()[:, :, ::-1]

            det_instances = det_out["instances"]
            valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
            pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
            pred_scores = det_instances.scores[valid_idx].cpu().numpy()

            if len(pred_bboxes) > 0:
                vitposes_out = cpm.predict_pose(
                    img_cv2,
                    [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
                )

                bboxes = []
                is_right = []

                # Use hands based on hand keypoint detections
                for vitposes in vitposes_out:
                    left_hand_keyp = vitposes["keypoints"][-42:-21]
                    right_hand_keyp = vitposes["keypoints"][-21:]

                    keyp = left_hand_keyp
                    valid = keyp[:, 2] > 0.5
                    if sum(valid) > 3:
                        bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(), keyp[valid, 0].max(), keyp[valid, 1].max()]
                        bboxes.append(bbox)
                        is_right.append(0)
                    keyp = right_hand_keyp
                    valid = keyp[:, 2] > 0.5
                    if sum(valid) > 3:
                        bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(), keyp[valid, 0].max(), keyp[valid, 1].max()]
                        bboxes.append(bbox)
                        is_right.append(1)

                if len(bboxes) > 0:
                    boxes = np.stack(bboxes)
                    right = np.stack(is_right)

                    scaled_focal_length = args.focal_length * args.render_res / input_res
                    if args.hamer_ckpt is not None:
                        dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=2.0)
                        dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
                    elif args.wildhands_ckpt is not None:
                        dataset = WildHandsDataset(cfg, img, boxes, right, focal_length=scaled_focal_length, rescale_factor=1.75, intrx=intrx)
                        dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

                    for batch in dataloader:
                        batch = recursive_to(batch, device)
                        with torch.no_grad():
                            out = model(batch)

                        if args.hamer_ckpt is not None:
                            batch_right = batch["right"]
                            multiplier = (2 * batch_right - 1)
                            pred_cam = out["pred_cam"].clone()
                            pred_cam[:, 1] = multiplier * pred_cam[:, 1]
                            box_center = batch["box_center"].float()
                            box_size = batch["box_size"].float()
                            img_size = batch["img_size"].float()
                            pred_cam_t_full = cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_focal_length).detach().cpu().numpy()

                            kp3d_all = out["pred_keypoints_3d"].detach().cpu().numpy()
                            kp2d_all = out["pred_keypoints_2d"].detach().cpu().numpy()
                            glob_rot_all = out["pred_mano_params"]["global_orient"].detach().cpu().numpy()
                            batch_right_np = batch_right.detach().cpu().numpy()
                            box_center_np = box_center.detach().cpu().numpy()
                            box_size_np = box_size.detach().cpu().numpy()

                            for n in range(len(batch_right_np)):
                                slot = 1 if int(batch_right_np[n]) == 1 else 0
                                sign_x = 1.0 if slot == 1 else -1.0

                                kp3d = kp3d_all[n].astype(np.float32).copy()
                                kp3d[:, 0] *= sign_x
                                # Left hands are predicted on a horizontally flipped crop: mirror the
                                # normalized crop x back (about the box center), like kp3d above.
                                kp2d = kp2d_all[n].astype(np.float32).copy()
                                kp2d[:, 0] *= sign_x

                                f_present[slot] = True
                                f_joints_3d[slot] = kp3d
                                f_glob_rot[slot] = to_rot_matrix_3x3(glob_rot_all[n])
                                f_joints_2d_img[slot] = patch_kp2d_to_full_image(
                                    kp2d,
                                    box_center_np[n],
                                    float(box_size_np[n]),
                                    args.render_res,
                                    orig_w,
                                    orig_h,
                                )
                                f_cam_trans[slot] = pred_cam_t_full[n].astype(np.float32)

                        elif args.wildhands_ckpt is not None:
                            batch_right = batch[1]["right"].detach().cpu().numpy()
                            pred_cam_t_full_r_wh = out["pred.cam_t.r"].detach().cpu().numpy()
                            pred_cam_t_full_l_wh = out["pred.cam_t.l"].detach().cpu().numpy()

                            for n in range(len(batch_right)):
                                slot = 1 if int(batch_right[n]) == 1 else 0
                                f_present[slot] = True
                                f_cam_trans[slot] = (
                                    pred_cam_t_full_r_wh[n] if slot == 1 else pred_cam_t_full_l_wh[n]
                                ).astype(np.float32)

                                if slot == 1 and "pred.keypoints_3d.r" in out:
                                    f_joints_3d[slot] = out["pred.keypoints_3d.r"][n].detach().cpu().numpy().astype(np.float32)
                                elif slot == 0 and "pred.keypoints_3d.l" in out:
                                    f_joints_3d[slot] = out["pred.keypoints_3d.l"][n].detach().cpu().numpy().astype(np.float32)

                                if slot == 1 and "pred.global_orient.r" in out:
                                    f_glob_rot[slot] = to_rot_matrix_3x3(out["pred.global_orient.r"][n].detach().cpu().numpy())
                                elif slot == 0 and "pred.global_orient.l" in out:
                                    f_glob_rot[slot] = to_rot_matrix_3x3(out["pred.global_orient.l"][n].detach().cpu().numpy())

                                if slot == 1 and "pred.keypoints_2d.r" in out:
                                    f_joints_2d_img[slot] = out["pred.keypoints_2d.r"][n].detach().cpu().numpy().astype(np.float32)[..., :2]
                                elif slot == 0 and "pred.keypoints_2d.l" in out:
                                    f_joints_2d_img[slot] = out["pred.keypoints_2d.l"][n].detach().cpu().numpy().astype(np.float32)[..., :2]

            f_yolo_masks = extract_yolo_hand_masks(
                yolo_model=yolo_model,
                frame_bgr=frame,
                f_present=f_present,
                orig_h=orig_h,
                orig_w=orig_w,
                device=device,
                left_label=args.yolo_left_label,
                right_label=args.yolo_right_label,
                conf_thresh=args.yolo_conf,
            )

            frame_indices.append(current_frame_idx)
            hand_present_list.append(f_present)
            joints_3d_list.append(f_joints_3d)
            glob_rot_list.append(f_glob_rot)
            joints_2d_img_list.append(f_joints_2d_img)
            cam_trans_list.append(f_cam_trans)
            yolo_masks_list.append(pack_frame_masks(f_yolo_masks))
            del f_yolo_masks

            if f_present[0]:
                left_hits += 1
            if f_present[1]:
                right_hits += 1

            proc_done = len(frame_indices)
            elapsed_s = time.perf_counter() - video_start_t
            fps_cur = proc_done / elapsed_s if elapsed_s > 0 else 0.0
            postfix = {
                "fps": f"{fps_cur:.2f}",
                "L": left_hits,
                "R": right_hits,
            }
            if expected_processed is not None and fps_cur > 0:
                rem_frames = max(0, expected_processed - proc_done)
                postfix["eta"] = f"{rem_frames / fps_cur:.1f}s"
            pbar.set_postfix(postfix, refresh=False)
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()

    if len(frame_indices) > 0:
        payload = {
            "hand_order": ["left", "right"],
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
            "hand_present": torch.from_numpy(np.stack(hand_present_list, axis=0)).bool(),
            "joints_3d": torch.from_numpy(np.stack(joints_3d_list, axis=0)).float(),
            "glob_rot": torch.from_numpy(np.stack(glob_rot_list, axis=0)).float(),
            "joints_2d_img": torch.from_numpy(np.stack(joints_2d_img_list, axis=0)).float(),
            "cam_trans": torch.from_numpy(np.stack(cam_trans_list, axis=0)).float(),
            "yolo_masks_packed": torch.from_numpy(np.stack(yolo_masks_list, axis=0)),
        }
    else:
        payload = {
            "hand_order": ["left", "right"],
            "frame_indices": torch.empty((0,), dtype=torch.long),
            "hand_present": torch.empty((0, 2), dtype=torch.bool),
            "joints_3d": torch.empty((0, 2, 21, 3), dtype=torch.float32),
            "glob_rot": torch.empty((0, 2, 3, 3), dtype=torch.float32),
            "joints_2d_img": torch.empty((0, 2, 21, 2), dtype=torch.float32),
            "cam_trans": torch.empty((0, 2, 3), dtype=torch.float32),
            "yolo_masks_packed": torch.empty((0, 2, max(orig_h, 0), (max(orig_w, 0) + 7) // 8), dtype=torch.uint8),
        }
    payload["frame_hw"] = torch.tensor([orig_h, orig_w], dtype=torch.long)  # original (height, width)
    payload["yolo_masks_pack_axis"] = YOLO_MASK_PACK_AXIS
    payload["yolo_masks_pack_bitorder"] = YOLO_MASK_PACK_BITORDER
    del yolo_masks_list

    # Write to a temp name and rename, so a finished .pt is never partial (the uploader skips *.tmp).
    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_pt_path.with_name(out_pt_path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_pt_path)

    total_elapsed = time.perf_counter() - video_start_t
    proc_count = len(frame_indices)
    avg_fps = proc_count / total_elapsed if total_elapsed > 0 else 0.0
    tqdm.write(
        f"[DONE] {video_path.name} -> {out_pt_path.name} | "
        f"processed={proc_count} frames in {total_elapsed:.1f}s ({avg_fps:.2f} proc_fps) | "
        f"left={left_hits}, right={right_hits}"
    )


def main():
    parser = argparse.ArgumentParser(description="HaMeR / WildHands + YOLO26-seg batch .pt export (GPU)")
    parser.add_argument("--hamer_ckpt", type=str, default=None, help="Path to pretrained model checkpoint")
    parser.add_argument("--wildhands_ckpt", type=str, default=None, help="Path to pretrained WildHands model checkpoint")
    parser.add_argument("--yolo_ckpt", type=str, default=None, help="Path to Ultralytics YOLO segmentation checkpoint (e.g., yolo26m-seg.pt)")
    parser.add_argument("--yolo_left_label", type=str, default="left_hand", help="Class name in YOLO model for left hand")
    parser.add_argument("--yolo_right_label", type=str, default="right_hand", help="Class name in YOLO model for right hand")
    parser.add_argument("--yolo_conf", type=float, default=0.25, help="Confidence threshold for YOLO segmentation predictions")
    parser.add_argument("--video_dir", type=str, required=True, help="Path to input video directory")
    parser.add_argument("--out_dir", type=str, default="out_demo_pt", help="Directory to save per-video .pt files")
    parser.add_argument("--skip_frames", type=int, default=0, help="Number of frames to skip between processed frames (0 = process every frame)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for hand inference dataloader")
    parser.add_argument("--body_detector", type=str, default="regnety", choices=["vitdet", "regnety"], help="Using regnety improves runtime and reduces memory")
    parser.add_argument("--render_res", type=int, default=840, help="Square patch resolution")
    parser.add_argument("--focal_length", type=float, default=1000, help="Camera focal length corresponding to the input image")
    parser.add_argument("--vitpose_ckpt", type=str, default=None, help="ViTPose+-H wholebody.pth (default: $VITPOSE_CKPT, else $CACHE_DIR_HAMER/vitpose_ckpts/vitpose+_huge/wholebody.pth, else ./_DATA/...)")
    parser.add_argument("--vitpose_fp16", action="store_true", help="Run ViTPose in fp16 (faster, less memory). Off by default: fp16 shifts low-confidence keypoints (up to ~17px on hands in tests); fp32 matches the original mmpose ViTPose exactly")
    parser.add_argument("--vitpose_device", type=str, default=None, help="Device for ViTPose (default: same as HaMeR). e.g. cpu to save GPU memory")
    parser.add_argument("--max_frames", type=int, default=None, help="Debug: stop each video after this many processed frames")
    parser.add_argument("--skip_list", type=str, default=None, help="Text file of .pt paths (relative to out_dir) already done; those videos are skipped")
    parser.add_argument("--principal", nargs="+", type=float, default=[-1, -1], help="Camera principal point corresponding to the input image")
    args = parser.parse_args()

    # Before any model is loaded: return freed weight buffers to the OS (shared CPU/GPU RAM on Jetson)
    limit_malloc_caching()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    yolo_model = None
    if args.yolo_ckpt is not None:
        from ultralytics import YOLO
        # Use task='segment' for TorchScript models or when auto-detection fails
        if args.yolo_ckpt.endswith('.torchscript') or args.yolo_ckpt.endswith('.pt'):
            yolo_model = YOLO(args.yolo_ckpt, task='segment')
        else:
            yolo_model = YOLO(args.yolo_ckpt)

    model_cfg = None
    cfg = None

    if args.hamer_ckpt is not None:
        assert args.wildhands_ckpt is None, "Cannot use both HaMeR and WildHands models together"
        from hamer.configs import get_config
        from hamer.models.hamer import HAMER

        model_cfg_path = str(Path(args.hamer_ckpt).parent.parent / "model_config.yaml")
        model_cfg = get_config(model_cfg_path, update_cachedir=True)

        model_cfg.defrost()
        model_cfg.MANO.DATA_DIR = os.environ["HAMER_MANO_DIR"]
        model_cfg.MANO.MODEL_PATH = model_cfg.MANO.DATA_DIR
        model_cfg.MANO.MEAN_PARAMS = os.path.join(model_cfg.MANO.DATA_DIR, "mano_mean_params.npz")
        # Same as hamer.models.load_hamer: the backbone init weights are a training-only file;
        # every weight comes from hamer.ckpt below.
        if "PRETRAINED_WEIGHTS" in model_cfg.MODEL.BACKBONE:
            model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        model_cfg.freeze()

        # weights_only=False: torch>=2.6 defaults to True, which rejects Lightning checkpoints.
        # Memory-mapped, and dropped once copied into the model: keeping the 2.5 GB dict
        # alive for the whole run wasted RAM that the GPU shares on Jetson.
        ckpt = load_checkpoint(args.hamer_ckpt, weights_only=False)
        model = HAMER(model_cfg, init_renderer=False)  # no pyrender/EGL needed for .pt export
        model.load_state_dict(ckpt["state_dict"], strict=False)
        del ckpt
        model = model.to(device)
        model.eval()
        release_host_memory()

    elif args.wildhands_ckpt is not None:
        global WildHandsDataset
        from wildhands.configs.parser import construct_args
        from wildhands.models.wrapper import WildHandsWrapper as Wrapper
        from wildhands.datasets.dataset import WildHandsDataset

        cfg = construct_args()
        model = Wrapper(cfg)
        ckpt = torch.load(args.wildhands_ckpt, map_location="cpu", weights_only=False)
        ckpt_params = {}
        redundant_keys = ["head_o", "arti_head", "grasp_classifier"]
        for k, v in ckpt["state_dict"].items():
            if not any([rk in k for rk in redundant_keys]):
                ckpt_params[k] = v
        model.load_state_dict(ckpt_params)
        model = model.to(device)
        model.eval()

    else:
        raise ValueError("Please provide either HaMeR or WildHands checkpoint")

    if args.body_detector == "vitdet":
        from detectron2.config import LazyConfig
        import hamer

        cfg_path = Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
        detectron2_cfg = LazyConfig.load(str(cfg_path))
        detectron2_cfg.train.init_checkpoint = (
            "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
        )
        for i in range(3):
            detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
        detector = DefaultPredictor_Lazy(detectron2_cfg, device)
    elif args.body_detector == "regnety":
        from detectron2 import model_zoo

        detectron2_cfg = model_zoo.get_config(
            "new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py", trained=True
        )
        detectron2_cfg.model.roi_heads.box_predictor.test_score_thresh = 0.5
        detectron2_cfg.model.roi_heads.box_predictor.test_nms_thresh = 0.4
        detector = DefaultPredictor_Lazy(detectron2_cfg, device)

    cpm = ViTPoseModel(args.vitpose_device or device, ckpt_path=args.vitpose_ckpt, fp16=args.vitpose_fp16)

    video_dir = Path(args.video_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = find_videos(video_dir)
    if not videos:
        print(f"No videos found under: {video_dir}")
        return

    done = set()
    if args.skip_list and os.path.isfile(args.skip_list):
        with open(args.skip_list) as f:
            done = {line.strip() for line in f if line.strip()}
    todo = []
    for video_path in videos:
        rel_pt = video_path.relative_to(video_dir).with_suffix(".pt")
        if rel_pt.as_posix() in done or (out_dir / rel_pt).is_file():
            print(f"[SKIP] {rel_pt.as_posix()} already processed")
        else:
            todo.append(video_path)
    print(f"{len(todo)} of {len(videos)} videos to process")

    video_pbar = tqdm(todo, desc="Videos", unit="video", dynamic_ncols=True)
    for video_path in video_pbar:
        video_pbar.set_postfix({"current": video_path.name}, refresh=False)
        rel_path = video_path.relative_to(video_dir)
        out_pt_path = (out_dir / rel_path).with_suffix(".pt")
        run_on_video(
            video_path=video_path,
            out_pt_path=out_pt_path,
            args=args,
            device=device,
            model=model,
            model_cfg=model_cfg,
            cfg=cfg,
            detector=detector,
            cpm=cpm,
            yolo_model=yolo_model,
        )


if __name__ == "__main__":
    main()