"""Render a verification video from a hamer_yolo_video_inference_time.py .pt output.

Draws, per processed frame: YOLO hand masks (left = blue, right = red tint) and the
HaMeR 2D hand joints with MANO skeleton.  Also prints a short sanity summary.

    python tools/visualize_pt.py --video in.mp4 --pt out.pt --out vis.mp4
"""
import argparse

import cv2
import numpy as np
import torch

# MANO / OpenPose 21-joint hand skeleton
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
              (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
COLORS = {0: (255, 120, 0), 1: (0, 60, 255)}  # BGR: left blue, right red


def unpack_masks(payload):
    h, w = (int(v) for v in payload["frame_hw"])
    packed = payload["yolo_masks_packed"].numpy()
    return np.unpackbits(packed, axis=int(payload["yolo_masks_pack_axis"]), count=w,
                         bitorder=payload["yolo_masks_pack_bitorder"]).astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--pt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    p = torch.load(args.pt, map_location="cpu", weights_only=False)
    fidx = p["frame_indices"].numpy()
    present = p["hand_present"].numpy()
    j2d = p["joints_2d_img"].numpy()
    masks = unpack_masks(p)
    h, w = (int(v) for v in p["frame_hw"])
    print(f"frames={len(fidx)} frame_hw=({h},{w}) left={present[:, 0].sum()} right={present[:, 1].sum()} "
          f"mask_px_mean={masks.reshape(len(fidx), 2, -1).sum(-1).mean(0)}")

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    lookup = {int(f): i for i, f in enumerate(fidx)}
    in_bounds, total = 0, 0
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i = lookup.get(fi)
        fi += 1
        if i is None:
            continue
        vis = frame.copy()
        for slot in (0, 1):
            if masks[i, slot].any():
                tint = np.zeros_like(vis)
                tint[:] = COLORS[slot]
                vis[masks[i, slot]] = (0.5 * vis[masks[i, slot]] + 0.5 * tint[masks[i, slot]]).astype(np.uint8)
            if present[i, slot]:
                pts = j2d[i, slot]
                total += len(pts)
                in_bounds += int(((pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)).sum())
                for a, b in HAND_EDGES:
                    cv2.line(vis, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), COLORS[slot], 2)
                for x, y in pts:
                    cv2.circle(vis, (int(x), int(y)), 3, (255, 255, 255), -1)
        cv2.putText(vis, f"frame {fi - 1}  L:{int(present[i, 0])} R:{int(present[i, 1])}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        writer.write(vis)
    writer.release()
    cap.release()
    if total:
        print(f"2D joints inside frame: {in_bounds}/{total} ({100.0 * in_bounds / total:.1f}%)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
