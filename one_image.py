import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, Any


@dataclass
class GreenObstacleConfig:
    rotate_code: int | None = cv2.ROTATE_90_CLOCKWISE
    flip_horizontal: bool = False
    flip_vertical: bool = False

    roi_width_frac: float = 0.22
    roi_height_frac: float = 0.35

    forward_direction: str = "bottom"

    roi_center_offset_frac: float = 0.0

    y_min: int = 25
    y_max: int = 235

    u_target: float = 95.0
    v_target: float = 105.0

    # Tolerance in UV plane
    uv_radius: float = 35.0

    # Extra hue gating
    use_hue_gate: bool = True
    hue_range_deg: Tuple[float, float] = (170.0, 300.0)

    # Obstacle decision
    obstacle_green_percent_threshold: float = 0.08

    morph_open_kernel: int = 3
    morph_close_kernel: int = 5


def apply_orientation(
    bgr: np.ndarray,
    rotate_code=None,
    flip_horizontal=False,
    flip_vertical=False
) -> np.ndarray:
    out = bgr.copy()

    if rotate_code is not None:
        out = cv2.rotate(out, rotate_code)

    if flip_horizontal:
        out = cv2.flip(out, 1)

    if flip_vertical:
        out = cv2.flip(out, 0)

    return out


def make_forward_roi(
    image_shape,
    roi_width_frac: float,
    roi_height_frac: float,
    forward_direction: str,
    roi_center_offset_frac: float = 0.0
):
    h, w = image_shape[:2]
    roi_w = max(1, int(w * roi_width_frac))
    roi_h = max(1, int(h * roi_height_frac))

    if forward_direction == "bottom":
        x_center = int(w * (0.5 + roi_center_offset_frac))
        x0 = np.clip(x_center - roi_w // 2, 0, w - roi_w)
        y0 = h - roi_h
        return int(x0), int(y0), int(x0 + roi_w), int(h)

    elif forward_direction == "top":
        x_center = int(w * (0.5 + roi_center_offset_frac))
        x0 = np.clip(x_center - roi_w // 2, 0, w - roi_w)
        return int(x0), 0, int(x0 + roi_w), int(roi_h)

    elif forward_direction == "left":
        y_center = int(h * (0.5 + roi_center_offset_frac))
        y0 = np.clip(y_center - roi_h // 2, 0, h - roi_h)
        return 0, int(y0), int(roi_w), int(y0 + roi_h)

    elif forward_direction == "right":
        y_center = int(h * (0.5 + roi_center_offset_frac))
        y0 = np.clip(y_center - roi_h // 2, 0, h - roi_h)
        x0 = w - roi_w
        return int(x0), int(y0), int(w), int(y0 + roi_h)

    else:
        raise ValueError("forward_direction must be one of: bottom, top, left, right")


def wrap_angle_mask(angle_deg: np.ndarray, low: float, high: float) -> np.ndarray:
    if low <= high:
        return (angle_deg >= low) & (angle_deg <= high)
    return (angle_deg >= low) | (angle_deg <= high)


def detect_greenish_pixels_yuv(
    yuv_roi: np.ndarray,
    cfg: GreenObstacleConfig
) -> np.ndarray:
    y = yuv_roi[:, :, 0].astype(np.float32)
    u = yuv_roi[:, :, 1].astype(np.float32)
    v = yuv_roi[:, :, 2].astype(np.float32)

    y_ok = (y >= cfg.y_min) & (y <= cfg.y_max)

    uv_dist = np.sqrt((u - cfg.u_target) ** 2 + (v - cfg.v_target) ** 2)
    uv_ok = uv_dist <= cfg.uv_radius

    mask = y_ok & uv_ok

    if cfg.use_hue_gate:
        u0 = u - 128.0
        v0 = v - 128.0
        hue_deg = (np.degrees(np.arctan2(v0, u0)) + 360.0) % 360.0
        hue_ok = wrap_angle_mask(hue_deg, cfg.hue_range_deg[0], cfg.hue_range_deg[1])
        mask = mask & hue_ok

    mask = (mask.astype(np.uint8) * 255)

    if cfg.morph_open_kernel > 1:
        k = np.ones((cfg.morph_open_kernel, cfg.morph_open_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    if cfg.morph_close_kernel > 1:
        k = np.ones((cfg.morph_close_kernel, cfg.morph_close_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    return mask


def detect_obstacle_from_bgr(
    bgr: np.ndarray,
    cfg: GreenObstacleConfig
) -> Dict[str, Any]:
    corrected = apply_orientation(
        bgr,
        rotate_code=cfg.rotate_code,
        flip_horizontal=cfg.flip_horizontal,
        flip_vertical=cfg.flip_vertical,
    )

    yuv = cv2.cvtColor(corrected, cv2.COLOR_BGR2YUV)

    x0, y0, x1, y1 = make_forward_roi(
        corrected.shape,
        cfg.roi_width_frac,
        cfg.roi_height_frac,
        cfg.forward_direction,
        cfg.roi_center_offset_frac,
    )

    roi = yuv[y0:y1, x0:x1]

    mean_yuv = roi.reshape(-1, 3).mean(axis=0)
    print("ROI mean YUV:", mean_yuv)
    mask = detect_greenish_pixels_yuv(roi, cfg)

    green_fraction = np.count_nonzero(mask) / mask.size
    is_obstacle = green_fraction < cfg.obstacle_green_percent_threshold

    return {
        "corrected_bgr": corrected,
        "roi": (x0, y0, x1, y1),
        "mask_roi": mask,
        "green_fraction": float(green_fraction),
        "green_percent": float(green_fraction * 100.0),
        "is_obstacle": bool(is_obstacle),
    }


def draw_result(result: Dict[str, Any]) -> np.ndarray:
    img = result["corrected_bgr"].copy()
    x0, y0, x1, y1 = result["roi"]

    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 0, 0), 3)

    overlay = np.zeros_like(img)
    overlay[y0:y1, x0:x1, 1] = result["mask_roi"]
    img = cv2.addWeighted(img, 1.0, overlay, 0.35, 0)

    text = f"green={result['green_percent']:.1f}% | {'OBSTACLE' if result['is_obstacle'] else 'NO OBSTACLE'}"
    cv2.putText(
        img,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )
    return img


if __name__ == "__main__":
    image_path = "data/dataset_40/img_0040.png"
    bgr = cv2.imread(image_path)

    cfg = GreenObstacleConfig(
        rotate_code=None,
        flip_horizontal=False,
        flip_vertical=False,
        forward_direction="bottom",
        roi_width_frac=0.22,
        roi_height_frac=0.35,
        u_target=91,
        v_target=123,
        uv_radius=40,
        use_hue_gate=True,
        hue_range_deg=(160, 220),
        obstacle_green_percent_threshold=0.06
    )

    corrected = apply_orientation(
        bgr,
        rotate_code=cfg.rotate_code,
        flip_horizontal=cfg.flip_horizontal,
        flip_vertical=cfg.flip_vertical,
    )
    yuv = cv2.cvtColor(corrected, cv2.COLOR_BGR2YUV)

    result = detect_obstacle_from_bgr(bgr, cfg)
    vis = draw_result(result)

    print(f"Green percentage: {result['green_percent']:.2f}%")
    print("Decision:", "OBSTACLE" if result["is_obstacle"] else "NO OBSTACLE")

    cv2.imshow("result", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()