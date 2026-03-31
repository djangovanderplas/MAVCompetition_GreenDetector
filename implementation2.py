import os
import glob
import csv
from dataclasses import dataclass
from typing import Dict, Tuple, List

import cv2
import numpy as np


# ============================================================
# 1. CONFIG
# ============================================================

@dataclass
class DetectorConfig:
    # Orientation correction for offline testing
    rotate_code: int | None = cv2.ROTATE_90_CLOCKWISE
    flip_horizontal: bool = False
    flip_vertical: bool = False

    # Bottom ROI definition
    roi_width_frac: float = 0.22
    roi_height_frac: float = 0.35
    forward_direction: str = "bottom"   # "bottom", "top", "left", "right"
    roi_center_offset_frac: float = 0.0

    # Upper ROI definition
    upper_roi_height_frac: float = 0.20
    upper_green_threshold: float = 0.05

    # YUV thresholds
    y_min: int = 25
    y_max: int = 235
    u_target: float = 95.0
    v_target: float = 105.0
    uv_radius: float = 40.0

    # Hue gate
    use_hue_gate: bool = True
    hue_range_deg: Tuple[float, float] = (170.0, 300.0)

    # Decision threshold for bottom ROI:
    # enough green in bottom ROI means free space
    free_space_green_threshold: float = 0.06

    # Morphology
    morph_open_kernel: int = 3
    morph_close_kernel: int = 5


# ============================================================
# 2. DATA LOADING / PREPROCESSING
# ============================================================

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


def load_image_as_yuv(image_path: str, cfg: DetectorConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a normal image from disk and convert it to YUV.
    Returns:
        corrected_bgr, yuv
    """
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(image_path)

    corrected_bgr = apply_orientation(
        bgr,
        rotate_code=cfg.rotate_code,
        flip_horizontal=cfg.flip_horizontal,
        flip_vertical=cfg.flip_vertical,
    )

    yuv = cv2.cvtColor(corrected_bgr, cv2.COLOR_BGR2YUV)
    return corrected_bgr, yuv


def uyvy_to_yuv444(uyvy: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Convert raw UYVY buffer to full YUV444 image.

    UYVY byte layout:
      U0 Y0 V0 Y1

    Two neighboring pixels share U and V.
    """
    data = np.asarray(uyvy, dtype=np.uint8).reshape(height, width // 2, 4)

    U = data[:, :, 0]
    Y0 = data[:, :, 1]
    V = data[:, :, 2]
    Y1 = data[:, :, 3]

    Y = np.empty((height, width), dtype=np.uint8)
    U_full = np.empty((height, width), dtype=np.uint8)
    V_full = np.empty((height, width), dtype=np.uint8)

    Y[:, 0::2] = Y0
    Y[:, 1::2] = Y1
    U_full[:, 0::2] = U
    U_full[:, 1::2] = U
    V_full[:, 0::2] = V
    V_full[:, 1::2] = V

    return np.stack([Y, U_full, V_full], axis=-1)


def load_uyvy_file_as_yuv(filepath: str, width: int, height: int) -> np.ndarray:
    """
    Load raw UYVY bytes from a file and convert to YUV444.
    """
    raw = np.fromfile(filepath, dtype=np.uint8)
    expected_size = width * height * 2
    if raw.size != expected_size:
        raise ValueError(f"Expected {expected_size} bytes, got {raw.size}")
    return uyvy_to_yuv444(raw, width, height)


# ============================================================
# 3. ALGORITHM
# ============================================================

def make_forward_roi(
    image_shape: Tuple[int, int],
    roi_width_frac: float,
    roi_height_frac: float,
    forward_direction: str,
    roi_center_offset_frac: float = 0.0
) -> Tuple[int, int, int, int]:
    h, w = image_shape[:2]
    roi_w = max(1, int(w * roi_width_frac))
    roi_h = max(1, int(h * roi_height_frac))

    if forward_direction == "bottom":
        x_center = int(w * (0.5 + roi_center_offset_frac))
        x0 = np.clip(x_center - roi_w // 2, 0, w - roi_w)
        return int(x0), int(h - roi_h), int(x0 + roi_w), int(h)

    if forward_direction == "top":
        x_center = int(w * (0.5 + roi_center_offset_frac))
        x0 = np.clip(x_center - roi_w // 2, 0, w - roi_w)
        return int(x0), 0, int(x0 + roi_w), int(roi_h)

    if forward_direction == "left":
        y_center = int(h * (0.5 + roi_center_offset_frac))
        y0 = np.clip(y_center - roi_h // 2, 0, h - roi_h)
        return 0, int(y0), int(roi_w), int(y0 + roi_h)

    if forward_direction == "right":
        y_center = int(h * (0.5 + roi_center_offset_frac))
        y0 = np.clip(y_center - roi_h // 2, 0, h - roi_h)
        return int(w - roi_w), int(y0), int(w), int(y0 + roi_h)

    raise ValueError("forward_direction must be: bottom, top, left, or right")


def make_upper_roi(
    image_shape: Tuple[int, int],
    bottom_roi: Tuple[int, int, int, int],
    upper_roi_height_frac: float,
    forward_direction: str
) -> Tuple[int, int, int, int]:
    """
    Create a second ROI adjacent to the first one in the direction opposite
    to the floor region. For your current use case (forward_direction='bottom'),
    this creates a box directly above the bottom ROI.
    """
    h, w = image_shape[:2]
    x0, y0, x1, y1 = bottom_roi

    if forward_direction == "bottom":
        upper_h = max(1, int(h * upper_roi_height_frac))
        y1_upper = y0
        y0_upper = max(0, y1_upper - upper_h)
        return x0, y0_upper, x1, y1_upper

    if forward_direction == "top":
        upper_h = max(1, int(h * upper_roi_height_frac))
        y0_upper = y1
        y1_upper = min(h, y0_upper + upper_h)
        return x0, y0_upper, x1, y1_upper

    if forward_direction == "left":
        upper_w = max(1, int(w * upper_roi_height_frac))
        x0_upper = x1
        x1_upper = min(w, x0_upper + upper_w)
        return x0_upper, y0, x1_upper, y1

    if forward_direction == "right":
        upper_w = max(1, int(w * upper_roi_height_frac))
        x1_upper = x0
        x0_upper = max(0, x1_upper - upper_w)
        return x0_upper, y0, x1_upper, y1

    raise ValueError("forward_direction must be: bottom, top, left, or right")


def wrap_angle_mask(angle_deg: np.ndarray, low: float, high: float) -> np.ndarray:
    if low <= high:
        return (angle_deg >= low) & (angle_deg <= high)
    return (angle_deg >= low) | (angle_deg <= high)


def compute_green_mask(yuv_roi: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    """
    Core per-pixel detector working directly in YUV.
    Input: YUV ROI
    Output: binary mask of green-ish pixels
    """
    y = yuv_roi[:, :, 0].astype(np.float32)
    u = yuv_roi[:, :, 1].astype(np.float32)
    v = yuv_roi[:, :, 2].astype(np.float32)

    # Brightness gate
    y_ok = (y >= cfg.y_min) & (y <= cfg.y_max)

    # Distance to target color in UV plane
    uv_dist = np.sqrt((u - cfg.u_target) ** 2 + (v - cfg.v_target) ** 2)
    uv_ok = uv_dist <= cfg.uv_radius

    mask = y_ok & uv_ok

    # Optional hue gate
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


def compute_confidence(green_fraction: float, threshold: float) -> float:
    """
    Confidence = distance from threshold, normalized per side.
    0 = uncertain, 1 = very certain.
    """
    if green_fraction >= threshold:
        return float((green_fraction - threshold) / max(1.0 - threshold, 1e-6))
    return float((threshold - green_fraction) / max(threshold, 1e-6))


def run_detector_on_yuv(yuv: np.ndarray, cfg: DetectorConfig) -> Dict:
    """
    Main algorithm.
    Input: YUV image
    Output: numbers + decision

    Logic:
    - bottom ROI should be green enough to indicate free floor
    - upper ROI should NOT be too green, otherwise a plant/vertical obstacle
      is probably present
    """
    bottom_roi = make_forward_roi(
        yuv.shape,
        cfg.roi_width_frac,
        cfg.roi_height_frac,
        cfg.forward_direction,
        cfg.roi_center_offset_frac,
    )
    x0, y0, x1, y1 = bottom_roi

    upper_roi = make_upper_roi(
        yuv.shape,
        bottom_roi,
        cfg.upper_roi_height_frac,
        cfg.forward_direction,
    )
    ux0, uy0, ux1, uy1 = upper_roi

    # Bottom ROI
    roi_bottom = yuv[y0:y1, x0:x1]
    mask_bottom = compute_green_mask(roi_bottom, cfg)
    green_fraction_bottom = np.count_nonzero(mask_bottom) / mask_bottom.size
    green_percent_bottom = 100.0 * green_fraction_bottom

    # Upper ROI
    roi_upper = yuv[uy0:uy1, ux0:ux1]
    if roi_upper.size > 0:
        mask_upper = compute_green_mask(roi_upper, cfg)
        green_fraction_upper = np.count_nonzero(mask_upper) / mask_upper.size
    else:
        mask_upper = np.zeros((1, 1), dtype=np.uint8)
        green_fraction_upper = 0.0
    green_percent_upper = 100.0 * green_fraction_upper

    # Decision logic
    bottom_is_free = green_fraction_bottom >= cfg.free_space_green_threshold
    upper_has_vertical_green = green_fraction_upper >= cfg.upper_green_threshold

    is_obstacle = (not bottom_is_free) or upper_has_vertical_green
    decision = "OBSTACLE" if is_obstacle else "NO OBSTACLE"
    confidence = compute_confidence(green_fraction_bottom, cfg.free_space_green_threshold)

    return {
        "roi": bottom_roi,
        "upper_roi": upper_roi,
        "green_fraction": float(green_fraction_bottom),
        "green_percent": float(green_percent_bottom),
        "green_fraction_upper": float(green_fraction_upper),
        "green_percent_upper": float(green_percent_upper),
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "is_obstacle": bool(is_obstacle),
        "decision": decision,
        "mask_roi": mask_bottom,
        "mask_upper_roi": mask_upper,
    }


# ============================================================
# 4. DISPLAY / DEBUGGING
# ============================================================

def draw_result(bgr: np.ndarray, result: Dict) -> np.ndarray:
    """
    Offline visualization only.
    Blue box   = bottom ROI
    Yellow box = upper ROI
    """
    img = bgr.copy()

    x0, y0, x1, y1 = result["roi"]
    ux0, uy0, ux1, uy1 = result["upper_roi"]

    # Bottom ROI
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 0, 0), 2)

    # Upper ROI
    cv2.rectangle(img, (ux0, uy0), (ux1, uy1), (0, 255, 255), 2)

    # Bottom mask overlay
    overlay = np.zeros_like(img)
    overlay[y0:y1, x0:x1, 1] = result["mask_roi"]
    img = cv2.addWeighted(img, 1.0, overlay, 0.35, 0)

    text1 = f"bottom={result['green_percent']:.1f}%"
    text2 = f"upper={result['green_percent_upper']:.1f}%  conf={result['confidence']:.2f}"
    text3 = result["decision"]

    cv2.putText(img, text1, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(img, text2, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    color = (0, 0, 255) if result["is_obstacle"] else (0, 255, 0)
    cv2.putText(img, text3, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    return img


# ============================================================
# 5. BATCH PROCESSING
# ============================================================

def process_folder(input_folder: str, output_folder: str, cfg: DetectorConfig) -> None:
    os.makedirs(output_folder, exist_ok=True)

    image_paths: List[str] = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        image_paths.extend(glob.glob(os.path.join(input_folder, ext)))
    image_paths.sort()

    csv_path = os.path.join(output_folder, "results.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename",
            "bottom_green_percent",
            "upper_green_percent",
            "confidence",
            "decision"
        ])

        for path in image_paths:
            corrected_bgr, yuv = load_image_as_yuv(path, cfg)

            result = run_detector_on_yuv(yuv, cfg)
            vis = draw_result(corrected_bgr, result)

            filename = os.path.basename(path)
            name, ext = os.path.splitext(filename)
            out_path = os.path.join(output_folder, f"{name}_annotated{ext}")

            cv2.imwrite(out_path, vis)

            writer.writerow([
                filename,
                f"{result['green_percent']:.2f}",
                f"{result['green_percent_upper']:.2f}",
                f"{result['confidence']:.3f}",
                result["decision"],
            ])

            print(
                f"{filename}: "
                f"bottom={result['green_percent']:.2f}% | "
                f"upper={result['green_percent_upper']:.2f}% | "
                f"conf={result['confidence']:.2f} | "
                f"{result['decision']}"
            )


# ============================================================
# 6. MAIN
# ============================================================

if __name__ == "__main__":

    cfg = DetectorConfig(
        rotate_code=None,
        flip_horizontal=False,
        flip_vertical=False,
        roi_width_frac=0.22,
        roi_height_frac=0.35,
        forward_direction="bottom",

        upper_roi_height_frac=0.20,
        upper_green_threshold=0.45,

        y_min=10,
        y_max=235,
        u_target=91,
        v_target=123,
        uv_radius=90,
        use_hue_gate=True,
        hue_range_deg=(160, 220),

        free_space_green_threshold=0.45
    )

    input_folder = "data/dataset_40"
    output_folder = "outputs/dataset_40_output_V2"

    process_folder(input_folder, output_folder, cfg)