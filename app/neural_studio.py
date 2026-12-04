"""Neural Studio Portrait Engine (v2.0):
- BiRefNet-lite2k-portrait (MIT) + ViTMatte-Small (MIT) -> strand-by-strand hair alpha matting
- Alibaba ABPN ONNX (Apache-2.0: local_detection + local_inpainting + retouch_generator + abpn_skin_mask)
  -> surgical neural blemish removal + full-res neural Dodge & Burn (100% real pores preserved!)
- Calm linear Camera-Raw-style daylight White Balance, highlight-protected studio exposure & soft shadow fill.

Runs 100% locally via ONNX Runtime + OpenCV + NumPy (zero PyTorch, zero ModelScope, zero cloud APIs).
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


ProgressCB = Optional[Callable[[str], None]]

GH_MODELS_BASE = "https://github.com/csarsky-ui/foto-dni-ozernogo-win/releases/download/models-v1"

# Exact manifest of the 6 ONNX models (total ~632 MB, downloaded once and cached locally forever)
NEURAL_MODELS: List[Dict[str, object]] = [
    {
        "filename": "birefnet_lite2k_portrait.onnx",
        "title": "BiRefNet-2K Portrait (силуэт и волосы)",
        "min_bytes": 170_000_000,
        "urls": [
            f"{GH_MODELS_BASE}/birefnet_lite2k_portrait.onnx",
            "https://huggingface.co/zurg70/birefnet-desktop-models/resolve/main/birefnet_general_lite2k_portrait.onnx",
        ],
    },
    {
        "filename": "vitmatte_small.onnx",
        "title": "ViTMatte-Small (тонкие волоски)",
        "min_bytes": 95_000_000,
        "urls": [
            f"{GH_MODELS_BASE}/vitmatte_small.onnx",
            "https://huggingface.co/Xenova/vitmatte-small-distinctions-646/resolve/main/onnx/model.onnx",
        ],
    },
    {
        "filename": "retouch_generator.onnx",
        "title": "ABPN Dodge & Burn (тон и свет кожи)",
        "min_bytes": 48_000_000,
        "urls": [f"{GH_MODELS_BASE}/retouch_generator.onnx"],
    },
    {
        "filename": "local_detection.onnx",
        "title": "ABPN Detector (поиск дефектов кожи)",
        "min_bytes": 65_000_000,
        "urls": [f"{GH_MODELS_BASE}/local_detection.onnx"],
    },
    {
        "filename": "local_inpainting.onnx",
        "title": "ABPN Inpainting (чистка кожи с порами)",
        "min_bytes": 130_000_000,
        "urls": [f"{GH_MODELS_BASE}/local_inpainting.onnx"],
    },
    {
        "filename": "abpn_skin_mask.onnx",
        "title": "ABPN Skin Mask (маска кожи)",
        "min_bytes": 95_000_000,
        "urls": [f"{GH_MODELS_BASE}/abpn_skin_mask.onnx"],
    },
]


def default_models_dir() -> Path:
    env_dir = os.environ.get("FOTO_NEURAL_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "FotoDniOzernogo" / "models"
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", str(Path.home())))
        return base / "FotoDniOzernogo" / "models"
    return Path.home() / ".config" / "FotoDniOzernogo" / "models"


def missing_neural_models(models_dir: Optional[Path] = None) -> List[Dict[str, object]]:
    mdir = models_dir or default_models_dir()
    missing: List[Dict[str, object]] = []
    for item in NEURAL_MODELS:
        fpath = mdir / str(item["filename"])
        if not fpath.is_file() or fpath.stat().st_size < int(item["min_bytes"]):
            missing.append(item)
    return missing


def has_all_neural_models(models_dir: Optional[Path] = None) -> bool:
    return len(missing_neural_models(models_dir)) == 0


def download_missing_models(
    models_dir: Optional[Path] = None,
    progress_cb: ProgressCB = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download any missing ONNX models with resume-safe atomic writes and progress callbacks."""
    mdir = models_dir or default_models_dir()
    mdir.mkdir(parents=True, exist_ok=True)
    missing = missing_neural_models(mdir)
    total_files = len(missing)
    if total_files == 0:
        return mdir

    for idx, item in enumerate(missing, start=1):
        fname = str(item["filename"])
        title = str(item["title"])
        min_bytes = int(item["min_bytes"])
        dst = mdir / fname
        tmp = mdir / f".{fname}.part"
        urls = list(item["urls"])  # type: ignore[arg-type]

        last_err: Optional[Exception] = None
        for url in urls:
            if cancel_check and cancel_check():
                raise InterruptedError("Загрузка нейросетей отменена пользователем.")
            try:
                if progress_cb:
                    progress_cb(f"Скачиваю нейросеть {idx}/{total_files}: {title}…")
                existing_bytes = tmp.stat().st_size if tmp.is_file() else 0
                req_headers = {"User-Agent": "FotoDniOzernogo/2.0"}
                mode = "wb"
                if existing_bytes > 0:
                    req_headers["Range"] = f"bytes={existing_bytes}-"
                req = urllib.request.Request(url, headers=req_headers)
                with urllib.request.urlopen(req, timeout=45) as resp:
                    status = getattr(resp, "status", 200)
                    content_len = int(resp.headers.get("Content-Length", "0") or "0")
                    if status == 206 and existing_bytes > 0:
                        mode = "ab"
                        total_bytes = existing_bytes + content_len
                        downloaded = existing_bytes
                    else:
                        mode = "wb"
                        total_bytes = content_len
                        downloaded = 0

                    last_report = 0.0
                    with open(tmp, mode) as fh:
                        while True:
                            if cancel_check and cancel_check():
                                raise InterruptedError("Загрузка нейросетей отменена пользователем.")
                            chunk = resp.read(262144)
                            if not chunk:
                                break
                            fh.write(chunk)
                            downloaded += len(chunk)
                            now = time.monotonic()
                            if progress_cb and (now - last_report > 0.35):
                                last_report = now
                                if total_bytes > 0:
                                    pct = min(99, int(downloaded * 100 / total_bytes))
                                    mb_done = downloaded / 1048576.0
                                    mb_tot = total_bytes / 1048576.0
                                    progress_cb(
                                        f"Скачиваю {idx}/{total_files} ({title}): {mb_done:.0f} / {mb_tot:.0f} МБ ({pct}%)"
                                    )
                                else:
                                    progress_cb(
                                        f"Скачиваю {idx}/{total_files} ({title}): {downloaded / 1048576.0:.0f} МБ"
                                    )

                if tmp.stat().st_size < min_bytes:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"Файл {fname} скачался не полностью ({tmp.stat().st_size} байт).")
                tmp.replace(dst)
                last_err = None
                break
            except InterruptedError:
                raise
            except Exception as exc:
                last_err = exc
                # If Range request caused 416 or partial corruption, clear part before trying mirror
                if tmp.is_file() and tmp.stat().st_size < min_bytes:
                    tmp.unlink(missing_ok=True)
                continue

        if last_err is not None:
            raise RuntimeError(f"Не удалось скачать {fname}: {last_err}") from last_err

    return mdir


# ---------------------------------------------------------------------------
# Pure NumPy / OpenCV utilities for ABPN (adapted from Alibaba ModelScope ABPN)
# ---------------------------------------------------------------------------

def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _resize_on_long_side(image: np.ndarray, long_side: int) -> Tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = float(long_side) / float(max(h, w, 1))
    if abs(scale - 1.0) < 1e-4:
        return image.copy(), 1.0
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR), scale


def _hwc_u8_to_nchw_norm(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    arr = arr * 2.0 - 1.0
    return arr.transpose(2, 0, 1)[None, ...]


def _nchw_norm_to_hwc01(tensor: np.ndarray) -> np.ndarray:
    return np.clip((tensor[0].transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)


def _resize_nchw(tensor: np.ndarray, size_hw: Tuple[int, int], interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    nh, nw = size_hw
    chans = [cv2.resize(tensor[0, c], (nw, nh), interpolation=interp) for c in range(tensor.shape[1])]
    return np.stack(chans, axis=0)[None, ...].astype(np.float32, copy=False)


def _pad_to_multiple_nchw(tensor: np.ndarray, mult: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    _, c, h, w = tensor.shape
    ph = h if h % mult == 0 else (h // mult + 1) * mult
    pw = w if w % mult == 0 else (w // mult + 1) * mult
    out = np.zeros((1, c, ph, pw), dtype=np.float32)
    out[:, :, :h, :w] = tensor
    return out, (ph, pw)


def _patch_partition_overlap(tensor: np.ndarray, p: int = 512, pad: int = 32) -> np.ndarray:
    _, _, h, w = tensor.shape
    padded = np.pad(tensor, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    patches = []
    for y in range(0, h, p):
        for x in range(0, w, p):
            patches.append(padded[0, :, y : y + p + 2 * pad, x : x + p + 2 * pad])
    return np.stack(patches, axis=0)


def _patch_aggregation_overlap(patches: np.ndarray, rows: int, cols: int, pad: int = 32) -> np.ndarray:
    c = patches.shape[1]
    p = patches.shape[2] - 2 * pad
    out = np.zeros((1, c, rows * p, cols * p), dtype=np.float32)
    idx = 0
    for r in range(rows):
        for col in range(cols):
            patch = patches[idx, :, pad : pad + p, pad : pad + p]
            out[0, :, r * p : (r + 1) * p, col * p : (col + 1) * p] = patch
            idx += 1
    return out


def _gen_diffuse_mask(size: int = 500, border: int = 20) -> np.ndarray:
    ramp = np.ones((size,), dtype=np.float32)
    for i in range(border):
        v = float(i) / float(border)
        ramp[i] = v
        ramp[size - 1 - i] = v
    mask = np.minimum(ramp[:, None], ramp[None, :])
    return np.repeat(mask[..., None], 3, axis=2)


def _whiten_with_skin_mask(
    image_rgb: np.ndarray,
    skin_mask_out: np.ndarray,
    whitening_degree: float,
    flag_big_kernel: bool = True,
) -> np.ndarray:
    if whitening_degree <= 0.001:
        return image_rgb
    img01 = image_rgb.astype(np.float32) / 255.0
    mask = np.asarray(skin_mask_out, dtype=np.float32)
    if mask.ndim == 4:
        mask = mask[0]
    if mask.ndim == 3 and mask.shape[0] in (1, 3) and mask.shape[-1] not in (1, 3):
        mask = mask.transpose(1, 2, 0)
    if mask.ndim == 2:
        mask = mask[..., None]
    if mask.shape[2] >= 3:
        mask = mask[..., 2:3]
    mask = np.clip(mask / 255.0, 0.0, 1.0)
    ksize = 80 if flag_big_kernel else 30
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    m2d = mask[..., 0]
    m2d = cv2.dilate(m2d, kernel, iterations=1)
    m2d = cv2.erode(m2d, kernel, iterations=1)
    m2d = cv2.blur(m2d, (20, 20))
    m2d = cv2.resize(m2d, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    whiten_mg = np.repeat(m2d[..., None], 3, axis=2)
    whiten_mg[..., 1:] *= 0.75
    whiten_mg = whiten_mg * 0.2 * float(whitening_degree) + 0.5
    pred = (1.0 - 2.0 * whiten_mg) * img01 * img01 + 2.0 * whiten_mg * img01
    return np.clip(pred * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main Neural Studio Engine
# ---------------------------------------------------------------------------

class NeuralStudioEngine:
    """Lazy-loading ONNX engine for hair matting (BiRefNet-2K + ViTMatte) + ABPN neural retouching."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self.models_dir = models_dir or default_models_dir()
        self._sessions: Dict[str, ort.InferenceSession] = {}
        self._diffuse_mask = _gen_diffuse_mask()

    def _session(self, filename: str) -> ort.InferenceSession:
        sess = self._sessions.get(filename)
        if sess is not None:
            return sess
        fpath = self.models_dir / filename
        if not fpath.is_file():
            raise FileNotFoundError(f"Отсутствует нейросеть: {fpath}")
        opts = ort.SessionOptions()
        cpu_n = os.cpu_count() or 4
        opts.intra_op_num_threads = max(2, min(6, cpu_n // 2 if cpu_n >= 6 else cpu_n))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass
        sess = ort.InferenceSession(str(fpath), sess_options=opts, providers=["CPUExecutionProvider"])
        self._sessions[filename] = sess
        return sess

    def compute_hair_alpha(self, rgb: np.ndarray, progress_cb: ProgressCB = None) -> np.ndarray:
        """Compute true strand-by-strand hair alpha matte [0..1] via BiRefNet-2K + ViTMatte-Small."""
        orig_h, orig_w = rgb.shape[:2]

        if progress_cb:
            progress_cb("ИИ: строю точный силуэт (BiRefNet-2K)…")
        sess_bi = self._session("birefnet_lite2k_portrait.onnx")
        inp = sess_bi.get_inputs()[0]
        h_in = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 2560
        w_in = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 1440

        resized = cv2.resize(rgb, (w_in, h_in), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = ((resized - mean) / std).transpose(2, 0, 1)[None, ...]
        pred = sess_bi.run(None, {inp.name: tensor})[-1].astype(np.float32)
        if pred.min() < -0.05 or pred.max() > 1.05:
            base = _sigmoid(pred)
        else:
            base = np.clip(pred, 0.0, 1.0)
        base = np.squeeze(base)
        if base.ndim == 3:
            base = base[0]
        base_full = np.clip(cv2.resize(base, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

        if progress_cb:
            progress_cb("ИИ: прорисовываю отдельные волоски (ViTMatte)…")
        sess_vit = self._session("vitmatte_small.onnx")
        scale = 1024.0 / float(max(orig_h, orig_w, 1))
        tw = max(64, int(round(orig_w * scale / 32.0)) * 32)
        th = max(64, int(round(orig_h * scale / 32.0)) * 32)
        rgb_s = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        m_s = cv2.resize(base_full, (tw, th), interpolation=cv2.INTER_LINEAR)

        sure_fg = cv2.erode((m_s > 0.85).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        sure_fg_or_unk = cv2.dilate((m_s > 0.08).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        trimap = np.full((th, tw), 0.5, dtype=np.float32)
        trimap[sure_fg > 0] = 1.0
        trimap[sure_fg_or_unk == 0] = 0.0

        vit_in = np.concatenate([((rgb_s - 0.5) / 0.5).transpose(2, 0, 1), trimap[None, :, :]], axis=0)[None, ...].astype(np.float32)
        vit_out = sess_vit.run(None, {sess_vit.get_inputs()[0].name: vit_in})[0]
        alpha = np.clip(np.squeeze(vit_out).astype(np.float32), 0.0, 1.0)
        alpha_full = cv2.resize(alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Keep deep core solid (face/neck/eyes/uniform never semi-transparent)
        core = cv2.erode((base_full > 0.95).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
        core_f = cv2.GaussianBlur(core.astype(np.float32), (15, 15), 0)
        alpha = np.clip(np.maximum(alpha_full, core_f), 0.0, 1.0)
        # Clean out faint ViTMatte background fog (<0.06 -> pure 0.0) while preserving crisp individual wispy hairs!
        alpha = np.where(alpha < 0.06, 0.0, np.where(alpha < 0.18, (alpha - 0.06) / 0.12 * 0.18, alpha))
        alpha = np.where(alpha > 0.96, 1.0, alpha)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)

    def _studio_linear_grade(
        self,
        rgb: np.ndarray,
        alpha: np.ndarray,
        face_bbox_xyxy: Tuple[float, float, float, float],
    ) -> Tuple[np.ndarray, bool]:
        """Digital DSLR studio grade: clean neutral WB, true deep blacks (zero milky film haze),
        hue-preserving luminance highlight shoulder, and gentle mid-shadow fill."""
        rgb01 = rgb.astype(np.float32) / 255.0
        lin = _srgb_to_linear(rgb01)

        bg_mask = alpha < 0.02
        wb_gains = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        bg_is_already_white = False
        if int(bg_mask.sum()) > 200:
            bg_srgb = np.median(rgb01[bg_mask], axis=0)
            bg_is_already_white = bool(float(bg_srgb.mean()) >= 0.95)
            bg_lin = _srgb_to_linear(np.clip(bg_srgb, 0.01, 1.0))
            bg_sat = float((bg_lin.max() - bg_lin.min()) / max(float(bg_lin.max()), 1e-4))
            if (not bg_is_already_white) and bg_sat < 0.45 and float(bg_lin.mean()) > 0.12:
                anchor = float(bg_lin[1])
                r_g = 1.0 + 0.88 * (float(np.clip(anchor / max(float(bg_lin[0]), 1e-3), 0.78, 1.20)) - 1.0)
                b_g = 1.0 + 0.92 * (float(np.clip(anchor / max(float(bg_lin[2]), 1e-3), 0.85, 1.50)) - 1.0)
                wb_gains = np.array([r_g * 1.015, 0.990, b_g * 1.020], dtype=np.float32)

        lin_wb = lin * wb_gains[None, None, :]

        H, W = rgb01.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in face_bbox_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, max(x1 + 8, x2)), min(H, max(y1 + 8, y2))
        fg_face = np.zeros((H, W), dtype=bool)
        fg_face[y1:y2, x1:x2] = True
        fg_face &= (alpha > 0.85)

        srgb_wb_u8 = (_linear_to_srgb(np.clip(lin_wb, 0.0, 1.0)) * 255.0).astype(np.uint8)
        ycrcb = cv2.cvtColor(srgb_wb_u8, cv2.COLOR_RGB2YCrCb)
        skin_px = fg_face & (ycrcb[..., 1] >= 133) & (ycrcb[..., 1] <= 178) & (ycrcb[..., 2] >= 75) & (ycrcb[..., 2] <= 135)
        if int(skin_px.sum()) > 250:
            skin_luma_arr = 0.2126 * lin_wb[skin_px, 0] + 0.7152 * lin_wb[skin_px, 1] + 0.0722 * lin_wb[skin_px, 2]
            skin_luma_lin = float(np.median(skin_luma_arr))
            skin_p90 = float(np.percentile(skin_luma_arr, 90))
        else:
            skin_luma_lin, skin_p90 = 0.42, 0.58

        if not bg_is_already_white:
            target_lin = 0.50
            raw_ratio = target_lin / max(skin_luma_lin, 0.12)
            max_safe = max(1.0, 0.74 / max(skin_p90, 0.18))
            exp_gain = float(np.clip(min(raw_ratio, max_safe), 0.92, 1.68))
        else:
            target_lin = 0.44
            if skin_luma_lin < target_lin:
                raw_ratio = target_lin / max(skin_luma_lin, 0.14)
                max_safe = max(1.0, 0.70 / max(skin_p90, 0.20))
                exp_gain = float(np.clip(min(raw_ratio, max_safe), 1.0, 1.25))
            else:
                exp_gain = float(np.clip(0.48 / skin_luma_lin, 0.94, 1.0))

        lin_exp = lin_wb * exp_gain

        # Luminance-ratio curve:
        # 1) ZERO milky black floor — anchor ultra-dark pupils/eyelashes (lum < 0.032) crisp & ink-clean!
        # 2) Gentle mid-shadow fill ONLY in 0.04..0.36 linear (hair detail & fabric without fading blacks!)
        # 3) Hue-preserving luminance highlight shoulder above 0.70 (warm porcelain forehead, NEVER chalky!)
        lum = np.clip(0.2126 * lin_exp[..., 0] + 0.7152 * lin_exp[..., 1] + 0.0722 * lin_exp[..., 2], 1e-5, 4.0)
        mid_sh_bell = np.clip((lum - 0.012) / 0.045, 0.0, 1.0) * np.power(np.clip((0.36 - lum) / 0.36, 0.0, 1.0), 1.35)
        toe_crisp = 1.0 - (0.28 if not bg_is_already_white else 0.12) * np.power(np.clip((0.032 - lum) / 0.032, 0.0, 1.0), 1.5)
        lum_toned = lum * toe_crisp * (1.0 + (0.24 if not bg_is_already_white else 0.08) * mid_sh_bell)
        lum_final = np.where(
            lum_toned > 0.70,
            0.70 + (1.0 - 0.70) * np.tanh((lum_toned - 0.70) / (1.0 - 0.70) * 0.92),
            lum_toned,
        )
        lin_graded = np.clip(lin_exp * (lum_final / lum)[..., None], 0.0, 1.0)

        out_rgb = (_linear_to_srgb(lin_graded) * 255.0).round().astype(np.uint8)
        lab = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        if int(skin_px.sum()) > 250:
            med_b = float(np.median(lab[skin_px, 2]))
            med_a = float(np.median(lab[skin_px, 1]))
            fg_w = np.clip(alpha, 0.0, 1.0)
            if med_b > 142.5:
                shift_b = min(5.5, (med_b - 140.5) * 0.68)
                lab[..., 2] = np.clip(lab[..., 2] - shift_b * fg_w, 0, 255)
            if med_a > 142.0:
                shift_a = min(2.5, (med_a - 140.5) * 0.55)
                lab[..., 1] = np.clip(lab[..., 1] - shift_a * fg_w, 0, 255)
        out_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        return out_rgb, bg_is_already_white

    def _run_abpn_retouch(
        self,
        rgb: np.ndarray,
        face_bbox_xyxy: Tuple[float, float, float, float],
        retouch_degree: float = 0.88,
        whitening_degree: float = 0.18,
        progress_cb: ProgressCB = None,
    ) -> np.ndarray:
        """Run Alibaba ABPN local blemish removal + full-resolution neural Dodge & Burn."""
        H, W = rgb.shape[:2]
        x1, y1, x2, y2 = face_bbox_xyxy
        fw = max(16.0, x2 - x1)
        fh = max(16.0, y2 - y1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        side = max(fw, fh) * 1.55
        left = max(0, int(round(cx - side * 0.5)))
        top = max(0, int(round(cy - side * 0.5)))
        right = min(W, int(round(cx + side * 0.5)))
        bottom = min(H, int(round(cy + side * 0.5)))
        if right - left < 32 or bottom - top < 32:
            return rgb.copy()

        skin_mask_out = None
        if whitening_degree > 0.001:
            sess_sm = self._session("abpn_skin_mask.onnx")
            small_rgb, _ = _resize_on_long_side(rgb, 800)
            skin_mask_out = sess_sm.run(None, {sess_sm.get_inputs()[0].name: small_rgb.astype(np.float32)})[0]

        roi_rgb = rgb[top:bottom, left:right].copy()
        roi_nchw = _hwc_u8_to_nchw_norm(roi_rgb)
        _, _, sub_h, sub_w = roi_nchw.shape

        # Stage 1: Neural local blemish detector + patch inpainter
        if progress_cb:
            progress_cb("ИИ: убираю дефекты и покраснения кожи (ABPN)…")
        sess_det = self._session("local_detection.onnx")
        sess_inp = self._session("local_inpainting.onnx")
        std_im = _resize_nchw(roi_nchw, (768, 768), cv2.INTER_LINEAR)
        mask_logits = sess_det.run(None, {sess_det.get_inputs()[0].name: std_im})[0]
        mask_pred = _sigmoid(mask_logits)
        mask_pred = _resize_nchw(mask_pred, (sub_h, sub_w), cv2.INTER_NEAREST)
        hard_low = (mask_pred >= 0.35).astype(np.float32)
        hard_high = (mask_pred >= 0.50).astype(np.float32)
        mask_pred = (mask_pred * (1.0 - hard_high) + hard_high) * hard_low
        mask_keep = 1.0 - mask_pred

        img_pad, (ph, pw) = _pad_to_multiple_nchw(roi_nchw, 512)
        msk_pad, _ = _pad_to_multiple_nchw(mask_keep, 512)
        img_p = _patch_partition_overlap(img_pad, 512, 32)
        msk_p = _patch_partition_overlap(msk_pad, 512, 32)
        inp_names = [i.name for i in sess_inp.get_inputs()]
        comp_p = []
        for ip, mp in zip(img_p, msk_p):
            ip4, mp4 = ip[None, ...], mp[None, ...]
            masked = ip4 * mp4
            inpainted = sess_inp.run(None, {inp_names[0]: masked, inp_names[1]: mp4})[0]
            comp_p.append((masked + (1.0 - mp4) * inpainted)[0])
        comp_all = _patch_aggregation_overlap(np.stack(comp_p, axis=0), rows=ph // 512, cols=pw // 512, pad=32)
        roi_clean = comp_all[:, :, :sub_h, :sub_w]

        # Stage 2: Neural Dodge & Burn Soft-Light map (preserves 100% real skin pores!)
        if progress_cb:
            progress_cb("ИИ: выравниваю тон и подглазья (Neural Dodge & Burn)…")
        sess_gen = self._session("retouch_generator.onnx")
        img512 = _resize_nchw(roi_clean, (512, 512), cv2.INTER_LINEAR)
        pred_mg = sess_gen.run(None, {sess_gen.get_inputs()[0].name: img512})[0]
        pred_mg = np.clip((pred_mg - 0.5) * float(retouch_degree) + 0.5, 0.0, 1.0)
        pred_mg = _resize_nchw(pred_mg, (sub_h, sub_w), cv2.INTER_LINEAR)
        pred_mg_hwc = pred_mg[0].transpose(1, 2, 0)
        if pred_mg_hwc.ndim == 2:
            pred_mg_hwc = pred_mg_hwc[..., None]

        # Smooth blend-layer border so ROI transition is 100% invisible
        border_m = cv2.resize(self._diffuse_mask, (sub_w, sub_h), interpolation=cv2.INTER_LINEAR)
        pred_mg_hwc = (pred_mg_hwc - 0.5) * border_m + 0.5

        img_hwc = _nchw_norm_to_hwc01(roi_clean)
        pred = (1.0 - 2.0 * pred_mg_hwc) * img_hwc * img_hwc + 2.0 * pred_mg_hwc * img_hwc

        out_rgb = rgb.copy()
        out_rgb[top:bottom, left:right] = np.clip(pred * 255.0, 0, 255).astype(np.uint8)

        if skin_mask_out is not None and whitening_degree > 0.001:
            flag_big = (bottom - top) > int(0.4 * H)
            out_rgb = _whiten_with_skin_mask(out_rgb, skin_mask_out, whitening_degree, flag_big_kernel=flag_big)

        return out_rgb

    @staticmethod
    def _subtle_optical_clarity(rgb: np.ndarray) -> np.ndarray:
        """Ultra-delicate luminance micro-clarity (sigma=0.85, strength=0.20, clamped -> ZERO oversharpening halos!)."""
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        L = lab[..., 0].astype(np.float32)
        diff = np.clip(L - cv2.GaussianBlur(L, (0, 0), sigmaX=0.85), -13.0, 13.0)
        lab[..., 0] = np.clip(L + 0.20 * diff, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def process_portrait(
        self,
        leveled_rgb: np.ndarray,
        face_bbox_norm: Tuple[float, float, float, float],
        hair_top_y: float,
        chin_y: float,
        face_center_x: float,
        detected_face: bool = True,
        progress_cb: ProgressCB = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run full Neural Studio pipeline on generous portrait ROI and return full-res (fg_rgb, alpha_f32).

        - `fg_rgb` (HxWx3 uint8) is retouched, daylight-graded, and fringe-decontaminated (ready for PSD Layer Mask!).
        - `alpha_f32` (HxW float32 [0..1]) is the true BiRefNet-2K + ViTMatte-Small strand-level hair matte.
        """
        H, W = leveled_rgb.shape[:2]

        # Extract generous portrait ROI centered on person so BiRefNet-2K & ViTMatte spend maximum resolution on hair!
        if detected_face:
            head_h = max(80.0, float(chin_y - hair_top_y))
            r_top = max(0, int(round(hair_top_y - head_h * 0.95)))
            r_bot = min(H, int(round(chin_y + head_h * 1.95)))
            r_left = max(0, int(round(face_center_x - head_h * 1.60)))
            r_right = min(W, int(round(face_center_x + head_h * 1.60)))
        else:
            r_top, r_bot, r_left, r_right = 0, H, 0, W

        roi_h = r_bot - r_top
        roi_w = r_right - r_left
        if roi_h < 120 or roi_w < 120:
            r_top, r_bot, r_left, r_right = 0, H, 0, W
            roi_h, roi_w = H, W

        roi_orig = leveled_rgb[r_top:r_bot, r_left:r_right]

        # Cap working ROI long side at 2600px (preserves native DSLR crispness!)
        max_side = 2600
        if max(roi_h, roi_w) > max_side:
            scale = float(max_side) / float(max(roi_h, roi_w))
            work_w = max(64, int(round(roi_w * scale)))
            work_h = max(64, int(round(roi_h * scale)))
            work_rgb = cv2.resize(roi_orig, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            work_w, work_h = roi_w, roi_h
            work_rgb = roi_orig.copy()

        # Map face bbox from full image normalized coords -> work ROI pixel coords
        fx, fy, fw, fh = face_bbox_norm
        if detected_face and fw > 0.02 and fh > 0.02:
            fb_x1 = (fx * W - r_left) * scale
            fb_y1 = (fy * H - r_top) * scale
            fb_x2 = ((fx + fw) * W - r_left) * scale
            fb_y2 = ((fy + fh) * H - r_top) * scale
        else:
            fb_x1, fb_y1, fb_x2, fb_y2 = work_w * 0.25, work_h * 0.20, work_w * 0.75, work_h * 0.72
        face_bbox_work = (fb_x1, fb_y1, fb_x2, fb_y2)

        # 1. Hair & silhouette alpha matte (BiRefNet-2K + ViTMatte-Small)
        alpha_work = self.compute_hair_alpha(work_rgb, progress_cb=progress_cb)

        # 2. Digital DSLR studio linear grade
        if progress_cb:
            progress_cb("ИИ: настраиваю нейтральный студийный свет…")
        graded_work, bg_is_white = self._studio_linear_grade(work_rgb, alpha_work, face_bbox_work)

        # 3. Alibaba ABPN neural blemish removal + neural Dodge & Burn (keep real pores, avoid bleaching forehead!)
        retouched_work = self._run_abpn_retouch(
            graded_work,
            face_bbox_work,
            retouch_degree=0.84,
            whitening_degree=0.12 if not bg_is_white else 0.05,
            progress_cb=progress_cb,
        )

        # 4. Fringe color decontamination on wispy hair ONLY (so PSD Layer Mask & white bg have ZERO beige halo!)
        if not bg_is_white:
            bg_mask = alpha_work < 0.02
            bg_col = (
                np.median(retouched_work[bg_mask].astype(np.float32), axis=0)
                if int(bg_mask.sum()) > 100
                else np.array([255.0, 255.0, 255.0], dtype=np.float32)
            )
            img_f = retouched_work.astype(np.float32)
            a3 = alpha_work[..., None]
            unmixed = np.clip(
                np.where(a3 > 0.06, (img_f - (1.0 - a3) * bg_col) / np.maximum(a3, 0.22), img_f),
                0.0,
                255.0,
            )
            fringe = np.clip((0.96 - a3) / 0.90, 0.0, 1.0) * np.clip((a3 - 0.04) / 0.14, 0.0, 1.0)
            fg_work = np.clip(img_f * (1.0 - 0.82 * fringe) + unmixed * (0.82 * fringe), 0.0, 255.0).astype(np.uint8)
        else:
            fg_work = retouched_work

        # Map ROI results cleanly back into full leveled_rgb canvas coordinates
        if scale < 0.999:
            fg_roi = cv2.resize(fg_work, (roi_w, roi_h), interpolation=cv2.INTER_CUBIC)
            alpha_roi = cv2.resize(alpha_work, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        else:
            fg_roi = fg_work
            alpha_roi = alpha_work

        full_fg = leveled_rgb.copy()
        full_fg[r_top:r_bot, r_left:r_right] = fg_roi
        full_alpha = np.zeros((H, W), dtype=np.float32)
        full_alpha[r_top:r_bot, r_left:r_right] = np.clip(alpha_roi, 0.0, 1.0)
        return full_fg, full_alpha
