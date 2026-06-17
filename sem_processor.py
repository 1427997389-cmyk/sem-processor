"""
SEM 电镜图片批量处理引擎
=========================
流水线架构: 加载 → 裁剪 → 移除原标尺 → (增强) → 渲染新标尺 → 保存
每个阶段独立可替换，通过 SEMProcessor.stages 列表扩展。
"""

from __future__ import annotations

import json, re, zipfile, tempfile, shutil
from pathlib import Path
from datetime import datetime
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter1d

# ── 可选依赖 ───────────────────────────────────────────
try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False

try:
    import pytesseract
    # Auto-detect Tesseract: PATH > common install locations
    found = shutil.which('tesseract') or shutil.which('tesseract.exe')
    if not found:
        for d in (r"C:\Program Files\Tesseract-OCR",
                  r"C:\Program Files (x86)\Tesseract-OCR",
                  r"/usr/bin", r"/usr/local/bin"):
            tp = Path(d) / "tesseract.exe" if d[0].isalpha() else Path(d) / "tesseract"
            if tp.exists(): found = str(tp); break
    if found: pytesseract.pytesseract.tesseract_cmd = found
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

# ── 默认配置 ───────────────────────────────────────────
DEFAULT_CONFIG = {
    "crop": {
        "data_bar": {"enabled": True, "safety_margin_px": 5,
                     "bright_threshold": 0.85, "search_region_pct": 0.35},
        "black_borders": {"enabled": True, "threshold": 0.02, "min_width_px": 3},
    },
    "enhance": {
        "clahe": {"enabled": False, "clip_limit": 2.0, "tile_size": 8},
        "unsharp_mask": {"enabled": False, "sigma": 1.5, "strength": 0.7},
        "denoise": {"enabled": False, "strength": 3.0},
        "percentile_stretch": {"enabled": False, "low": 2.0, "high": 98.0},
    },
    "scale_bar": {
        "rendering": {
            "position": "bottom-right", "margin_pct": 5,
            "bar_width_pct": 20, "bar_height_px": 4,
            "color": [255, 255, 255], "font_size": 32,
            "show_unit": True,
        }
    },
    "output": {"formats": ["tif"], "tif_bit_depth": 16},
}

# ── 工具函数 ───────────────────────────────────────────
def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] in (3, 4):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.dtype != np.float64:
        img = img.astype(np.float64)
    if img.max() > 1.0:
        img /= img.max()
    return img

def _to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 255, 0, 255).astype(np.uint8)

def _to_uint16(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 65535, 0, 65535).astype(np.uint16)

def _np_val(v):
    """Convert numpy scalar to Python native (for JSON)."""
    return int(v) if isinstance(v, (np.integer,)) else (
        float(v) if isinstance(v, (np.floating,)) else v)


# ═══════════════════════════════════════════════════════
# 1. ImageIO
# ═══════════════════════════════════════════════════════
class ImageIO:
    """统一 I/O：内部 float64 [0,1] 灰度"""

    @staticmethod
    def load(path: str | Path) -> dict:
        path = Path(path)
        raw = None
        if path.suffix.lower() in ('.tif', '.tiff'):
            for loader in (
                lambda p: tifffile.imread(str(p)) if HAS_TIFFFILE else None,
                lambda p: (r := cv2.imread(str(p), cv2.IMREAD_UNCHANGED)) if r is not None and r.size > 0 else None,
                lambda p: np.array(Image.open(p)),
            ):
                try:
                    raw = loader(path)
                    if raw is not None and raw.size > 0: break
                except Exception: continue
        if raw is None:
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                raw = np.array(Image.open(path))
        pixels = _ensure_gray(raw)
        return {'pixels': pixels, 'path': path, 'shape': pixels.shape,
                'bit_depth': 16 if raw.dtype == np.uint16 else 8}

    @staticmethod
    def save(pixels: np.ndarray, path: str | Path, bit_depth: int = 16):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in ('.tif', '.tiff') or bit_depth == 16:
            data = _to_uint16(pixels)
            (tifffile.imwrite(str(path), data) if HAS_TIFFFILE
             else cv2.imwrite(str(path), data))
        else:
            cv2.imwrite(str(path), _to_uint8(pixels))


# ═══════════════════════════════════════════════════════
# 2. Cropper
# ═══════════════════════════════════════════════════════
class Cropper:
    """自动检测并移除数据栏、黑边、原图标尺"""

    @staticmethod
    def detect_data_bar(pixels: np.ndarray, config: dict = None) -> dict:
        """三策略检测底部边界，取最激进（裁剪最多）者。"""
        cfg = config or DEFAULT_CONFIG["crop"]["data_bar"]
        h, w = pixels.shape
        m = cfg["safety_margin_px"]
        s0 = int(h * (1 - cfg["search_region_pct"]))

        row_mean = np.mean(pixels, axis=1)
        row_std = np.std(pixels, axis=1)
        bright_frac = np.mean(pixels > cfg["bright_threshold"], axis=1)

        candidates = [h]

        # Strategy 1: sharpest mean drop
        g = np.abs(np.diff(row_mean))
        idx = int(np.argmax(g[s0:])) + s0
        if g[idx] > 0.10:
            candidates.append(idx + 1 + m)

        # Strategy 2: black gap >= 3 rows
        is_black = (row_mean < 0.005) & (row_std < 0.005)
        run = 0
        for y in range(s0, h):
            run = run + 1 if is_black[y] else 0
            if run >= 3:
                candidates.append(y - run + 1 + m); break

        # Strategy 3: bright data bar
        bf = uniform_filter1d(bright_frac, size=7)
        for y in range(h - 1, s0, -1):
            if bf[y] < 0.70 and row_std[y] > 0.015:
                candidates.append(y + m); break

        bottom_y = min(candidates)
        cropped = h - bottom_y
        conf = 0.90 if cropped > 30 else (0.70 if cropped > 10 else 0.40)

        top_y = 0
        for y in range(0, int(h * 0.10)):
            if bright_frac[y] < 0.70 and row_std[y] > 0.015:
                top_y = max(0, y - m); break

        return {'bottom_y': min(bottom_y, h), 'top_y': top_y, 'confidence': conf}

    @staticmethod
    def detect_black_borders(pixels: np.ndarray, config: dict = None) -> dict:
        cfg = config or DEFAULT_CONFIG["crop"]["black_borders"]
        h, w = pixels.shape

        def _bw(edge):
            mask = np.mean(edge < cfg["threshold"], axis=1) > 0.95
            if not mask[0]: return 0
            cnt = 0
            for v in mask:
                if v: cnt += 1
                else: break
            return cnt if cnt >= cfg["min_width_px"] else 0

        return {'left': _bw(pixels[:, :50]),
                'right': _bw(pixels[:, -50:][:, ::-1]),
                'top': _bw(pixels[:50, :].T),
                'bottom': _bw(pixels[-50:, :][::-1, :].T)}

    @staticmethod
    def crop(pixels: np.ndarray, db: dict, bb: dict) -> np.ndarray:
        h, w = pixels.shape
        return pixels[max(bb['top'], db['top_y']):
                      min(h - bb['bottom'], db['bottom_y']),
                      bb['left']:w - bb['right']]

    @staticmethod
    def inpaint_bar(pixels: np.ndarray, bbox: tuple = None) -> np.ndarray:
        """用 inpainting 移除原图标尺"""
        if bbox is None: return pixels
        x, y, bw, bh = bbox
        h, w = pixels.shape
        u8 = _to_uint8(pixels)
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1 = max(0, x - 4), max(0, y - 3)
        x2, y2 = min(w, x + bw + 4), min(h, y + bh + 3)
        mask[y1:y2, x1:x2] = 255
        return cv2.inpaint(u8, mask, 5, cv2.INPAINT_NS).astype(np.float64) / 255.0


# ═══════════════════════════════════════════════════════
# 3. Enhancer
# ═══════════════════════════════════════════════════════
class Enhancer:
    """可选增强流水线（默认全部关闭）。每个方法独立可调用。"""

    @staticmethod
    def percentile_stretch(pixels, low=2.0, high=98.0):
        lo, hi = np.percentile(pixels, (low, high))
        return np.clip((pixels - lo) / (hi - lo + 1e-8), 0, 1)

    @staticmethod
    def clahe(pixels, clip_limit=2.0, tile_size=8):
        u8 = _to_uint8(pixels)
        return cv2.createCLAHE(clipLimit=clip_limit,
                               tileGridSize=(tile_size, tile_size)
                               ).apply(u8).astype(np.float64) / 255.0

    @staticmethod
    def unsharp_mask(pixels, sigma=1.5, strength=0.7):
        blurred = cv2.GaussianBlur(pixels, (0, 0), sigma)
        return np.clip(pixels + strength * (pixels - blurred), 0, 1)

    @staticmethod
    def denoise(pixels, strength=3.0):
        u8 = _to_uint8(pixels)
        return cv2.fastNlMeansDenoising(u8, None, strength, 7, 21
                                        ).astype(np.float64) / 255.0

    @classmethod
    def enhance(cls, pixels, config=None):
        cfg = config or DEFAULT_CONFIG["enhance"]
        result = pixels.copy()
        for key, fn in [("percentile_stretch", cls.percentile_stretch),
                        ("clahe", cls.clahe),
                        ("denoise", cls.denoise),
                        ("unsharp_mask", cls.unsharp_mask)]:
            sc = cfg.get(key, {})
            if sc.get("enabled", False):
                args = {k: v for k, v in sc.items() if k != "enabled"}
                result = fn(result, **args)
        return np.clip(result, 0, 1)


# ═══════════════════════════════════════════════════════
# 4. ScaleBarExtractor
# ═══════════════════════════════════════════════════════
class ScaleBarExtractor:
    """标尺提取：图形检测 → OCR 微区图 → OCR 数据栏 → 手动"""

    @staticmethod
    def _ocr(region: np.ndarray, psm: int = 6) -> str:
        if not HAS_TESSERACT or region.size == 0: return ''
        u8 = _to_uint8(region) if region.dtype != np.uint8 else region
        if u8.max() > u8.min():
            _, u8 = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        try:
            return pytesseract.image_to_string(u8, config=f'--psm {psm} -l eng')
        except Exception:
            return ''

    @staticmethod
    def _parse(text: str, source: str, base_conf: float) -> list[dict]:
        results = []
        for m in re.finditer(r'(?<!\d)(\d+\.?\d*)\s*(µm|nm|mm|um)',
                             text, re.IGNORECASE):
            unit = m.group(2).lower().replace('μ', 'u').replace('µ', 'u')
            unit = {'um': 'µm', 'nm': 'nm', 'mm': 'mm'}.get(unit, 'µm')
            val = float(m.group(1))
            if unit == 'mm' and val < 0.5: continue
            conf = base_conf * (0.4 if unit == 'mm' else 1.0)
            results.append({'value': val, 'unit': unit, 'mag': None,
                            'source': source, 'confidence': conf})
        # Magnification
        m = re.search(r'[xX×]\s*(\d+[.,]?\d*)\s*([kK])?', text)
        if m:
            mag = int(float(m.group(1).replace(',', '')))
            if m.group(2): mag *= 1000
            for r in results: r['mag'] = mag
        return results

    @staticmethod
    def detect_graphical(pixels: np.ndarray,
                         data_bar_info: dict = None) -> dict | None:
        """检测微区图底部最稳定的水平亮条（支持虚线标尺）。"""
        h, w = pixels.shape
        u8 = _to_uint8(pixels)
        bl = min(h, (data_bar_info or {}).get('bottom_y', h) + 15)
        y0 = max(0, int(bl - h * 0.22))
        roi = u8[y0:bl, :]
        rh, rw = roi.shape

        # 收集符合条件的行
        rows = []
        for y in range(rh):
            bright = roi[y, :] > 150
            cnt = np.sum(bright)
            if cnt < 15: continue
            cols = np.where(bright)[0]
            span = cols[-1] - cols[0]
            if 20 <= cnt <= 80 and 100 < span < rw * 0.7 and cols[0] > 10:
                rows.append((y, cnt, span, cols[0], cols[-1]))

        if len(rows) < 6: return None

        # 找 span 最稳定的最长连续段
        best_len, best_i = 0, 0
        for i in range(len(rows)):
            for j in range(i + 6, len(rows) + 1):
                if j - i > 1 and rows[j-1][0] - rows[i][0] > j - i + 2: break
                sp = [r[2] for r in rows[i:j]]
                if max(sp) - min(sp) < 50 and j - i > best_len:
                    best_len, best_i = j - i, i

        if best_len < 6: return None

        run = rows[best_i:best_i + best_len]
        y0_r, y1_r = run[0][0], run[-1][0]
        x0_r = min(r[3] for r in run)
        x1_r = max(r[4] for r in run)
        bw, bh = x1_r - x0_r + 1, y1_r - y0_r + 1

        # 尝试 OCR 标尺旁文字
        tx = roi[max(0, y0_r - 30):min(rh, y1_r + 30),
                 max(0, x0_r - 20):min(rw, x1_r + 100)]
        label = ScaleBarExtractor._ocr(tx, psm=7).strip()
        vm = re.search(r'(\d+\.?\d*)\s*(µm|nm|mm|um)', label)

        return {
            'pixel_length': int(bw),
            'bar_bbox': (int(x0_r), int(y0 + y0_r), int(bw), int(bh)),
            'label': label,
            'value': float(vm.group(1)) if vm else None,
            'unit': vm.group(2) if vm else 'µm',
            'source': 'graphical',
            'confidence': 0.80 if vm else 0.55,
        }

    @staticmethod
    def ocr_micrograph_bottom(pixels, data_bar_info) -> list[dict]:
        h = pixels.shape[0]
        by = data_bar_info.get('bottom_y', h)
        y0 = max(0, int(by - h * 0.08))
        text = ScaleBarExtractor._ocr(pixels[y0:by, :], psm=6)
        return ScaleBarExtractor._parse(text, 'ocr_micrograph', 0.80)

    @staticmethod
    def ocr_data_bar(pixels, data_bar_info) -> dict:
        h = pixels.shape[0]
        by = data_bar_info.get('bottom_y', h)
        if h - by < 15: return {'mag': None, 'raw_text': ''}
        text = ScaleBarExtractor._ocr(pixels[by:h, :], psm=6)
        mag = None
        m = re.search(r'[xX×]\s*(\d+[.,]?\d*)\s*([kK])?', text)
        if m:
            mag = int(float(m.group(1).replace(',', '')))
            if m.group(2): mag *= 1000
        return {'mag': mag, 'raw_text': text.strip()}

    @classmethod
    def extract(cls, pixels, data_bar_info, manual=None) -> dict:
        """统一入口：返回 {value, unit, pixel_length, source, confidence, mag,
           needs_confirmation, raw_databar_text}"""
        if manual:
            return {**manual, 'source': 'manual', 'confidence': 1.0,
                    'pixel_length': manual.get('pixel_length', 0),
                    'needs_confirmation': False, 'mag': None, 'raw_databar_text': ''}

        graphic = cls.detect_graphical(pixels, data_bar_info)
        px = graphic['pixel_length'] if graphic else 0
        mc = cls.ocr_micrograph_bottom(pixels, data_bar_info)
        dbi = cls.ocr_data_bar(pixels, data_bar_info)
        mag = dbi.get('mag')

        if graphic and graphic.get('value'):
            return {**graphic, 'pixel_length': px, 'mag': mag,
                    'needs_confirmation': graphic['confidence'] < 0.70,
                    'raw_databar_text': dbi.get('raw_text', '')}
        if mc:
            best = max(mc, key=lambda c: c['confidence'])
            return {**best, 'pixel_length': px, 'mag': mag,
                    'needs_confirmation': best['confidence'] < 0.70,
                    'raw_databar_text': dbi.get('raw_text', '')}
        if graphic and px > 0:
            return {'value': None, 'unit': 'µm', 'pixel_length': px,
                    'source': 'graphical', 'confidence': 0.45, 'mag': mag,
                    'needs_confirmation': True,
                    'raw_databar_text': dbi.get('raw_text', '')}
        return {'value': None, 'unit': 'µm', 'pixel_length': 0,
                'source': 'none', 'confidence': 0.0, 'mag': mag,
                'needs_confirmation': True,
                'raw_databar_text': dbi.get('raw_text', '')}


# ═══════════════════════════════════════════════════════
# 5. ScaleBarRenderer
# ═══════════════════════════════════════════════════════
class ScaleBarRenderer:
    """PIL 渲染标尺（支持 μm），纯白无边框，文字在上方"""

    @staticmethod
    def render(pixels: np.ndarray, scale_info: dict,
               config: dict = None) -> np.ndarray:
        cfg = config or DEFAULT_CONFIG["scale_bar"]["rendering"]
        h, w = pixels.shape
        pil_img = Image.fromarray(_to_uint8(pixels)).convert('RGB')
        draw = ImageDraw.Draw(pil_img)

        margin = max(int(min(h, w) * cfg["margin_pct"] / 100), 8)
        value = scale_info.get('value')
        unit = scale_info.get('unit', 'µm')
        orig_px = scale_info.get('pixel_length', 0)
        is_manual = scale_info.get('source') == 'manual'

        # Bar dimensions
        if value and orig_px > 0:
            if is_manual:
                bar_w, display_val = max(orig_px, 30), value
            else:
                scale = orig_px / value
                target = int(w * cfg["bar_width_pct"] / 100) / scale
                for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
                    if s >= target: target = s; break
                bar_w, display_val = max(int(target * scale), 40), target
        elif orig_px > 0:
            bar_w, display_val = max(orig_px, 30), value
        else:
            bar_w, display_val = int(w * cfg["bar_width_pct"] / 100), value

        bar_h = max(cfg["bar_height_px"], 4)
        if "bottom-right" in cfg.get("position", ""):
            x0, y_base = w - margin - bar_w, h - margin - bar_h
        elif "bottom-left" in cfg.get("position", ""):
            x0, y_base = margin, h - margin - bar_h
        else:
            x0, y_base = margin, margin + 20

        # Label
        label = (f'? {unit}' if display_val is None else
                 f'{display_val} {unit}' if cfg.get("show_unit", True) else str(display_val))

        # Font
        font_size = cfg.get("font_size", 32)
        try:
            font = ImageFont.truetype('segoeui.ttf', font_size)
        except Exception:
            try:
                font = ImageFont.truetype('arial.ttf', font_size)
            except Exception:
                font = ImageFont.load_default()

        bb = draw.textbbox((0, 0), label, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = x0 + (bar_w - tw) // 2
        ty = y_base - th - max(6, int(font_size * 0.3))

        bar_color = tuple(cfg["color"])
        draw.text((tx + 1, ty + 1), label, fill=(0, 0, 0), font=font)
        draw.text((tx, ty), label, fill=bar_color, font=font)
        draw.rectangle([x0, y_base, x0 + bar_w, y_base + bar_h], fill=bar_color)

        return np.clip(np.array(pil_img.convert('L')).astype(np.float64) / 255.0, 0, 1)


# ═══════════════════════════════════════════════════════
# 6. SEMProcessor（门面）
# ═══════════════════════════════════════════════════════
class SEMProcessor:
    """编排流水线。通过 self.stages 列表扩展/禁用阶段。"""

    def __init__(self, config: dict = None):
        self.config = config or DEFAULT_CONFIG
        self.log: list[str] = []
        self.stages: list[tuple[str, Callable, bool]] = [
            ("crop",     self._s_crop,     True),
            ("inpaint",  self._s_inpaint,  True),
            ("enhance",  self._s_enhance,  True),
            ("scalebar", self._s_scalebar, True),
        ]

    # ── 阶段实现 ──────────────────────────────────────
    def _s_crop(self, d: dict) -> dict:
        p = d['pixels']
        d['data_bar_info'] = Cropper.detect_data_bar(p)
        d['border_info'] = Cropper.detect_black_borders(p)
        g = ScaleBarExtractor.detect_graphical(p, d.get('data_bar_info'))
        if g: d['old_bar_bbox'] = g.get('bar_bbox')
        d['pixels'] = Cropper.crop(p, d['data_bar_info'], d['border_info'])
        db = d['data_bar_info']; bb = d['border_info']
        self.log.append(f"裁剪: 底部={db['bottom_y']}px, "
                        f"黑边 L{bb['left']}R{bb['right']}T{bb['top']}B{bb['bottom']}")
        return d

    def _s_inpaint(self, d: dict) -> dict:
        bbox = d.get('old_bar_bbox')
        if bbox:
            top = max(d['border_info']['top'], d['data_bar_info']['top_y'])
            left = d['border_info']['left']
            adj = (bbox[0] - left, bbox[1] - top, bbox[2], bbox[3])
            d['pixels'] = Cropper.inpaint_bar(d['pixels'], adj)
            self.log.append(f"移除原图标尺: {adj[0]},{adj[1]} {adj[2]}x{adj[3]}px")
        return d

    def _s_enhance(self, d: dict) -> dict:
        cfg = self.config.get("enhance", {})
        names = {"percentile_stretch": "拉伸", "clahe": "CLAHE",
                 "denoise": "去噪", "unsharp_mask": "锐化"}
        active = [n for k, n in names.items()
                  if cfg.get(k, {}).get("enabled", False)]
        d['pixels'] = Enhancer.enhance(d['pixels'], cfg)
        if active: self.log.append(f"增强: {', '.join(active)}")
        return d

    def _s_scalebar(self, d: dict) -> dict:
        si = ScaleBarExtractor.extract(
            d.get('original_pixels', d['pixels']),
            d.get('data_bar_info', {}),
            manual=d.get('manual_scale'))
        d['scale_info'] = si
        if si['source'] != 'none':
            d['pixels'] = ScaleBarRenderer.render(d['pixels'], si)
            if si.get('needs_confirmation'):
                self.log.append(f"标尺: 检测到线段 {si.get('pixel_length', 0)}px, "
                                f"放大 x{si.get('mag', '?')} — 需确认标尺值")
            else:
                self.log.append(f"标尺: {si.get('value','?')} {si.get('unit','µm')} "
                                f"({si['source']}, {si['confidence']:.2f})")
        else:
            self.log.append("标尺: 未检测到，跳过")
        return d

    # ── 公共接口 ──────────────────────────────────────
    def process_one(self, path: str | Path,
                    manual_scale: dict = None) -> dict:
        self.log = []
        d = ImageIO.load(path)
        d['original_pixels'] = d['pixels'].copy()
        if manual_scale: d['manual_scale'] = manual_scale
        for name, fn, enabled in self.stages:
            if not enabled: self.log.append(f"跳过: {name}"); continue
            try: d = fn(d)
            except Exception as e: self.log.append(f"阶段 [{name}] 出错: {e}")
        return d

    def process_batch(self, paths, output_dir, scale_info=None,
                      on_progress=None) -> list[dict]:
        output_dir = Path(output_dir)
        results = []
        for i, p in enumerate(paths):
            if on_progress: on_progress(i, len(paths), Path(p).name)
            try:
                r = self.process_one(p, manual_scale=scale_info)
                out = output_dir / f'{Path(p).stem}.tif'
                ImageIO.save(r['pixels'], out,
                             bit_depth=self.config["output"]["tif_bit_depth"])
                results.append({**r, 'status': 'ok'})
            except Exception as e:
                self.log.append(f"失败 [{p}]: {e}")
                results.append({'path': Path(p), 'status': 'error', 'error': str(e)})
        return results

    def generate_preview(self, data: dict, path: str | Path):
        orig, proc = data.get('original_pixels', data['pixels']), data['pixels']
        mh = max(orig.shape[0], proc.shape[0])
        def pad(img, h):
            if img.shape[0] == h: return img
            p = np.zeros((h, img.shape[1]), dtype=img.dtype)
            p[:img.shape[0], :] = img; return p
        ImageIO.save(np.hstack([pad(orig, mh), pad(proc, mh)]), path, bit_depth=8)
        return Path(path)

    def summary(self) -> str: return "\n".join(self.log)


# ═══════════════════════════════════════════════════════
# 便捷函数
# ═══════════════════════════════════════════════════════
def quick_process(input_dir, output_dir=None,
                  scale_value=None, scale_unit="µm", scale_pixels=0):
    """一行批量处理。返回结果列表。"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) if output_dir else input_dir / 'processed'
    exts = {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp'}
    paths = sorted(p for p in input_dir.iterdir()
                   if p.suffix.lower() in exts and p.is_file())
    if not paths: raise FileNotFoundError(f"未找到图片: {input_dir}")

    ms = {'value': scale_value, 'unit': scale_unit,
          'pixel_length': scale_pixels} if scale_value else None
    proc = SEMProcessor()
    results = proc.process_batch(paths, output_dir, scale_info=ms)

    # Log
    lp = output_dir / f'log_{datetime.now():%Y%m%d_%H%M%S}.json'
    lp.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        'input': str(input_dir), 'total': len(results),
        'success': sum(1 for r in results if r['status'] == 'ok'),
        'log': proc.log,
        'results': [{'file': str(r.get('path', '')), 'status': r['status'],
                      'scale': {k: _np_val(v) for k, v in r.get('scale_info', {}).items()
                                if k != 'pixels'}} for r in results],
    }
    with open(lp, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"完成: {summary['success']}/{summary['total']} → {output_dir}")
    return results

def extract_archive(archive_path, output_dir=None):
    """解压 zip/rar/7z，返回图片目录。"""
    archive_path = Path(archive_path)
    out = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix='sem_'))
    out.mkdir(parents=True, exist_ok=True)
    s = archive_path.suffix.lower()
    if s == '.zip':
        with zipfile.ZipFile(archive_path) as z: z.extractall(out)
    elif s in ('.rar', '.7z'):
        try:
            import patoolib
            patoolib.extract_archive(str(archive_path), outdir=str(out))
        except ImportError:
            raise RuntimeError('RAR/7Z 需要: pip install patool')
    else:
        raise ValueError(f'不支持: {s}')
    exts = {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp'}
    cnt = sum(1 for p in out.rglob('*') if p.suffix.lower() in exts)
    print(f'解压: {cnt} 张 → {out}')
    return out


if __name__ == '__main__':
    print("SEM Processor OK")
    print(f"  tifffile={'OK' if HAS_TIFFFILE else 'NO'} "
          f"tesseract={'OK' if HAS_TESSERACT else 'NO'}")
    print("  ImageIO Cropper Enhancer ScaleBarExtractor "
          "ScaleBarRenderer SEMProcessor quick_process extract_archive")
