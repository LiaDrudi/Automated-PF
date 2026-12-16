#!/usr/bin/env python3
"""
Particle detection on optical images (dark or bright field).

Pipeline:
  0. (mosaic) finds the seams between tiles and processes every tile
     separately: background and noise are estimated PER TILE
  1. background correction (robust polynomial surface, per Lab channel)
  2. contrast map: colour distance from the local background (dE),
     expressed in sigma units (z-score) of each tile
  3. hysteresis threshold on the z map (thresholds in sigma: k_low / k_high)
  4. morphology (open, close, fill holes, optional watershed)
  5. filters: edge, area, circularity, solidity, contrast
  6. export: CSV, mask, overlay

Usage:
  python particle_detect.py image.jpg --um-per-px 0.25
  python particle_detect.py image.jpg --k-low 4 --k-high 6 --min-area-um2 5
  python particle_detect.py mosaic.tif --tiles 3x3 --um-per-px 0.25   (rows x columns)

Supported formats: TIFF/TIF (8 and 16 bit, RGB, RGBA, grayscale,
multipage = first page), JPG/JPEG, PNG.

Output (mask, overlay): saved with the SAME format as the input, same pixel
dimensions, same bit depth (8/16) and, where possible, the same resolution
(DPI / pixels per cm), ICC colour profile and EXIF.

Dependencies: numpy scipy scikit-image opencv-python tifffile pillow
"""
import argparse, csv, os, sys, time
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage import color, measure, morphology, segmentation
from skimage.filters import apply_hysteresis_threshold


class Progress:
    """
    Global progress bar with elapsed time and estimated remaining time (ETA).
    Every stage has a weight; inside a stage the completed fraction can be
    updated. No external dependencies.
    """
    STAGES = [("Loading image", 3), ("Finding seams", 2),
              ("Processing tiles", 75), ("Threshold", 2),
              ("Morphology", 5), ("Labeling", 2),
              ("Measuring particles", 6), ("Saving", 5)]

    def __init__(self, enabled=True, width=28):
        self.enabled = enabled
        self.width = width
        self.t0 = time.time()
        self.weights = dict(self.STAGES)
        self.total = float(sum(self.weights.values()))
        self.done = 0.0
        self.cur = None
        self.cur_w = 0.0
        self.cur_t0 = self.t0
        self.times = []
        self.tty = sys.stdout.isatty()
        self._last = 0.0

    @staticmethod
    def _fmt(sec):
        sec = int(max(0, sec))
        return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 \
            else f"{sec // 60:02d}:{sec % 60:02d}"

    def start(self, name):
        self._close_stage()
        self.cur = name
        self.cur_w = self.weights.get(name, 1)
        self.cur_t0 = time.time()
        self.update(0.0, force=True)

    def _close_stage(self):
        if self.cur is not None:
            self.times.append((self.cur, time.time() - self.cur_t0))
            self.done += self.cur_w
            self.cur = None

    def update(self, frac=0.0, extra="", force=False):
        if not self.enabled:
            return
        now = time.time()
        if not force and now - self._last < 0.2 and frac < 1.0:
            return
        self._last = now
        overall = min(1.0, (self.done + self.cur_w * min(max(frac, 0), 1)) / self.total)
        el = now - self.t0
        eta = (el / overall - el) if overall > 0.03 else None
        self._emit(overall, el, eta, extra, force)

    def _emit(self, overall, el, eta, extra, force):
        """Terminal rendering (subclasses can override it, e.g. for Streamlit)."""
        filled = int(self.width * overall)
        bar = "#" * filled + "-" * (self.width - filled)
        eta_txt = f"ETA {self._fmt(eta)}" if eta is not None else "ETA --:--"
        line = (f"[{bar}] {overall * 100:5.1f}%  elapsed {self._fmt(el)}  "
                f"{eta_txt}  | {self.cur or ''} {extra}")
        if self.tty:
            sys.stdout.write("\r" + line[:118].ljust(118))
            sys.stdout.flush()
        elif force:                       # redirected output: one line per stage
            print(line)

    def close(self):
        self._close_stage()
        if self.enabled:
            self._finish(time.time() - self.t0)

    def _finish(self, el):
        bar = "#" * self.width
        if self.tty:
            sys.stdout.write("\r" + f"[{bar}] 100.0%  completed in {self._fmt(el)}".ljust(118) + "\n")
        else:
            print(f"[{bar}] 100.0%  completed in {self._fmt(el)}")
        print("time per stage: " + ", ".join(f"{n} {self._fmt(t)}" for n, t in self.times))


def _normalize(arr):
    """Bring any array to (H, W, 3) keeping the original dtype."""
    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
        arr = np.moveaxis(arr, 0, -1)          # channels-first -> channels-last
    gray = arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] <= 2)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    elif arr.shape[2] == 2:                    # gray + alpha
        arr = np.concatenate([arr[..., :1]] * 3, -1)
    elif arr.shape[2] >= 4:
        arr = arr[..., :3]                     # drop alpha / extra channels
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise SystemExit(f"Unsupported format: shape={arr.shape}")
    return np.ascontiguousarray(arr), gray


def _to_uint8(arr):
    """LINEAR conversion to 8 bit (no contrast stretching)."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return (arr / 257.0).round().astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        a = arr.astype(np.float64)
        top = 1.0 if a.max() <= 1.0 else a.max()
        return (np.clip(a / top, 0, 1) * 255).round().astype(np.uint8)
    raise SystemExit(f"Unsupported dtype: {arr.dtype}")


def load_image(path, page=0):
    """
    Reads TIFF/TIF, JPG/JPEG, PNG. Returns (rgb8, meta):
      rgb8 : uint8 (H, W, 3), used for processing
      meta : format/extension, original dtype and size, resolution
             (DPI or pixels per cm), ICC profile, EXIF and the original array
             'orig' (same dtype as the file) used for the overlay, so the
             pixels outside the contours stay identical to the input.
    The 16 bit -> 8 bit conversion is linear over the whole dtype range.
    """
    ext = os.path.splitext(path)[1]
    meta = dict(path=path, ext=ext, resolution=None, res_unit=None, dpi=None,
                icc=None, exif=None, compressed=False, src_gray=False)
    low = ext.lower()
    if low in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(path) as tf:
            if len(tf.pages) > 1:
                print(f"note: multipage TIFF ({len(tf.pages)} pages), "
                      f"using page {page}")
            pg = tf.pages[page]
            arr = pg.asarray()
            xr, yr = pg.tags.get("XResolution"), pg.tags.get("YResolution")
            ru = pg.tags.get("ResolutionUnit")
            if xr is not None and yr is not None:
                rat = lambda v: v[0] / v[1] if isinstance(v, tuple) else float(v)
                meta["resolution"] = (rat(xr.value), rat(yr.value))
                meta["res_unit"] = int(ru.value) if ru is not None else 2
            icc = pg.tags.get("InterColorProfile")
            if icc is not None:
                meta["icc"] = bytes(icc.value)
            meta["compressed"] = int(pg.compression) != 1
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            meta["dpi"] = im.info.get("dpi")
            meta["icc"] = im.info.get("icc_profile")
            meta["exif"] = im.info.get("exif")
            if low != ".png":
                arr = np.array(im.convert("RGB") if im.mode not in ("L",) else im)
            else:
                arr = None
        if low == ".png":                      # cv2 also handles 16-bit PNGs
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise SystemExit(f"Cannot read {path}")
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[..., [2, 1, 0] + list(range(3, arr.shape[2]))]
    orig, meta["src_gray"] = _normalize(arr)
    meta["src_dtype"] = str(orig.dtype)
    meta["height"], meta["width"] = orig.shape[:2]
    meta["orig"] = orig
    return _to_uint8(orig), meta


def load_rgb(path, page=0):
    """Shortcut: only the uint8 RGB array (for notebook use)."""
    return load_image(path, page)[0]


def calibration_from_meta(meta):
    """um/px derived from the file resolution, if present and plausible."""
    if meta.get("resolution") and meta.get("res_unit") in (2, 3):
        xres = meta["resolution"][0]
        if xres > 0:
            return (25400.0 if meta["res_unit"] == 2 else 10000.0) / xres
    if meta.get("dpi"):
        return 25400.0 / float(meta["dpi"][0])
    return None


def make_overlay(meta, rgb8, keep, color=(0, 1, 1)):
    """Overlay with the contours, in the SAME dtype as the input (8/16 bit)."""
    orig = meta["orig"]
    if orig.dtype in (np.uint8, np.uint16):
        ov, top = orig.copy(), (255 if orig.dtype == np.uint8 else 65535)
    else:
        ov, top = rgb8.copy(), 255
    cnts, _ = cv2.findContours(keep.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts, -1, tuple(int(c * top) for c in color), 1)
    return ov


def make_mask(meta, keep, mode="same", invert=False):
    """
    Mask with particles = maximum value, background = 0 (or the opposite with
    invert). Same dtype as the input (0/255 or 0/65535).
      mode='same'   : same number of channels as the input (RGB -> 3 channels,
                      grayscale -> 1 channel), so the file is "equal" to the image
      mode='binary' : a single channel (smaller file)
    """
    top = 65535 if meta["orig"].dtype == np.uint16 else 255
    dt = np.uint16 if top == 65535 else np.uint8
    m = (~keep if invert else keep).astype(dt) * dt(top)
    if mode == "same" and not meta["src_gray"]:
        m = np.stack([m, m, m], -1)
    return m


def describe_file(path):
    """Reads ONLY the file header (without loading the pixels)."""
    low = os.path.splitext(path)[1].lower()
    d = dict(file=os.path.basename(path), format=low.lstrip(".").upper())
    if low in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(path) as tf:
            pg = tf.pages[0]
            sh = pg.shape
            d.update(width=sh[1], height=sh[0],
                     channels=sh[2] if len(sh) > 2 else 1, dtype=str(pg.dtype))
            xr, ru = pg.tags.get("XResolution"), pg.tags.get("ResolutionUnit")
            d["resolution"] = (xr.value[0] / xr.value[1] if isinstance(xr.value, tuple)
                               else float(xr.value)) if xr is not None else None
            # missing tag = inch (2), as per the TIFF specification
            d["unit"] = int(ru.value) if ru is not None else (2 if xr is not None else None)
            d["icc"] = pg.tags.get("InterColorProfile") is not None
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            d.update(width=im.size[0], height=im.size[1],
                     channels={"L": 1, "I;16": 1, "RGB": 3, "RGBA": 4}.get(im.mode, 3),
                     dtype="uint16" if im.mode.startswith("I;16") else "uint8")
            d["resolution"] = im.info.get("dpi", (None,))[0]
            d["unit"] = "dpi" if im.info.get("dpi") else None
            d["icc"] = bool(im.info.get("icc_profile"))
    return d


def compare_table(src, out):
    """Input/mask comparison as a list of (parameter, input, mask, equal)."""
    a, b = describe_file(src), describe_file(out)
    table = []
    for key, label in (("format", "format"), ("width", "width px"),
                       ("height", "height px"), ("channels", "channels"),
                       ("dtype", "bit depth"), ("resolution", "resolution"),
                       ("unit", "resolution unit"), ("icc", "ICC profile")):
        va, vb = a.get(key), b.get(key)
        same = (va == vb) or (isinstance(va, float) and isinstance(vb, float)
                              and abs(va - vb) < 1e-3 * max(abs(va), 1))
        table.append((label, va, vb, bool(same)))
    return table


def compare_files(src, out):
    """Input/mask comparison; returns (text rows, all_ok)."""
    table = compare_table(src, out)
    rows = [f"  {l:<16} {str(va):<10} {str(vb):<10} {'OK' if same else 'DIFFERENT'}"
            for l, va, vb, same in table]
    return rows, all(t[3] for t in table)


def save_like_input(stem, arr, meta):
    """
    Saves `arr` with the same format as the input file (same extension) and,
    where the format allows it, the same metadata:
      TIFF : resolution + unit, ICC profile, compression (yes / no), automatic
             BigTIFF for very large files
      JPEG : DPI, ICC profile, EXIF, quality 100 without chroma subsampling
      PNG  : DPI, ICC profile
    The pixel dimensions are always equal to the input.
    Returns the path written.
    """
    ext = meta["ext"]
    low = ext.lower()
    meta = dict(meta)
    if arr.ndim == 2:                          # an RGB profile does not apply to grayscale
        meta["icc"] = None
    if low in (".tif", ".tiff"):
        import tifffile
        path = stem + ext
        kw = {}
        if meta["resolution"]:
            kw["resolution"] = meta["resolution"]
            kw["resolutionunit"] = meta["res_unit"] or 2
        tags = [(34675, 7, len(meta["icc"]), meta["icc"], True)] if meta["icc"] else None
        tifffile.imwrite(path, arr, photometric="rgb" if arr.ndim == 3 else "minisblack",
                         compression="zlib" if meta["compressed"] else None,
                         bigtiff=arr.nbytes > 2 ** 31, extratags=tags, **kw)
    elif low in (".jpg", ".jpeg"):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        path = stem + ext
        kw = dict(quality=100, subsampling=0)
        if meta["dpi"]:
            kw["dpi"] = tuple(float(v) for v in meta["dpi"])
        if meta["icc"]:
            kw["icc_profile"] = meta["icc"]
        if meta["exif"]:
            kw["exif"] = meta["exif"]
        Image.fromarray(arr).save(path, "JPEG", **kw)
    else:                                      # PNG and others -> PNG
        path = stem + ".png"
        if arr.dtype == np.uint16 and arr.ndim == 3:
            cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        else:
            from PIL import Image
            kw = {}
            if meta["dpi"]:
                kw["dpi"] = tuple(float(v) for v in meta["dpi"])
            if meta["icc"]:
                kw["icc_profile"] = meta["icc"]
            Image.fromarray(arr).save(path, "PNG", **kw)
    return path


def find_seams(gray, n, axis, window_frac=0.15):
    """
    Looks for the (n-1) seams between tiles along `axis` (0 = rows, 1 = columns).
    Starts from the equal division and searches, within +-window_frac of the
    TILE SIZE, for the maximum of the mean gradient perpendicular to the seam.
    Returns the seam positions (px).
    """
    if n <= 1:
        return []
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    prof = np.abs(np.diff(g, axis=axis)).mean(axis=1 - axis)
    size = g.shape[axis]
    win = int(size / n * window_frac)
    out = []
    for i in range(1, n):
        e = int(round(size * i / n))
        lo, hi = max(1, e - win), min(size - 1, e + win)
        out.append(lo + int(np.argmax(prof[lo:hi])) + 1)
    return out


def tile_bounds(size, seams):
    return [0] + list(seams) + [size]


def poly_background(ch, order=3, scale=4, clip=2.5, iters=6):
    """
    Background = 2D polynomial surface of order `order`, fitted robustly
    (iterative clipping) so that bright and dark particles do not influence
    the fit. It follows the vignetting of the single tile.
    """
    h, w = ch.shape
    small = cv2.resize(ch.astype(np.float32), (max(8, w // scale), max(8, h // scale)),
                       interpolation=cv2.INTER_AREA)
    sh, sw = small.shape

    def design(yy, xx):
        cols = [(xx ** i) * (yy ** j) for i in range(order + 1)
                for j in range(order + 1 - i)]
        return np.stack(cols, -1)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64)
    yy = yy / (sh - 1) * 2 - 1
    xx = xx / (sw - 1) * 2 - 1
    A = design(yy, xx).reshape(-1, (order + 1) * (order + 2) // 2)
    b = small.astype(np.float64).ravel()
    use = np.ones_like(b, bool)
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[use], b[use], rcond=None)
        res = b - A @ coef
        sig = 1.4826 * np.median(np.abs(res[use] - np.median(res[use]))) + 1e-9
        use = np.abs(res) < clip * sig
        if use.sum() < A.shape[1] * 4:
            break
    Y, X = np.mgrid[0:h, 0:w].astype(np.float64)
    Y = Y / (h - 1) * 2 - 1
    X = X / (w - 1) * 2 - 1
    full = design(Y, X).reshape(-1, A.shape[1]) @ coef
    return full.reshape(h, w).astype(np.float32)


def median_background(channel, window_px=400, scale=4, smooth=10):
    """Alternative background: median on a downscaled image (window in original px)."""
    h, w = channel.shape
    small = cv2.resize(channel.astype(np.float32), (max(8, w // scale), max(8, h // scale)),
                       interpolation=cv2.INTER_AREA)
    lo, rng = small.min(), np.ptp(small) + 1e-6
    u8 = ((small - lo) / rng * 255).astype(np.uint8)
    k = int(window_px / scale) | 1
    k = min(k, (min(small.shape) // 2) * 2 - 1)
    med = cv2.medianBlur(u8, max(k, 3)).astype(np.float32) / 255 * rng + lo
    med = cv2.GaussianBlur(med, (0, 0), smooth / scale * 2)
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_CUBIC)


def tile_zmap(tile_rgb, mode, background, sigma, bg_method, bg_order, bg_window):
    """Contrast map of a single tile, in sigma units (z-score)."""
    bgf = (lambda c: poly_background(c, bg_order)) if bg_method == "poly" \
        else (lambda c: median_background(c, bg_window))
    if mode == "deltaE":
        lab = color.rgb2lab(tile_rgb)
        bg = np.stack([bgf(lab[..., i]) for i in range(3)], -1)
        d = np.sqrt(((lab - bg) ** 2).sum(-1))
    elif mode == "max_rgb":
        g = tile_rgb.max(axis=2).astype(np.float32)
        d = g - bgf(g)
        if background == "light":
            d = -d
    else:
        raise ValueError(mode)
    d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), sigma) if sigma > 0 else d
    med = np.median(d)
    sig = 1.4826 * np.median(np.abs(d - med)) + 1e-9
    return (d - med) / sig, med, sig


def remove_seam_lines(mask, seams_y, seams_x, band=20, min_len=100, thick=25):
    """
    Removes from the mask the thin lines along the seams, created by the
    misalignment between tiles (typically 5-20 px wide and hundreds of px
    long). A line is a stretch at least `min_len` px long, within `band` px
    of a seam, that does NOT belong to a structure wider than `thick` px:
    real particles and the parts of a particle straddling a seam stay intact.
    """
    m = mask.astype(np.uint8)
    H, W = m.shape
    removed = 0

    def strip_clean(strip):
        # strip: (length, width); lines = long parts along axis 0
        along = cv2.morphologyEx(strip, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len)))
        wide = cv2.morphologyEx(strip, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (thick, 1)))
        wide = cv2.dilate(wide, np.ones((3, 3), np.uint8))
        return along & (1 - wide)

    for x in seams_x:
        x0, x1 = max(0, x - band - thick), min(W, x + band + thick + 1)
        strip = m[:, x0:x1]
        line = strip_clean(strip)
        line = cv2.dilate(line, np.ones((1, 3), np.uint8)) & strip
        removed += int(line.sum()); strip[line > 0] = 0
    for y in seams_y:
        y0, y1 = max(0, y - band - thick), min(H, y + band + thick + 1)
        strip = np.ascontiguousarray(m[y0:y1, :].T)      # transposed
        line = strip_clean(strip)
        line = cv2.dilate(line, np.ones((1, 3), np.uint8)) & strip
        removed += int(line.sum()); strip[line > 0] = 0
        m[y0:y1, :] = strip.T
    return m.astype(bool), removed


def detect(rgb, k_low=4.0, k_high=6.0, sigma=1.0, mode="deltaE",
           background="dark", open_px=1, close_px=1, fill=True,
           separate=False, edge=20, tiles=(1, 1), seams_y=None, seams_x=None,
           auto_seams=True, bg_method="poly", bg_order=3, bg_window=400,
           seam_margin=0, drop_seam_lines=True, seam_line_width=25,
           progress=None):
    """
    tiles = (rows, columns) of the mosaic. If auto_seams, the seams are searched
    automatically; seams_y / seams_x (lists of px) set them by hand.
    Returns (labels, zmap, info). The z map is in sigma units per tile.
    """
    P = progress or Progress(enabled=False)
    H, W = rgb.shape[:2]
    nr, nc = tiles
    P.start("Finding seams")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if seams_y is None:
        seams_y = find_seams(gray, nr, 0) if auto_seams else \
            [int(round(H * i / nr)) for i in range(1, nr)]
    if seams_x is None:
        seams_x = find_seams(gray, nc, 1) if auto_seams else \
            [int(round(W * i / nc)) for i in range(1, nc)]
    ys, xs = tile_bounds(H, seams_y), tile_bounds(W, seams_x)

    z = np.zeros((H, W), np.float32)
    stats = []
    P.start("Processing tiles")
    ntot = (len(ys) - 1) * (len(xs) - 1)
    for i in range(len(ys) - 1):
        for j in range(len(xs) - 1):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            zt, med, sig = tile_zmap(rgb[sl], mode, background, sigma,
                                     bg_method, bg_order, bg_window)
            z[sl] = zt
            stats.append(dict(tile=(i, j), median=float(med), sigma=float(sig)))
            P.update(len(stats) / ntot, f"tile {len(stats)}/{ntot}")

    if seam_margin:  # zero the contrast in the band around the seams
        for y in seams_y:
            z[max(0, y - seam_margin):y + seam_margin] = 0
        for x in seams_x:
            z[:, max(0, x - seam_margin):x + seam_margin] = 0

    P.start("Threshold")
    mask = apply_hysteresis_threshold(z, k_low, k_high)
    removed = 0
    if drop_seam_lines and (seams_x or seams_y):
        mask, removed = remove_seam_lines(mask, seams_y, seams_x,
                                          thick=seam_line_width)
    P.start("Morphology")
    if open_px:
        mask = morphology.opening(mask, morphology.disk(open_px))
    if close_px:
        mask = morphology.closing(mask, morphology.disk(close_px))
    if fill:
        mask = ndi.binary_fill_holes(mask)

    P.start("Labeling")
    if separate:  # watershed for touching particles
        dist = ndi.distance_transform_edt(mask)
        peaks = measure.label(morphology.h_maxima(dist, 1.0))
        labels = segmentation.watershed(-dist, peaks, mask=mask)
    else:
        labels = measure.label(mask)

    if edge:  # remove objects touching the border of the WHOLE image
        border = np.zeros_like(labels, bool)
        border[:edge, :] = border[-edge:, :] = True
        border[:, :edge] = border[:, -edge:] = True
        bad = np.unique(labels[border])
        lut = np.ones(labels.max() + 1, labels.dtype)
        lut[bad] = 0
        lut[0] = 0
        labels = labels * lut[labels]
    info = dict(seam_line_px=removed, thr_low=k_low, thr_high=k_high, seams_y=list(seams_y),
                seams_x=list(seams_x), tiles=stats)
    return labels, z, info


def measure_particles(labels, cm, rgb, um_per_px=None, progress=None):
    rows = []
    props = measure.regionprops(labels, intensity_image=cm)
    n = len(props)
    for k, p in enumerate(props):
        if progress is not None and k % 50 == 0:
            progress.update(k / max(n, 1), f"{k}/{n} objects")
        per = p.perimeter if p.perimeter > 0 else 1
        r = dict(
            id=p.label,
            x_px=round(p.centroid[1], 1), y_px=round(p.centroid[0], 1),
            area_px=int(p.area),
            diam_px=round(p.equivalent_diameter_area, 2),
            circularity=round(min(1.0, 4 * np.pi * p.area / per ** 2), 3),
            solidity=round(p.solidity, 3),
            ellipse_ratio=round(p.axis_major_length /
                                max(p.axis_minor_length, 1e-6), 2),
            contrast_mean=round(p.intensity_mean, 2),
            contrast_peak=round(p.intensity_max, 2),
        )
        rr, gg, bb = rgb[p.slice][p.image].mean(0)   # only inside the bbox
        r.update(R=round(rr), G=round(gg), B=round(bb))
        if um_per_px:
            r["x_um"] = round(r["x_px"] * um_per_px, 2)
            r["y_um"] = round(r["y_px"] * um_per_px, 2)
            r["area_um2"] = round(p.area * um_per_px ** 2, 2)
            r["diam_um"] = round(r["diam_px"] * um_per_px, 2)
        rows.append(r)
    return rows


def prefilter(rows, min_area_um2=None, max_area_um2=None, min_diam_um=None,
              max_diam_um=None, min_circ=None, min_solidity=None,
              min_contrast=None, min_area_px=4):
    out = []
    for r in rows:
        if r["area_px"] < min_area_px: continue
        if "area_um2" in r:
            if min_area_um2 and r["area_um2"] < min_area_um2: continue
            if max_area_um2 and r["area_um2"] > max_area_um2: continue
            if min_diam_um and r["diam_um"] < min_diam_um: continue
            if max_diam_um and r["diam_um"] > max_diam_um: continue
        if min_circ and r["circularity"] < min_circ: continue
        if min_solidity and r["solidity"] < min_solidity: continue
        if min_contrast and r["contrast_peak"] < min_contrast: continue
        out.append(r)
    return out


DEFAULTS = dict(
    page=0, tiles=(1, 1), seams_x=None, seams_y=None, auto_seams=True,
    seam_margin=0, drop_seam_lines=True, seam_line_width=25,
    mode="deltaE", background="dark", k_low=4.0, k_high=6.0, sigma=1.0,
    open_px=1, close_px=1, fill=True, separate=False, edge=20,
    bg_method="poly", bg_order=3, bg_window=400,
    um_per_px=None,                    # None | "auto" | number
    min_area_px=4, min_area_um2=None, max_area_um2=None, min_diam_um=None,
    max_diam_um=None, min_circ=None, min_solidity=None, min_contrast=None,
    mask_mode="same", mask_invert=False)


def analyze(path, params=None, progress=None):
    """
    Runs the whole analysis (load, detect, measure, filter) WITHOUT writing files.
    Used by both the command line and the Streamlit app.
    Returns a dict with rgb, meta, labels, cm, info, rows, keep, um_per_px.
    """
    p = dict(DEFAULTS)
    p.update(params or {})
    P = progress or Progress(enabled=False)
    P.start("Loading image")
    rgb, meta = load_image(path, p["page"])
    P.update(1.0, f"{rgb.shape[1]}x{rgb.shape[0]} px")

    um = None
    if p["um_per_px"] not in (None, "", 0):
        if str(p["um_per_px"]).lower() == "auto":
            um = calibration_from_meta(meta)
            if um is None:
                raise SystemExit("--um-per-px auto: the file does not contain a usable "
                                 "resolution, please provide a number")
        else:
            um = float(p["um_per_px"])

    labels, cm, info = detect(
        rgb, p["k_low"], p["k_high"], p["sigma"], p["mode"], p["background"],
        p["open_px"], p["close_px"], p["fill"], p["separate"], p["edge"],
        tiles=tuple(p["tiles"]), seams_y=p["seams_y"], seams_x=p["seams_x"],
        auto_seams=p["auto_seams"], bg_method=p["bg_method"],
        bg_order=p["bg_order"], bg_window=p["bg_window"],
        seam_margin=p["seam_margin"], drop_seam_lines=p["drop_seam_lines"],
        seam_line_width=p["seam_line_width"], progress=P)
    P.start("Measuring particles")
    rows = measure_particles(labels, cm, rgb, um, progress=P)
    rows = prefilter(rows, p["min_area_um2"], p["max_area_um2"], p["min_diam_um"],
                     p["max_diam_um"], p["min_circ"], p["min_solidity"],
                     p["min_contrast"], p["min_area_px"])
    lut = np.zeros(labels.max() + 1, bool)
    lut[[r["id"] for r in rows]] = True
    return dict(params=p, rgb=rgb, meta=meta, um_per_px=um, labels=labels,
                cm=cm, info=info, rows=rows, keep=lut[labels], P=P)


def save_outputs(res, outdir, source_path, arguments=None, progress=None):
    """
    Writes particles.csv, mask and overlay (same format/size/metadata as the
    input), contrast_sigma.png and parameters.json into `outdir`.
    Returns dict(saved=[paths], compare=(rows, all_ok)).
    """
    import json
    P = progress or res["P"]
    P.start("Saving")
    os.makedirs(outdir, exist_ok=True)
    meta, rows, keep, rgb = res["meta"], res["rows"], res["keep"], res["rgb"]
    p, info, cm = res["params"], res["info"], res["cm"]

    if rows:
        with open(os.path.join(outdir, "particles.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader(); w.writerows(rows)

    mask_arr = make_mask(meta, keep, p["mask_mode"], p["mask_invert"])
    saved = [save_like_input(os.path.join(outdir, "mask"), mask_arr, meta),
             save_like_input(os.path.join(outdir, "overlay"),
                             make_overlay(meta, rgb, keep), meta)]
    del mask_arr
    if meta["ext"].lower() in (".jpg", ".jpeg"):
        # JPEG is lossy: also save the exact lossless mask
        lp = os.path.join(outdir, "mask_lossless.png")
        cv2.imwrite(lp, keep.astype(np.uint8) * 255)
        saved.append(lp)
    zvis = np.clip((cm + 2) / 14, 0, 1)   # -2..12 sigma -> 0..255
    cv2.imwrite(os.path.join(outdir, "contrast_sigma.png"),
                (zvis * 255).astype(np.uint8))

    rec = {k: v for k, v in meta.items() if k not in ("orig", "icc", "exif")}
    rec.update(icc_present=meta["icc"] is not None, um_per_px=res["um_per_px"],
               seams_x=info["seams_x"], seams_y=info["seams_y"],
               particles=len(rows), parameters=p, arguments=arguments)
    with open(os.path.join(outdir, "parameters.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    return dict(saved=saved, compare=compare_files(source_path, saved[0]))


def print_summary(res, out, outdir):
    meta, info, rows = res["meta"], res["info"], res["rows"]
    nr, nc = res["params"]["tiles"]
    print(f"input: {meta['ext']}  {meta['width']}x{meta['height']} px  "
          f"{meta['src_dtype']}" + ("  (grayscale)" if meta["src_gray"] else ""))
    if meta["resolution"] or meta["dpi"]:
        guess = calibration_from_meta(meta)
        print(f"resolution in file: {meta['resolution'] or meta['dpi']}"
              + (f"  ->  {guess:.4g} um/px (use --um-per-px auto)" if guess else ""))
    if nr * nc > 1:
        print(f"vertical seams (x): {info['seams_x']}   "
              f"horizontal (y): {info['seams_y']}")
        for t in info["tiles"]:
            print(f"  tile {t['tile']}: median background={t['median']:.2f} "
                  f"sigma={t['sigma']:.2f}")
        print(f"seam-line pixels removed: {info['seam_line_px']}")
    print(f"thresholds in sigma: {info['thr_low']:.1f} / {info['thr_high']:.1f}")
    print(f"particles detected: {len(rows)}")
    if rows:
        A = np.array([r["area_px"] for r in rows])
        print("area px  P10/P50/P90:", np.percentile(A, [10, 50, 90]).round(1))
    print("files saved (same format as the input):")
    for sp in out["saved"]:
        print("  ", sp)
    print(f"mask check against the input           {'input':<10} {'mask':<10}")
    rows_cmp, all_ok = out["compare"]
    print("\n".join(rows_cmp))
    print("  -> mask is EQUAL to the input" if all_ok else
          "  -> WARNING: there are differences (see above)")
    print(f"output in: {outdir}/")


def main():
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("image")
    a.add_argument("--out", default="out")
    a.add_argument("--page", type=int, default=0,
                   help="page of a multipage TIFF (default 0)")
    a.add_argument("--um-per-px", default=None,
                   help="calibration in um/px (number) or 'auto' to read it from the "
                        "file metadata; enables the filters and columns in um")
    a.add_argument("--tiles", default="1x1",
                   help="mosaic: rows x columns, e.g. 3x3 (default 1x1 = single image)")
    a.add_argument("--seams-x", default=None,
                   help="vertical seams in px, e.g. 1223,2419 (default: auto)")
    a.add_argument("--seams-y", default=None,
                   help="horizontal seams in px, e.g. 926,1823 (default: auto)")
    a.add_argument("--equal-tiles", action="store_true",
                   help="do not search for the seams: divide into equal parts")
    a.add_argument("--seam-margin", type=int, default=0,
                   help="zero the contrast within N px of the seams")
    a.add_argument("--seam-line-width", type=int, default=25,
                   help="maximum width (px) of the seam lines to remove")
    a.add_argument("--keep-seam-lines", action="store_true",
                   help="do not remove the thin lines along the seams")
    a.add_argument("--bg-method", choices=["poly", "median"], default="poly",
                   help="per-tile background estimate: robust polynomial or median")
    a.add_argument("--bg-order", type=int, default=3,
                   help="polynomial order (2-4); higher follows the vignetting better")
    a.add_argument("--bg-window", type=int, default=400,
                   help="window (px) for --bg-method median")
    a.add_argument("--mode", choices=["deltaE", "max_rgb"], default="deltaE")
    a.add_argument("--background", choices=["dark", "light"], default="dark",
                   help="only for mode=max_rgb (dark = particles brighter than the background)")
    a.add_argument("--k-low", type=float, default=4.0,
                   help="low threshold in sigma above the background (extent of the contours)")
    a.add_argument("--k-high", type=float, default=6.0,
                   help="high threshold (minimum peak to accept an object)")
    a.add_argument("--sigma", type=float, default=1.0, help="Gaussian smoothing")
    a.add_argument("--open", type=int, default=1, dest="open_px")
    a.add_argument("--close", type=int, default=1, dest="close_px")
    a.add_argument("--no-fill", action="store_true")
    a.add_argument("--separate", action="store_true", help="watershed")
    a.add_argument("--edge", type=int, default=20, help="border band (px)")
    a.add_argument("--mask-mode", choices=["same", "binary"], default="same",
                   help="same = mask with the same channels as the input (default); "
                        "binary = a single channel")
    a.add_argument("--mask-invert", action="store_true",
                   help="black particles on white background (default: white on black)")
    a.add_argument("--no-progress", action="store_true",
                   help="disable the progress bar")
    a.add_argument("--min-area-px", type=int, default=4)
    a.add_argument("--min-area-um2", type=float)
    a.add_argument("--max-area-um2", type=float)
    a.add_argument("--min-diam-um", type=float)
    a.add_argument("--max-diam-um", type=float)
    a.add_argument("--min-circ", type=float)
    a.add_argument("--min-solidity", type=float)
    a.add_argument("--min-contrast", type=float,
                   help="minimum peak contrast in sigma")
    args = a.parse_args()

    P = Progress(enabled=not args.no_progress)
    nr, nc = (int(v) for v in args.tiles.lower().split("x"))
    parse = lambda t: [int(v) for v in t.split(",")] if t else None
    params = dict(
        page=args.page, tiles=(nr, nc), seams_x=parse(args.seams_x),
        seams_y=parse(args.seams_y), auto_seams=not args.equal_tiles,
        seam_margin=args.seam_margin, drop_seam_lines=not args.keep_seam_lines,
        seam_line_width=args.seam_line_width, mode=args.mode,
        background=args.background, k_low=args.k_low, k_high=args.k_high,
        sigma=args.sigma, open_px=args.open_px, close_px=args.close_px,
        fill=not args.no_fill, separate=args.separate, edge=args.edge,
        bg_method=args.bg_method, bg_order=args.bg_order,
        bg_window=args.bg_window, um_per_px=args.um_per_px,
        min_area_px=args.min_area_px, min_area_um2=args.min_area_um2,
        max_area_um2=args.max_area_um2, min_diam_um=args.min_diam_um,
        max_diam_um=args.max_diam_um, min_circ=args.min_circ,
        min_solidity=args.min_solidity, min_contrast=args.min_contrast,
        mask_mode=args.mask_mode, mask_invert=args.mask_invert)
    res = analyze(args.image, params, P)
    out = save_outputs(res, args.out, args.image, arguments=vars(args), progress=P)
    P.close()
    print_summary(res, out, args.out)


if __name__ == "__main__":
    main()
