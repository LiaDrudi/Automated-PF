#!/usr/bin/env python3
"""
Rilevamento particelle su immagine ottica (campo scuro/chiaro).

Pipeline:
  0. (mosaico) individua le giunzioni tra le tessere e tratta ogni tessera
     separatamente: sfondo e rumore sono stimati PER TESSERA
  1. correzione dello sfondo (superficie polinomiale robusta, per canale Lab)
  2. mappa di contrasto: distanza di colore dallo sfondo locale (dE),
     espressa in unita' di sigma (z-score) di ogni tessera
  3. soglia con isteresi sulla mappa z (soglie in sigma: k_low / k_high)
  4. morfologia (open, close, fill holes, watershed opzionale)
  5. filtri: bordo, area, circolarita', solidita', contrasto
  6. export: CSV, maschera, overlay

Uso:
  python particle_detect.py immagine.jpg --um-per-px 0.25
  python particle_detect.py immagine.jpg --k-low 4 --k-high 6 --min-area-um2 5
  python particle_detect.py mosaico.tif --tiles 3x3 --um-per-px 0.25   (righe x colonne)

Formati supportati: TIFF/TIF (8 e 16 bit, RGB, RGBA, scala di grigi,
multipagina = prima pagina), JPG/JPEG, PNG.

Output (maschera, overlay): salvati con lo STESSO formato dell'input, stesse
dimensioni in pixel, stessa profondita' di bit (8/16), e dove possibile stessa
risoluzione (DPI / pixel per cm), profilo colore ICC ed EXIF.

Dipendenze: numpy scipy scikit-image opencv-python tifffile pillow
"""
import argparse, csv, os, sys, time
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage import color, measure, morphology, segmentation
from skimage.filters import apply_hysteresis_threshold


class Progress:
    """
    Barra di avanzamento globale con tempo trascorso e stima del tempo
    rimanente (ETA). Ogni fase ha un peso; dentro una fase si puo' aggiornare
    la frazione completata. Nessuna dipendenza esterna.
    """
    STAGES = [("Caricamento immagine", 3), ("Ricerca giunzioni", 2),
              ("Elaborazione tessere", 75), ("Soglia", 2),
              ("Morfologia", 5), ("Etichettatura", 2),
              ("Misure particelle", 6), ("Salvataggio", 5)]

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
        """Rendering su terminale (le sottoclassi possono ridefinirlo, es. Streamlit)."""
        filled = int(self.width * overall)
        bar = "#" * filled + "-" * (self.width - filled)
        eta_txt = f"ETA {self._fmt(eta)}" if eta is not None else "ETA --:--"
        line = (f"[{bar}] {overall * 100:5.1f}%  trascorso {self._fmt(el)}  "
                f"{eta_txt}  | {self.cur or ''} {extra}")
        if self.tty:
            sys.stdout.write("\r" + line[:118].ljust(118))
            sys.stdout.flush()
        elif force:                       # output rediretto: una riga per fase
            print(line)

    def close(self):
        self._close_stage()
        if self.enabled:
            self._finish(time.time() - self.t0)

    def _finish(self, el):
        bar = "#" * self.width
        if self.tty:
            sys.stdout.write("\r" + f"[{bar}] 100.0%  completato in {self._fmt(el)}".ljust(118) + "\n")
        else:
            print(f"[{bar}] 100.0%  completato in {self._fmt(el)}")
        print("tempi per fase: " + ", ".join(f"{n} {self._fmt(t)}" for n, t in self.times))


def _normalize(arr):
    """Porta un array qualsiasi a (H, W, 3) mantenendo il dtype originale."""
    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
        arr = np.moveaxis(arr, 0, -1)          # canali-primi -> canali-ultimi
    gray = arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] <= 2)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    elif arr.shape[2] == 2:                    # grigio + alpha
        arr = np.concatenate([arr[..., :1]] * 3, -1)
    elif arr.shape[2] >= 4:
        arr = arr[..., :3]                     # scarta alpha / canali extra
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise SystemExit(f"Formato non gestito: shape={arr.shape}")
    return np.ascontiguousarray(arr), gray


def _to_uint8(arr):
    """Conversione LINEARE a 8 bit (nessuno stiramento del contrasto)."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return (arr / 257.0).round().astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        a = arr.astype(np.float64)
        top = 1.0 if a.max() <= 1.0 else a.max()
        return (np.clip(a / top, 0, 1) * 255).round().astype(np.uint8)
    raise SystemExit(f"dtype non gestito: {arr.dtype}")


def load_image(path, page=0):
    """
    Legge TIFF/TIF, JPG/JPEG, PNG. Restituisce (rgb8, meta):
      rgb8 : uint8 (H, W, 3), usato per l'elaborazione
      meta : formato/estensione, dtype e dimensioni originali, risoluzione
             (DPI o pixel per cm), profilo ICC, EXIF e l'array originale
             'orig' (stesso dtype del file) usato per l'overlay, cosi' i
             pixel fuori dai contorni restano identici all'input.
    La conversione 16 bit -> 8 bit e' lineare sull'intero range del dtype.
    """
    ext = os.path.splitext(path)[1]
    meta = dict(path=path, ext=ext, resolution=None, res_unit=None, dpi=None,
                icc=None, exif=None, compressed=False, src_gray=False)
    low = ext.lower()
    if low in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(path) as tf:
            if len(tf.pages) > 1:
                print(f"nota: TIFF multipagina ({len(tf.pages)} pagine), "
                      f"uso la pagina {page}")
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
        if low == ".png":                      # cv2 gestisce anche i PNG a 16 bit
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise SystemExit(f"Impossibile leggere {path}")
            if arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[..., [2, 1, 0] + list(range(3, arr.shape[2]))]
    orig, meta["src_gray"] = _normalize(arr)
    meta["src_dtype"] = str(orig.dtype)
    meta["height"], meta["width"] = orig.shape[:2]
    meta["orig"] = orig
    return _to_uint8(orig), meta


def load_rgb(path, page=0):
    """Scorciatoia: solo l'array RGB uint8 (per uso in notebook)."""
    return load_image(path, page)[0]


def calibration_from_meta(meta):
    """um/px ricavato dalla risoluzione del file, se presente e plausibile."""
    if meta.get("resolution") and meta.get("res_unit") in (2, 3):
        xres = meta["resolution"][0]
        if xres > 0:
            return (25400.0 if meta["res_unit"] == 2 else 10000.0) / xres
    if meta.get("dpi"):
        return 25400.0 / float(meta["dpi"][0])
    return None


def make_overlay(meta, rgb8, keep, color=(0, 1, 1)):
    """Overlay con i contorni, nello STESSO dtype dell'input (8/16 bit)."""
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
    Maschera con particelle = valore massimo, sfondo = 0 (o il contrario con
    invert). Stesso dtype dell'input (0/255 oppure 0/65535).
      mode='same'   : stesso numero di canali dell'input (RGB -> 3 canali,
                      grigi -> 1 canale), cosi' il file e' "uguale" all'immagine
      mode='binary' : un solo canale (file piu' piccolo)
    """
    top = 65535 if meta["orig"].dtype == np.uint16 else 255
    dt = np.uint16 if top == 65535 else np.uint8
    m = (~keep if invert else keep).astype(dt) * dt(top)
    if mode == "same" and not meta["src_gray"]:
        m = np.stack([m, m, m], -1)
    return m


def describe_file(path):
    """Legge SOLO l'intestazione del file (senza caricare i pixel)."""
    low = os.path.splitext(path)[1].lower()
    d = dict(file=os.path.basename(path), formato=low.lstrip(".").upper())
    if low in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(path) as tf:
            pg = tf.pages[0]
            sh = pg.shape
            d.update(larghezza=sh[1], altezza=sh[0],
                     canali=sh[2] if len(sh) > 2 else 1, dtype=str(pg.dtype))
            xr, ru = pg.tags.get("XResolution"), pg.tags.get("ResolutionUnit")
            d["risoluzione"] = (xr.value[0] / xr.value[1] if isinstance(xr.value, tuple)
                                else float(xr.value)) if xr is not None else None
            # tag assente = pollice (2), come da specifica TIFF
            d["unita"] = int(ru.value) if ru is not None else (2 if xr is not None else None)
            d["icc"] = pg.tags.get("InterColorProfile") is not None
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            d.update(larghezza=im.size[0], altezza=im.size[1],
                     canali={"L": 1, "I;16": 1, "RGB": 3, "RGBA": 4}.get(im.mode, 3),
                     dtype="uint16" if im.mode.startswith("I;16") else "uint8")
            d["risoluzione"] = im.info.get("dpi", (None,))[0]
            d["unita"] = "dpi" if im.info.get("dpi") else None
            d["icc"] = bool(im.info.get("icc_profile"))
    return d


def compare_table(src, out):
    """Confronto input/maschera come lista di (parametro, input, maschera, uguale)."""
    a, b = describe_file(src), describe_file(out)
    table = []
    for key, label in (("formato", "formato"), ("larghezza", "larghezza px"),
                       ("altezza", "altezza px"), ("canali", "canali"),
                       ("dtype", "profondita'"), ("risoluzione", "risoluzione"),
                       ("unita", "unita' risol."), ("icc", "profilo ICC")):
        va, vb = a.get(key), b.get(key)
        same = (va == vb) or (isinstance(va, float) and isinstance(vb, float)
                              and abs(va - vb) < 1e-3 * max(abs(va), 1))
        table.append((label, va, vb, bool(same)))
    return table


def compare_files(src, out):
    """Confronto input/maschera; restituisce (righe di testo, tutto_ok)."""
    table = compare_table(src, out)
    rows = [f"  {l:<15} {str(va):<10} {str(vb):<10} {'OK' if same else 'DIVERSO'}"
            for l, va, vb, same in table]
    return rows, all(t[3] for t in table)


def save_like_input(stem, arr, meta):
    """
    Salva `arr` con lo stesso formato del file di input (stessa estensione) e,
    dove il formato lo permette, gli stessi metadati:
      TIFF : risoluzione + unita', profilo ICC, compressione (si' / no), BigTIFF
             automatico per file molto grandi
      JPEG : DPI, profilo ICC, EXIF, qualita' 100 senza sottocampionamento
      PNG  : DPI, profilo ICC
    Le dimensioni in pixel sono sempre uguali all'input.
    Restituisce il percorso scritto.
    """
    ext = meta["ext"]
    low = ext.lower()
    meta = dict(meta)
    if arr.ndim == 2:                          # il profilo RGB non vale per i grigi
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
    else:                                      # PNG e altri -> PNG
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
    Cerca le (n-1) giunzioni tra tessere lungo `axis` (0 = righe, 1 = colonne).
    Parte dalla divisione in parti uguali e cerca, entro +-window_frac della
    DIMENSIONE DELLA TESSERA, il massimo del gradiente medio perpendicolare
    alla giunzione.
    Restituisce le posizioni (px) delle giunzioni.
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
    Sfondo = superficie polinomiale 2D di ordine `order`, adattata in modo
    robusto (clipping iterativo) cosi' che particelle chiare e scure non
    influenzino il fit. Segue la vignettatura della singola tessera.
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
    """Sfondo alternativo: mediana su immagine ridotta (finestra in px originali)."""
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
    """Mappa di contrasto della singola tessera, in unita' di sigma (z-score)."""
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
    Elimina dalla maschera le linee sottili lungo le giunzioni, create dal
    disallineamento tra tessere (tipicamente larghe 5-20 px e lunghe centinaia
    di px). Una linea e' un tratto lungo almeno `min_len` px, entro `band` px da
    una giunzione, che NON appartiene a una struttura piu' larga di `thick` px:
    le particelle vere e le parti di particella a cavallo della giunzione
    restano intatte.
    """
    m = mask.astype(np.uint8)
    H, W = m.shape
    removed = 0

    def strip_clean(strip):
        # strip: (lunghezza, larghezza); linee = parti lunghe lungo l'asse 0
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
        strip = np.ascontiguousarray(m[y0:y1, :].T)      # trasposto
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
    tiles = (righe, colonne) del mosaico. Se auto_seams, le giunzioni vengono
    cercate automaticamente; seams_y / seams_x (liste di px) le fissano a mano.
    Restituisce (labels, zmap, info). La mappa z e' in unita' di sigma per tessera.
    """
    P = progress or Progress(enabled=False)
    H, W = rgb.shape[:2]
    nr, nc = tiles
    P.start("Ricerca giunzioni")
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
    P.start("Elaborazione tessere")
    ntot = (len(ys) - 1) * (len(xs) - 1)
    for i in range(len(ys) - 1):
        for j in range(len(xs) - 1):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            zt, med, sig = tile_zmap(rgb[sl], mode, background, sigma,
                                     bg_method, bg_order, bg_window)
            z[sl] = zt
            stats.append(dict(tile=(i, j), median=float(med), sigma=float(sig)))
            P.update(len(stats) / ntot, f"tessera {len(stats)}/{ntot}")

    if seam_margin:  # azzera contrasto nella fascia attorno alle giunzioni
        for y in seams_y:
            z[max(0, y - seam_margin):y + seam_margin] = 0
        for x in seams_x:
            z[:, max(0, x - seam_margin):x + seam_margin] = 0

    P.start("Soglia")
    mask = apply_hysteresis_threshold(z, k_low, k_high)
    removed = 0
    if drop_seam_lines and (seams_x or seams_y):
        mask, removed = remove_seam_lines(mask, seams_y, seams_x,
                                          thick=seam_line_width)
    P.start("Morfologia")
    if open_px:
        mask = morphology.opening(mask, morphology.disk(open_px))
    if close_px:
        mask = morphology.closing(mask, morphology.disk(close_px))
    if fill:
        mask = ndi.binary_fill_holes(mask)

    P.start("Etichettatura")
    if separate:  # watershed per particelle a contatto
        dist = ndi.distance_transform_edt(mask)
        peaks = measure.label(morphology.h_maxima(dist, 1.0))
        labels = segmentation.watershed(-dist, peaks, mask=mask)
    else:
        labels = measure.label(mask)

    if edge:  # elimina oggetti che toccano il bordo dell'IMMAGINE intera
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
            progress.update(k / max(n, 1), f"{k}/{n} oggetti")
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
        rr, gg, bb = rgb[p.slice][p.image].mean(0)   # solo dentro il bbox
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
    um_per_px=None,                    # None | "auto" | numero
    min_area_px=4, min_area_um2=None, max_area_um2=None, min_diam_um=None,
    max_diam_um=None, min_circ=None, min_solidity=None, min_contrast=None,
    mask_mode="same", mask_invert=False)


def analyze(path, params=None, progress=None):
    """
    Esegue tutta l'analisi (carica, rileva, misura, filtra) SENZA scrivere file.
    Usata sia dalla riga di comando sia dall'app Streamlit.
    Restituisce un dict con rgb, meta, labels, cm, info, rows, keep, um_per_px.
    """
    p = dict(DEFAULTS)
    p.update(params or {})
    P = progress or Progress(enabled=False)
    P.start("Caricamento immagine")
    rgb, meta = load_image(path, p["page"])
    P.update(1.0, f"{rgb.shape[1]}x{rgb.shape[0]} px")

    um = None
    if p["um_per_px"] not in (None, "", 0):
        if str(p["um_per_px"]).lower() == "auto":
            um = calibration_from_meta(meta)
            if um is None:
                raise SystemExit("--um-per-px auto: il file non contiene una "
                                 "risoluzione utilizzabile, indica un numero")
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
    P.start("Misure particelle")
    rows = measure_particles(labels, cm, rgb, um, progress=P)
    rows = prefilter(rows, p["min_area_um2"], p["max_area_um2"], p["min_diam_um"],
                     p["max_diam_um"], p["min_circ"], p["min_solidity"],
                     p["min_contrast"], p["min_area_px"])
    lut = np.zeros(labels.max() + 1, bool)
    lut[[r["id"] for r in rows]] = True
    return dict(params=p, rgb=rgb, meta=meta, um_per_px=um, labels=labels,
                cm=cm, info=info, rows=rows, keep=lut[labels], P=P)


def save_outputs(res, outdir, source_path, argomenti=None, progress=None):
    """
    Scrive CSV, maschera e overlay (stesso formato/dimensioni/metadati
    dell'input), contrasto_sigma.png e parametri.json in `outdir`.
    Restituisce dict(saved=[percorsi], compare=(righe, tutto_ok)).
    """
    import json
    P = progress or res["P"]
    P.start("Salvataggio")
    os.makedirs(outdir, exist_ok=True)
    meta, rows, keep, rgb = res["meta"], res["rows"], res["keep"], res["rgb"]
    p, info, cm = res["params"], res["info"], res["cm"]

    if rows:
        with open(os.path.join(outdir, "particelle.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader(); w.writerows(rows)

    mask_arr = make_mask(meta, keep, p["mask_mode"], p["mask_invert"])
    saved = [save_like_input(os.path.join(outdir, "maschera"), mask_arr, meta),
             save_like_input(os.path.join(outdir, "overlay"),
                             make_overlay(meta, rgb, keep), meta)]
    del mask_arr
    if meta["ext"].lower() in (".jpg", ".jpeg"):
        # il JPEG e' con perdita: salva anche la maschera esatta senza perdita
        lp = os.path.join(outdir, "maschera_lossless.png")
        cv2.imwrite(lp, keep.astype(np.uint8) * 255)
        saved.append(lp)
    zvis = np.clip((cm + 2) / 14, 0, 1)   # -2..12 sigma -> 0..255
    cv2.imwrite(os.path.join(outdir, "contrasto_sigma.png"),
                (zvis * 255).astype(np.uint8))

    rec = {k: v for k, v in meta.items() if k not in ("orig", "icc", "exif")}
    rec.update(icc_presente=meta["icc"] is not None, um_per_px=res["um_per_px"],
               giunzioni_x=info["seams_x"], giunzioni_y=info["seams_y"],
               particelle=len(rows), parametri=p, argomenti=argomenti)
    with open(os.path.join(outdir, "parametri.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    return dict(saved=saved, compare=compare_files(source_path, saved[0]))


def print_summary(res, out, outdir):
    meta, info, rows = res["meta"], res["info"], res["rows"]
    nr, nc = res["params"]["tiles"]
    print(f"input: {meta['ext']}  {meta['width']}x{meta['height']} px  "
          f"{meta['src_dtype']}" + ("  (grigi)" if meta["src_gray"] else ""))
    if meta["resolution"] or meta["dpi"]:
        guess = calibration_from_meta(meta)
        print(f"risoluzione nel file: {meta['resolution'] or meta['dpi']}"
              + (f"  ->  {guess:.4g} um/px (usa --um-per-px auto)" if guess else ""))
    if nr * nc > 1:
        print(f"giunzioni verticali (x): {info['seams_x']}   "
              f"orizzontali (y): {info['seams_y']}")
        for t in info["tiles"]:
            print(f"  tessera {t['tile']}: sfondo mediano={t['median']:.2f} "
                  f"sigma={t['sigma']:.2f}")
        print(f"pixel di linee di giunzione rimossi: {info['seam_line_px']}")
    print(f"soglie in sigma: {info['thr_low']:.1f} / {info['thr_high']:.1f}")
    print(f"particelle rilevate: {len(rows)}")
    if rows:
        A = np.array([r["area_px"] for r in rows])
        print("area px  P10/P50/P90:", np.percentile(A, [10, 50, 90]).round(1))
    print("file salvati (stesso formato dell'input):")
    for sp in out["saved"]:
        print("  ", sp)
    print(f"verifica maschera rispetto all'input   {'input':<10} {'maschera':<10}")
    rows_cmp, all_ok = out["compare"]
    print("\n".join(rows_cmp))
    print("  -> maschera UGUALE all'input" if all_ok else
          "  -> ATTENZIONE: ci sono differenze (vedi sopra)")
    print(f"output in: {outdir}/")


def main():
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("image")
    a.add_argument("--out", default="out")
    a.add_argument("--page", type=int, default=0,
                   help="pagina del TIFF multipagina (default 0)")
    a.add_argument("--um-per-px", default=None,
                   help="calibrazione in um/px (numero) oppure 'auto' per leggerla "
                        "dai metadati del file; abilita filtri e colonne in um")
    a.add_argument("--tiles", default="1x1",
                   help="mosaico: righe x colonne, es. 3x3 (default 1x1 = immagine singola)")
    a.add_argument("--seams-x", default=None,
                   help="giunzioni verticali in px, es. 1223,2419 (default: auto)")
    a.add_argument("--seams-y", default=None,
                   help="giunzioni orizzontali in px, es. 926,1823 (default: auto)")
    a.add_argument("--equal-tiles", action="store_true",
                   help="non cercare le giunzioni: dividi in parti uguali")
    a.add_argument("--seam-margin", type=int, default=0,
                   help="azzera il contrasto entro N px dalle giunzioni")
    a.add_argument("--seam-line-width", type=int, default=25,
                   help="larghezza massima (px) delle linee di giunzione da rimuovere")
    a.add_argument("--keep-seam-lines", action="store_true",
                   help="non rimuovere le linee sottili lungo le giunzioni")
    a.add_argument("--bg-method", choices=["poly", "median"], default="poly",
                   help="stima sfondo per tessera: polinomio robusto o mediana")
    a.add_argument("--bg-order", type=int, default=3,
                   help="ordine del polinomio (2-4); piu' alto segue meglio la vignettatura")
    a.add_argument("--bg-window", type=int, default=400,
                   help="finestra (px) per --bg-method median")
    a.add_argument("--mode", choices=["deltaE", "max_rgb"], default="deltaE")
    a.add_argument("--background", choices=["dark", "light"], default="dark",
                   help="solo per mode=max_rgb (dark = particelle piu' chiare)")
    a.add_argument("--k-low", type=float, default=4.0,
                   help="soglia bassa in sigma sopra lo sfondo (estensione contorni)")
    a.add_argument("--k-high", type=float, default=6.0,
                   help="soglia alta (picco minimo per accettare un oggetto)")
    a.add_argument("--sigma", type=float, default=1.0, help="smoothing gaussiano")
    a.add_argument("--open", type=int, default=1, dest="open_px")
    a.add_argument("--close", type=int, default=1, dest="close_px")
    a.add_argument("--no-fill", action="store_true")
    a.add_argument("--separate", action="store_true", help="watershed")
    a.add_argument("--edge", type=int, default=20, help="fascia di bordo (px)")
    a.add_argument("--mask-mode", choices=["same", "binary"], default="same",
                   help="same = maschera con gli stessi canali dell'input (default); "
                        "binary = un solo canale")
    a.add_argument("--mask-invert", action="store_true",
                   help="particelle nere su sfondo bianco (default: bianche su nero)")
    a.add_argument("--no-progress", action="store_true",
                   help="disattiva la barra di avanzamento")
    a.add_argument("--min-area-px", type=int, default=4)
    a.add_argument("--min-area-um2", type=float)
    a.add_argument("--max-area-um2", type=float)
    a.add_argument("--min-diam-um", type=float)
    a.add_argument("--max-diam-um", type=float)
    a.add_argument("--min-circ", type=float)
    a.add_argument("--min-solidity", type=float)
    a.add_argument("--min-contrast", type=float,
                   help="picco minimo di contrasto in sigma")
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
    out = save_outputs(res, args.out, args.image, argomenti=vars(args), progress=P)
    P.close()
    print_summary(res, out, args.out)


if __name__ == "__main__":
    main()
