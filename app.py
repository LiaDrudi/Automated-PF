#!/usr/bin/env python3
"""
Streamlit app for particle detection (uses particle_detect.py).

Run (from the folder containing app.py and particle_detect.py):
    pip install -r requirements.txt
    streamlit run app.py

For very large files use "Local path" instead of uploading through the browser.
"""
import hmac
import io
import os
import shutil
import time
import tempfile
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import particle_detect as PD

st.set_page_config(page_title="Particle detection", layout="wide")

# "Shared" mode (server, Streamlit Community Cloud): switched on automatically when
# the app runs in /mount/ (Community Cloud) or with PF_SHARED=1. In this mode:
#   - no "Local path" (otherwise anyone could read files on the server)
#   - results go to a per-session temporary folder (download them from the browser)
#   - limit on the image size (PF_MAX_MP, default 25 megapixels)
SHARED = os.environ.get("PF_SHARED") == "1" or os.getcwd().startswith("/mount/")
MAX_MP = float(os.environ.get("PF_MAX_MP", "25" if SHARED else "0"))

# Optional password: if the APP_PASSWORD environment variable is set, the app asks
# for the password before showing anything (useful when you share it).
_pw = os.environ.get("APP_PASSWORD")
if _pw:
    _entered = st.text_input("Password", type="password")
    if not _entered or not hmac.compare_digest(_entered.encode(), _pw.encode()):
        if _entered:
            st.error("Wrong password.")
        st.stop()


# --------------------------------------------------------------------------
# Streamlit progress bar (same logic as the terminal bar)
# --------------------------------------------------------------------------
class StProgress(PD.Progress):
    def __init__(self, bar):
        super().__init__(enabled=True)
        self.bar = bar

    def _emit(self, overall, el, eta, extra, force):
        eta_txt = f"ETA {self._fmt(eta)}" if eta is not None else "ETA --:--"
        self.bar.progress(
            float(min(max(overall, 0.0), 1.0)),
            text=f"{overall * 100:.0f}%  |  elapsed {self._fmt(el)}  |  "
                 f"{eta_txt}  |  {self.cur or ''} {extra}")

    def _finish(self, el):
        self.bar.progress(1.0, text=f"Completed in {self._fmt(el)}")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def guess_um_from_desc(d):
    """um/px from the file resolution (if present and with a known unit)."""
    res, unit = d.get("resolution"), d.get("unit")
    if not res:
        return None
    if unit == 2:
        return 25400.0 / res
    if unit == 3:
        return 10000.0 / res
    if unit == "dpi":
        return 25400.0 / res
    return None


def parse_list(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return [int(v) for v in text.replace(";", ",").split(",") if v.strip()]
    except ValueError:
        st.warning(f"Invalid values: '{text}' (use numbers separated by commas)")
        return None


def _scaled_size(h, w, max_side):
    f = min(1.0, max_side / max(h, w))
    return max(1, int(w * f)), max(1, int(h * f))


def make_preview(rgb, keep, max_side=1800):
    """Reduced preview with the contours (the full-resolution overlay is in the files)."""
    sw, sh = _scaled_size(*rgb.shape[:2], max_side)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    km = cv2.resize(keep.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_AREA) > 40
    cnts, _ = cv2.findContours(km.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(small, cnts, -1, (0, 255, 255), 1)
    return small


def make_mask_preview(keep, max_side=1800):
    """Reduced preview of the mask: white = particle. Small objects are boosted so
    that they stay visible after downscaling."""
    sw, sh = _scaled_size(*keep.shape, max_side)
    small = cv2.resize(keep.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_AREA)
    return np.clip(small.astype(np.uint16) * 3, 0, 255).astype(np.uint8)


def make_contrast_preview(cm, max_side=1800):
    z = np.clip((cm + 2) / 14, 0, 1)
    sw, sh = _scaled_size(*z.shape, max_side)
    return cv2.resize((z * 255).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA)


def crop_overlay(rgb, keep, x0, y0, size):
    h, w = rgb.shape[:2]
    x1, y1 = min(w, x0 + size), min(h, y0 + size)
    crop = rgb[y0:y1, x0:x1].copy()
    cnts, _ = cv2.findContours(keep[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, cnts, -1, (0, 255, 255), 1)
    return crop


def show_image(img, caption=None):
    """Full-width st.image, compatible with different Streamlit versions."""
    try:
        st.image(img, caption=caption, use_container_width=True)
    except TypeError:
        st.image(img, caption=caption, use_column_width=True)


def pos_slider(label, upper):
    """Position slider; if there is no room to move it returns 0."""
    if upper <= 0:
        return 0
    return st.slider(label, 0, int(upper), 0, step=max(1, min(50, int(upper))))


MIME = {".tif": "image/tiff", ".tiff": "image/tiff", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".png": "image/png", ".csv": "text/csv",
        ".json": "application/json", ".zip": "application/zip"}


def get_bytes(path):
    """Reads a file once and keeps it in memory (the script reruns at every
    interaction: without a cache it would re-read hundreds of MB each time)."""
    cache = st.session_state.setdefault("dl_cache", {})
    key = (path, os.path.getmtime(path))
    if key not in cache:
        with open(path, "rb") as f:
            cache[key] = f.read()
    return cache[key]


def file_download(label, path, name, key, limit_mb=150):
    """Download button for a file on disk. Files larger than `limit_mb` ask for a
    tick box first, so that huge files are not loaded into memory unless needed."""
    mb = os.path.getsize(path) / 1e6
    if mb > limit_mb and not st.checkbox(f"Prepare download: {label} ({mb:.0f} MB)",
                                         key=f"want_{key}"):
        return
    st.download_button(f"Download {label} ({mb:.1f} MB)", get_bytes(path), file_name=name,
                       mime=MIME.get(os.path.splitext(path)[1].lower(),
                                     "application/octet-stream"), key=f"dl_{key}")


# --------------------------------------------------------------------------
# title and file source
# --------------------------------------------------------------------------
st.title("Particle detection on optical images")
st.caption("Per-tile background correction, sigma threshold, filters, and masks saved "
           "in the same format as the input.")

if SHARED:
    src_mode = "Upload file"
    st.caption(f"Shared mode: upload an image (max {MAX_MP:g} megapixels). "
               "Download the results from the buttons below the images.")
else:
    src_mode = st.radio("File source", ["Upload file", "Local path"], horizontal=True)
path = None
if src_mode == "Upload file":
    up = st.file_uploader("Image (TIFF, JPG, PNG)", type=["tif", "tiff", "jpg", "jpeg", "png"])
    if up is not None:
        key = (up.name, up.size)
        if st.session_state.get("up_key") != key:
            old = st.session_state.get("up_path")
            if old:                                  # delete the previously uploaded file
                shutil.rmtree(os.path.dirname(old), ignore_errors=True)
            tmpdir = tempfile.mkdtemp(prefix="pf_")
            tmp_path = os.path.join(tmpdir, up.name)
            with open(tmp_path, "wb") as f:
                f.write(up.getbuffer())
            st.session_state["up_key"] = key
            st.session_state["up_path"] = tmp_path
        path = st.session_state["up_path"]
else:
    typed = st.text_input("Full path of the file", "").strip().strip('"')
    if typed:
        if os.path.isfile(typed):
            path = typed
        else:
            st.error("File not found.")

desc = None
if path:
    try:
        desc = PD.describe_file(path)
    except Exception as e:  # unreadable file
        st.error(f"Cannot read the file header: {e}")
        path = None
if desc and MAX_MP and desc["width"] * desc["height"] / 1e6 > MAX_MP:
    st.error(f"Image too large for this server: "
             f"{desc['width'] * desc['height'] / 1e6:.0f} megapixels (maximum {MAX_MP:g}). "
             "Run the app locally or reduce the image.")
    path = None
if desc:
    guess = guess_um_from_desc(desc)
    c = st.columns(5)
    c[0].metric("Format", desc["format"])
    c[1].metric("Size", f"{desc['width']} x {desc['height']} px")
    c[2].metric("Channels", str(desc["channels"]))
    c[3].metric("Bit depth", desc["dtype"])
    c[4].metric("Calibration in file", f"{guess:.4g} um/px" if guess else "not present")


# --------------------------------------------------------------------------
# parameters (sidebar)
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Parameters")

    with st.expander("Mosaic", expanded=True):
        t_rows = st.number_input("Tile rows", min_value=1, max_value=40, value=1, step=1,
                                 help="How many tiles vertically. 1x1 = single image.")
        t_cols = st.number_input("Tile columns", min_value=1, max_value=40, value=1, step=1,
                                 help="How many tiles horizontally.")
        auto_seams = st.checkbox("Find the seams automatically", value=True,
                                 help="Otherwise the image is divided into equal parts.")
        seams_x_txt = st.text_input("Vertical seams x (optional)", "",
                                    help="e.g. 982,1941,2901 - overrides the automatic search")
        seams_y_txt = st.text_input("Horizontal seams y (optional)", "",
                                    help="e.g. 748,1476,2203")
        drop_lines = st.checkbox("Remove lines along the seams", value=True)
        line_w = st.number_input("Max line width (px)", min_value=3, max_value=200,
                                 value=25, step=1)
        seam_margin = st.number_input("Ignore band around the seams (px)",
                                      min_value=0, max_value=100, value=0, step=1)

    with st.expander("Threshold", expanded=True):
        k_low = st.number_input("Low k (sigma)", min_value=1.0, max_value=20.0, value=4.0,
                                step=0.5, help="Extent of the contours. Higher = fewer objects.")
        k_high = st.number_input("High k (sigma)", min_value=1.0, max_value=30.0, value=6.0,
                                 step=0.5, help="Minimum peak to accept an object.")
        sigma = st.number_input("Gaussian smoothing", min_value=0.0, max_value=5.0, value=1.0,
                                step=0.5)
        mode = st.selectbox("Contrast map", ["deltaE", "max_rgb"],
                            help="deltaE: colour distance from the background (recommended). "
                                 "max_rgb: like 'Color mode = Multi' in ParticleFinder.")
        background = st.selectbox("Polarity (max_rgb only)", ["dark", "light"],
                                  help="dark = particles brighter than the background.")

    with st.expander("Morphology"):
        open_px = st.number_input("Open (radius px)", min_value=0, max_value=10, value=1, step=1)
        close_px = st.number_input("Close (radius px)", min_value=0, max_value=10, value=1, step=1)
        fill = st.checkbox("Fill holes", value=True)
        separate = st.checkbox("Separate touching particles (watershed)", value=False)
        edge = st.number_input("Exclude border band (px)", min_value=0, max_value=500,
                               value=20, step=1)

    with st.expander("Background"):
        bg_method = st.selectbox("Method", ["poly", "median"],
                                 help="poly: robust polynomial surface, follows the vignetting.")
        bg_order = st.number_input("Polynomial order", min_value=1, max_value=6, value=3, step=1)
        bg_window = st.number_input("Median window (px)", min_value=50, max_value=3000,
                                    value=400, step=50)

    with st.expander("Calibration and filters", expanded=True):
        calib = st.radio("Calibration", ["None (pixels only)", "From file (auto)", "Manual"])
        um_manual = None
        if calib == "Manual":
            um_manual = st.number_input("um per pixel", min_value=0.0001, value=0.25,
                                        format="%.4f", step=0.01)
        have_cal = calib != "None (pixels only)"
        min_area_px = st.number_input("Minimum area (px)", min_value=1, value=4, step=1)
        f_min_d = st.number_input("Minimum diameter (um, 0 = off)", min_value=0.0, value=0.0,
                                  step=0.5, disabled=not have_cal)
        f_max_d = st.number_input("Maximum diameter (um, 0 = off)", min_value=0.0, value=0.0,
                                  step=0.5, disabled=not have_cal)
        f_circ = st.number_input("Minimum circularity (0 = off)", min_value=0.0, max_value=1.0,
                                 value=0.0, step=0.05)
        f_sol = st.number_input("Minimum solidity (0 = off)", min_value=0.0, max_value=1.0,
                                value=0.0, step=0.05)
        f_con = st.number_input("Minimum peak contrast, sigma (0 = off)", min_value=0.0,
                                value=0.0, step=1.0)

    with st.expander("Output"):
        mask_mode = st.selectbox("Mask", ["same", "binary"],
                                 help="same: same channels as the input (RGB = 3 channels). "
                                      "binary: a single channel, smaller file.")
        mask_invert = st.checkbox("Black particles on white background", value=False)
        if SHARED:
            out_root = os.path.join(tempfile.gettempdir(), "output_streamlit")
        else:
            out_root = st.text_input("Output folder", os.path.join(os.getcwd(), "output_streamlit"))

um_param = None
if calib == "From file (auto)":
    um_param = "auto"
elif calib == "Manual":
    um_param = um_manual
if calib == "From file (auto)" and desc and not guess_um_from_desc(desc):
    st.warning("The file does not contain a usable calibration: choose 'Manual' or "
               "'None'.")

params = dict(
    tiles=(int(t_rows), int(t_cols)), seams_x=parse_list(seams_x_txt),
    seams_y=parse_list(seams_y_txt), auto_seams=auto_seams, seam_margin=int(seam_margin),
    drop_seam_lines=drop_lines, seam_line_width=int(line_w), mode=mode,
    background=background, k_low=float(k_low), k_high=float(k_high), sigma=float(sigma),
    open_px=int(open_px), close_px=int(close_px), fill=fill, separate=separate,
    edge=int(edge), bg_method=bg_method, bg_order=int(bg_order), bg_window=int(bg_window),
    um_per_px=um_param, min_area_px=int(min_area_px),
    min_diam_um=f_min_d or None, max_diam_um=f_max_d or None,
    min_circ=f_circ or None, min_solidity=f_sol or None, min_contrast=f_con or None,
    mask_mode=mask_mode, mask_invert=mask_invert)

if (f_min_d or f_max_d) and not have_cal:
    st.info("Filters in um require a calibration.")

# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
if st.button("Run analysis", type="primary", disabled=path is None) and path:
    bar = st.progress(0.0, text="Starting...")
    P = StProgress(bar)
    t_start = time.time()
    try:
        res = PD.analyze(path, params, P)
        stem = os.path.splitext(os.path.basename(path))[0]
        if SHARED:                       # per-session folder, cleaned at every new analysis
            import uuid
            sid = st.session_state.setdefault("sid", uuid.uuid4().hex[:8])
            outdir = os.path.join(out_root, sid, stem)
            shutil.rmtree(os.path.join(out_root, sid), ignore_errors=True)
        else:
            outdir = os.path.join(out_root, stem)
        out = PD.save_outputs(res, outdir, path, progress=P)
        P.close()
    except SystemExit as e:
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.exception(e)
        st.stop()

    df = pd.DataFrame(res["rows"])
    st.session_state["dl_cache"] = {}            # drop the files of the previous run
    st.session_state["res"] = dict(
        df=df, info=res["info"], um=res["um_per_px"], params=res["params"],
        saved=out["saved"], table=PD.compare_table(path, out["saved"][0]),
        outdir=outdir, elapsed=time.time() - t_start, times=P.times,
        preview=make_preview(res["rgb"], res["keep"]),
        mask_preview=make_mask_preview(res["keep"]),
        contrast=make_contrast_preview(res["cm"]),
        rgb=res["rgb"], keep=res["keep"], shape=res["rgb"].shape[:2], path=path)
    del res                      # free labels / contrast map

R = st.session_state.get("res")
if R is None:
    st.info("Upload an image, set the parameters in the sidebar and press 'Run analysis'.")
    st.stop()

# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
df, um = R["df"], R["um"]
dcol = "diam_um" if "diam_um" in df.columns else "diam_px"
unit = "um" if dcol == "diam_um" else "px"
all_ok = all(t[3] for t in R["table"])
stem = os.path.splitext(os.path.basename(R["path"]))[0]
mask_path, overlay_path = R["saved"][0], R["saved"][1]
ext = os.path.splitext(mask_path)[1]
outdir = R["outdir"]

st.success(f"Analysis completed in {R['elapsed']:.1f} s")
m = st.columns(4)
m[0].metric("Particles", len(df))
m[1].metric(f"Median diameter ({unit})", f"{df[dcol].median():.2f}" if len(df) else "-")
m[2].metric("Seam pixels removed", R["info"].get("seam_line_px", 0))
m[3].metric("Mask equal to input", "yes" if all_ok else "NO")

# ---- first page: mask and detected particles, each with its download button
left, right = st.columns(2)
with left:
    st.subheader("Mask")
    show_image(R["mask_preview"], "Reduced preview: white = particle. The downloaded mask "
               "has the same format, size and bit depth as the input.")
    file_download(f"mask ({ext})", mask_path, f"{stem}_mask{ext}", "mask")
with right:
    st.subheader("Detected particles")
    show_image(R["preview"], "Reduced preview with the contours. The full-resolution "
               "overlay is available for download.")
    file_download(f"overlay image ({ext})", overlay_path, f"{stem}_overlay{ext}", "overlay")

csv_path = os.path.join(outdir, "particles.csv")
if os.path.exists(csv_path):
    file_download("particle table (CSV)", csv_path, f"{stem}_particles.csv", "csv")

tabs = st.tabs(["Zoom", "Contrast", "Table", "Distribution", "Output and check"])

with tabs[0]:
    H, W = R["shape"]
    side_max = min(2400, max(W, H))
    if side_max > 300:
        size = st.slider("Window side (px)", 300, side_max, min(1200, side_max), step=50)
    else:
        size = side_max
    x0 = pos_slider("Start x", W - size)
    y0 = pos_slider("Start y", H - size)
    show_image(crop_overlay(R["rgb"], R["keep"], x0, y0, size),
               f"Pixels x {x0}-{min(W, x0 + size)}, y {y0}-{min(H, y0 + size)} "
               "(full resolution)")

with tabs[1]:
    show_image(R["contrast"], "Contrast after the background correction (sigma). If the "
               "correction is good, the background is uniform and the tiles are not visible.")

with tabs[2]:
    st.dataframe(df, use_container_width=True)
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"{stem}_particles.csv", mime="text/csv", key="dl_csv_tab")

with tabs[3]:
    if len(df):
        bins = st.slider("Number of bins", 5, 60, 20)
        counts, edges = np.histogram(df[dcol], bins=bins)
        centers = ((edges[:-1] + edges[1:]) / 2).round(2)
        st.bar_chart(pd.DataFrame({"particles": counts}, index=centers.astype(str)))
        st.caption(f"Equivalent diameter ({unit}) - bins of {edges[1] - edges[0]:.3g} {unit}")
    else:
        st.info("No particles to show.")

with tabs[4]:
    if SHARED:
        st.caption("Shared mode: the files live in a temporary folder on the server. "
                   "Use the download buttons.")
    else:
        st.write(f"Files saved in: `{outdir}`")
    tbl = pd.DataFrame(R["table"], columns=["Parameter", "Input", "Mask", "Equal"])
    tbl[["Input", "Mask"]] = tbl[["Input", "Mask"]].astype(str)
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    if all_ok:
        st.success("The mask is equal to the input (format, size, channels, bit depth, "
                   "resolution, ICC).")
    else:
        st.warning("There are differences between the mask and the input: see the table.")

    st.write("**Time per stage:** " + ", ".join(f"{n} {PD.Progress._fmt(t)}" for n, t in R["times"]))
    with st.expander("Parameters used"):
        st.json({k: (v if not isinstance(v, tuple) else list(v)) for k, v in R["params"].items()})

    st.subheader("More downloads")
    extra = []
    for sp in R["saved"][2:]:
        extra.append(("exact lossless mask (PNG)", sp, f"{stem}_mask_lossless.png", "lossless"))
    for fname, label in (("parameters.json", "parameters (JSON)"),
                         ("contrast_sigma.png", "contrast map (PNG)")):
        fp = os.path.join(outdir, fname)
        if os.path.exists(fp):
            extra.append((label, fp, f"{stem}_{fname}", fname))
    for label, fp, name, key in extra:
        file_download(label, fp, name, key)

    all_files = [mask_path, overlay_path] + [e[1] for e in extra] + \
        ([csv_path] if os.path.exists(csv_path) else [])
    total_mb = sum(os.path.getsize(f) for f in all_files) / 1e6
    zip_ok = total_mb <= 400
    want_zip = st.checkbox(f"Prepare a single ZIP with everything ({total_mb:.0f} MB)",
                           key="want_zip", disabled=not zip_ok,
                           help="Available up to 400 MB in total; above that, download the files one by one.")
    if not zip_ok:
        st.caption("Too large for an in-memory ZIP: use the individual downloads.")
    if want_zip and zip_ok:
        cache = st.session_state.setdefault("dl_cache", {})
        zkey = ("zip", tuple(sorted(all_files)), tuple(os.path.getmtime(f) for f in sorted(all_files)))
        if zkey not in cache:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:   # images are already compressed
                for f in all_files:
                    z.write(f, arcname=f"{stem}_{os.path.basename(f)}")
            cache[zkey] = buf.getvalue()
        st.download_button(f"Download {stem}_results.zip", cache[zkey],
                           file_name=f"{stem}_results.zip", mime="application/zip",
                           key="dl_zip")
