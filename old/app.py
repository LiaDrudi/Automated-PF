#!/usr/bin/env python3
"""
App Streamlit per il rilevamento di particelle (usa particle_detect.py).

Avvio (dalla cartella che contiene app.py e particle_detect.py):
    pip install -r requirements.txt
    streamlit run app.py

Per file molto grandi usa "Percorso locale" invece del caricamento dal browser.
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

st.set_page_config(page_title="Rilevamento particelle", layout="wide")

# Modalita' "condivisa" (server, Streamlit Community Cloud): si attiva da sola quando
# l'app gira in /mount/ (Community Cloud) oppure con PF_SHARED=1. In questa modalita':
#   - niente "Percorso locale" (altrimenti chiunque potrebbe leggere file del server)
#   - i risultati vanno in una cartella temporanea per sessione (si scarica dal browser)
#   - limite alla dimensione dell'immagine (PF_MAX_MP, default 25 megapixel)
SHARED = os.environ.get("PF_SHARED") == "1" or os.getcwd().startswith("/mount/")
MAX_MP = float(os.environ.get("PF_MAX_MP", "25" if SHARED else "0"))

# Password opzionale: se la variabile d'ambiente APP_PASSWORD e' impostata,
# l'app chiede la password prima di mostrare qualsiasi cosa (utile se la condividi).
_pw = os.environ.get("APP_PASSWORD")
if _pw:
    _entered = st.text_input("Password", type="password")
    if not _entered or not hmac.compare_digest(_entered.encode(), _pw.encode()):
        if _entered:
            st.error("Password errata.")
        st.stop()


# --------------------------------------------------------------------------
# barra di avanzamento Streamlit (stessa logica della barra da terminale)
# --------------------------------------------------------------------------
class StProgress(PD.Progress):
    def __init__(self, bar):
        super().__init__(enabled=True)
        self.bar = bar

    def _emit(self, overall, el, eta, extra, force):
        eta_txt = f"ETA {self._fmt(eta)}" if eta is not None else "ETA --:--"
        self.bar.progress(
            float(min(max(overall, 0.0), 1.0)),
            text=f"{overall * 100:.0f}%  |  trascorso {self._fmt(el)}  |  "
                 f"{eta_txt}  |  {self.cur or ''} {extra}")

    def _finish(self, el):
        self.bar.progress(1.0, text=f"Completato in {self._fmt(el)}")


# --------------------------------------------------------------------------
# utilita'
# --------------------------------------------------------------------------
def guess_um_from_desc(d):
    """um/px dalla risoluzione del file (se presente e con unita' nota)."""
    res, unit = d.get("risoluzione"), d.get("unita")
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
        st.warning(f"Valori non validi: '{text}' (usa numeri separati da virgola)")
        return None


def make_preview(rgb, keep, max_side=1800):
    """Anteprima ridotta con i contorni (l'overlay a piena risoluzione e' nei file)."""
    h, w = rgb.shape[:2]
    f = min(1.0, max_side / max(h, w))
    sw, sh = max(1, int(w * f)), max(1, int(h * f))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    km = cv2.resize(keep.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_AREA) > 40
    cnts, _ = cv2.findContours(km.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(small, cnts, -1, (0, 255, 255), 1)
    return small


def make_contrast_preview(cm, max_side=1800):
    z = np.clip((cm + 2) / 14, 0, 1)
    h, w = z.shape
    f = min(1.0, max_side / max(h, w))
    return cv2.resize((z * 255).astype(np.uint8), (max(1, int(w * f)), max(1, int(h * f))),
                      interpolation=cv2.INTER_AREA)


def crop_overlay(rgb, keep, x0, y0, size):
    h, w = rgb.shape[:2]
    x1, y1 = min(w, x0 + size), min(h, y0 + size)
    crop = rgb[y0:y1, x0:x1].copy()
    cnts, _ = cv2.findContours(keep[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, cnts, -1, (0, 255, 255), 1)
    return crop


def show_image(img, caption=None):
    """st.image a larghezza piena, compatibile con versioni diverse di Streamlit."""
    try:
        st.image(img, caption=caption, use_container_width=True)
    except TypeError:
        st.image(img, caption=caption, use_column_width=True)


def pos_slider(label, upper):
    """Slider di posizione; se non c'e' spazio per muoversi restituisce 0."""
    if upper <= 0:
        return 0
    return st.slider(label, 0, int(upper), 0, step=max(1, min(50, int(upper))))


MIME = {".tif": "image/tiff", ".tiff": "image/tiff", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".png": "image/png"}


# --------------------------------------------------------------------------
# titolo e origine del file
# --------------------------------------------------------------------------
st.title("Rilevamento particelle su immagine ottica")
st.caption("Correzione dello sfondo per tessera, soglia in sigma, filtri e maschera "
           "salvata con lo stesso formato dell'input.")

if SHARED:
    src_mode = "Carica file"
    st.caption(f"Modalita' condivisa: carica un'immagine (max {MAX_MP:g} megapixel). "
               "I risultati si scaricano dalla scheda 'Output e verifica'.")
else:
    src_mode = st.radio("Origine del file", ["Carica file", "Percorso locale"], horizontal=True)
path = None
if src_mode == "Carica file":
    up = st.file_uploader("Immagine (TIFF, JPG, PNG)", type=["tif", "tiff", "jpg", "jpeg", "png"])
    if up is not None:
        key = (up.name, up.size)
        if st.session_state.get("up_key") != key:
            old = st.session_state.get("up_path")
            if old:                                  # elimina il file caricato prima
                shutil.rmtree(os.path.dirname(old), ignore_errors=True)
            tmpdir = tempfile.mkdtemp(prefix="pf_")
            tmp_path = os.path.join(tmpdir, up.name)
            with open(tmp_path, "wb") as f:
                f.write(up.getbuffer())
            st.session_state["up_key"] = key
            st.session_state["up_path"] = tmp_path
        path = st.session_state["up_path"]
else:
    typed = st.text_input("Percorso completo del file", "").strip().strip('"')
    if typed:
        if os.path.isfile(typed):
            path = typed
        else:
            st.error("File non trovato.")

desc = None
if path:
    try:
        desc = PD.describe_file(path)
    except Exception as e:  # file illeggibile
        st.error(f"Impossibile leggere l'intestazione del file: {e}")
        path = None
if desc and MAX_MP and desc["larghezza"] * desc["altezza"] / 1e6 > MAX_MP:
    st.error(f"Immagine troppo grande per questo server: "
             f"{desc['larghezza'] * desc['altezza'] / 1e6:.0f} megapixel (massimo {MAX_MP:g}). "
             "Usa l'app in locale oppure riduci l'immagine.")
    path = None
if desc:
    guess = guess_um_from_desc(desc)
    c = st.columns(5)
    c[0].metric("Formato", desc["formato"])
    c[1].metric("Dimensioni", f"{desc['larghezza']} x {desc['altezza']} px")
    c[2].metric("Canali", str(desc["canali"]))
    c[3].metric("Profondita'", desc["dtype"])
    c[4].metric("Calibrazione nel file", f"{guess:.4g} um/px" if guess else "non presente")


# --------------------------------------------------------------------------
# parametri (barra laterale)
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Parametri")

    with st.expander("Mosaico", expanded=True):
        t_rows = st.number_input("Righe di tessere", min_value=1, max_value=40, value=1, step=1,
                                 help="Quante tessere in verticale. 1x1 = immagine singola.")
        t_cols = st.number_input("Colonne di tessere", min_value=1, max_value=40, value=1, step=1,
                                 help="Quante tessere in orizzontale.")
        auto_seams = st.checkbox("Trova le giunzioni automaticamente", value=True,
                                 help="Altrimenti divide in parti uguali.")
        seams_x_txt = st.text_input("Giunzioni verticali x (opzionale)", "",
                                    help="es. 982,1941,2901 - sostituisce la ricerca automatica")
        seams_y_txt = st.text_input("Giunzioni orizzontali y (opzionale)", "",
                                    help="es. 748,1476,2203")
        drop_lines = st.checkbox("Rimuovi le linee lungo le giunzioni", value=True)
        line_w = st.number_input("Larghezza max linee (px)", min_value=3, max_value=200,
                                 value=25, step=1)
        seam_margin = st.number_input("Ignora fascia attorno alle giunzioni (px)",
                                      min_value=0, max_value=100, value=0, step=1)

    with st.expander("Soglia", expanded=True):
        k_low = st.number_input("k basso (sigma)", min_value=1.0, max_value=20.0, value=4.0,
                                step=0.5, help="Estensione dei contorni. Piu' alto = meno oggetti.")
        k_high = st.number_input("k alto (sigma)", min_value=1.0, max_value=30.0, value=6.0,
                                 step=0.5, help="Picco minimo per accettare un oggetto.")
        sigma = st.number_input("Smoothing gaussiano", min_value=0.0, max_value=5.0, value=1.0,
                                step=0.5)
        mode = st.selectbox("Mappa di contrasto", ["deltaE", "max_rgb"],
                            help="deltaE: distanza di colore dallo sfondo (consigliata). "
                                 "max_rgb: come 'Color mode = Multi' di ParticleFinder.")
        background = st.selectbox("Polarita' (solo max_rgb)", ["dark", "light"],
                                  help="dark = particelle piu' chiare dello sfondo.")

    with st.expander("Morfologia"):
        open_px = st.number_input("Open (raggio px)", min_value=0, max_value=10, value=1, step=1)
        close_px = st.number_input("Close (raggio px)", min_value=0, max_value=10, value=1, step=1)
        fill = st.checkbox("Riempi i buchi", value=True)
        separate = st.checkbox("Separa particelle a contatto (watershed)", value=False)
        edge = st.number_input("Escludi fascia di bordo (px)", min_value=0, max_value=500,
                               value=20, step=1)

    with st.expander("Sfondo"):
        bg_method = st.selectbox("Metodo", ["poly", "median"],
                                 help="poly: superficie polinomiale robusta, segue la vignettatura.")
        bg_order = st.number_input("Ordine del polinomio", min_value=1, max_value=6, value=3, step=1)
        bg_window = st.number_input("Finestra mediana (px)", min_value=50, max_value=3000,
                                    value=400, step=50)

    with st.expander("Calibrazione e filtri", expanded=True):
        calib = st.radio("Calibrazione", ["Nessuna (solo pixel)", "Dal file (auto)", "Manuale"])
        um_manual = None
        if calib == "Manuale":
            um_manual = st.number_input("um per pixel", min_value=0.0001, value=0.25,
                                        format="%.4f", step=0.01)
        have_cal = calib != "Nessuna (solo pixel)"
        min_area_px = st.number_input("Area minima (px)", min_value=1, value=4, step=1)
        f_min_d = st.number_input("Diametro minimo (um, 0 = off)", min_value=0.0, value=0.0,
                                  step=0.5, disabled=not have_cal)
        f_max_d = st.number_input("Diametro massimo (um, 0 = off)", min_value=0.0, value=0.0,
                                  step=0.5, disabled=not have_cal)
        f_circ = st.number_input("Circolarita' minima (0 = off)", min_value=0.0, max_value=1.0,
                                 value=0.0, step=0.05)
        f_sol = st.number_input("Solidita' minima (0 = off)", min_value=0.0, max_value=1.0,
                                value=0.0, step=0.05)
        f_con = st.number_input("Contrasto di picco minimo, sigma (0 = off)", min_value=0.0,
                                value=0.0, step=1.0)

    with st.expander("Output"):
        mask_mode = st.selectbox("Maschera", ["same", "binary"],
                                 help="same: stessi canali dell'input (RGB = 3 canali). "
                                      "binary: un solo canale, file piu' piccolo.")
        mask_invert = st.checkbox("Particelle nere su sfondo bianco", value=False)
        if SHARED:
            out_root = os.path.join(tempfile.gettempdir(), "output_streamlit")
        else:
            out_root = st.text_input("Cartella di output", os.path.join(os.getcwd(), "output_streamlit"))

um_param = None
if calib == "Dal file (auto)":
    um_param = "auto"
elif calib == "Manuale":
    um_param = um_manual
if calib == "Dal file (auto)" and desc and not guess_um_from_desc(desc):
    st.warning("Il file non contiene una calibrazione utilizzabile: scegli 'Manuale' o "
               "'Nessuna'.")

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
    st.info("I filtri in um richiedono una calibrazione.")

# --------------------------------------------------------------------------
# esecuzione
# --------------------------------------------------------------------------
if st.button("Avvia analisi", type="primary", disabled=path is None) and path:
    bar = st.progress(0.0, text="Avvio...")
    P = StProgress(bar)
    t_start = time.time()
    try:
        res = PD.analyze(path, params, P)
        stem = os.path.splitext(os.path.basename(path))[0]
        if SHARED:                       # cartella per sessione, pulita a ogni nuova analisi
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

    rows = res["rows"]
    df = pd.DataFrame(rows)
    st.session_state["res"] = dict(
        df=df, info=res["info"], um=res["um_per_px"], params=res["params"],
        saved=out["saved"], table=PD.compare_table(path, out["saved"][0]),
        outdir=outdir, elapsed=time.time() - t_start, times=P.times,
        preview=make_preview(res["rgb"], res["keep"]),
        contrast=make_contrast_preview(res["cm"]),
        rgb=res["rgb"], keep=res["keep"], shape=res["rgb"].shape[:2], path=path)
    del res                      # libera labels / mappa di contrasto

R = st.session_state.get("res")
if R is None:
    st.info("Carica un'immagine, imposta i parametri nella barra laterale e premi "
            "'Avvia analisi'.")
    st.stop()

# --------------------------------------------------------------------------
# risultati
# --------------------------------------------------------------------------
df, um = R["df"], R["um"]
dcol = "diam_um" if "diam_um" in df.columns else "diam_px"
unit = "um" if dcol == "diam_um" else "px"
all_ok = all(t[3] for t in R["table"])

st.success(f"Analisi completata in {R['elapsed']:.1f} s")
m = st.columns(4)
m[0].metric("Particelle", len(df))
m[1].metric(f"Diametro mediano ({unit})", f"{df[dcol].median():.2f}" if len(df) else "-")
m[2].metric("Giunzioni rimosse (px)", R["info"].get("seam_line_px", 0))
m[3].metric("Maschera uguale all'input", "si'" if all_ok else "NO")

tabs = st.tabs(["Anteprima", "Zoom", "Contrasto", "Tabella", "Distribuzione", "Output e verifica"])

with tabs[0]:
    show_image(R["preview"], "Anteprima ridotta con i contorni; l'overlay a piena "
               "risoluzione e' salvato nella cartella di output.")

with tabs[1]:
    H, W = R["shape"]
    side_max = min(2400, max(W, H))
    if side_max > 300:
        size = st.slider("Lato della finestra (px)", 300, side_max,
                         min(1200, side_max), step=50)
    else:
        size = side_max
    x0 = pos_slider("x iniziale", W - size)
    y0 = pos_slider("y iniziale", H - size)
    show_image(crop_overlay(R["rgb"], R["keep"], x0, y0, size),
               f"Pixel x {x0}-{min(W, x0 + size)}, y {y0}-{min(H, y0 + size)} "
               "(piena risoluzione)")

with tabs[2]:
    show_image(R["contrast"], "Contrasto dopo la correzione dello sfondo (sigma). Se la "
               "correzione e' buona, il fondo e' uniforme e le tessere non si vedono.")

with tabs[3]:
    st.dataframe(df, use_container_width=True)
    st.download_button("Scarica CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="particelle.csv", mime="text/csv")

with tabs[4]:
    if len(df):
        bins = st.slider("Numero di classi", 5, 60, 20)
        counts, edges = np.histogram(df[dcol], bins=bins)
        centers = ((edges[:-1] + edges[1:]) / 2).round(2)
        st.bar_chart(pd.DataFrame({"particelle": counts}, index=centers.astype(str)))
        st.caption(f"Diametro equivalente ({unit}) - classi di {edges[1] - edges[0]:.3g} {unit}")
    else:
        st.info("Nessuna particella da mostrare.")

with tabs[5]:
    st.write(f"File salvati in: `{R['outdir']}`")
    tbl = pd.DataFrame(R["table"], columns=["Parametro", "Input", "Maschera", "Uguale"])
    tbl[["Input", "Maschera"]] = tbl[["Input", "Maschera"]].astype(str)
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    if all_ok:
        st.success("La maschera e' uguale all'input (formato, dimensioni, canali, "
                   "profondita', risoluzione, ICC).")
    else:
        st.warning("Ci sono differenze tra maschera e input: vedi la tabella.")

    st.write("**Tempi per fase:** " + ", ".join(f"{n} {PD.Progress._fmt(t)}" for n, t in R["times"]))
    with st.expander("Parametri usati"):
        st.json({k: (v if not isinstance(v, tuple) else list(v)) for k, v in R["params"].items()})

    st.subheader("Download")
    stem = os.path.splitext(os.path.basename(R["path"]))[0]
    ext = os.path.splitext(R["saved"][0])[1]
    st.caption(f"Maschera e immagine con i contorni vengono scaricate nello stesso formato "
               f"dell'input ({ext}), con le stesse dimensioni, profondita' e metadati. "
               "Se l'app e' condivisa, i file sul server non sono accessibili da te: "
               "usa questi pulsanti.")

    cache = st.session_state.setdefault("dl_cache", {})

    def get_bytes(path, wanted):
        """Legge il file solo se richiesto e lo tiene in cache (le schede si
        rieseguono a ogni interazione: senza cache rileggerebbe centinaia di MB)."""
        key = (path, os.path.getmtime(path))
        if not wanted:
            cache.pop(key, None)
            return None
        if key not in cache:
            with open(path, "rb") as f:
                cache[key] = f.read()
        return cache[key]

    outdir = R["outdir"]
    big = [("Immagine con i contorni (overlay)", R["saved"][1], f"{stem}_overlay{ext}"),
           ("Maschera", R["saved"][0], f"{stem}_maschera{ext}")]
    for sp in R["saved"][2:]:
        big.append(("Maschera esatta senza perdita (PNG)", sp, f"{stem}_maschera_lossless.png"))
    for label, sp, dl_name in big:
        c1, c2 = st.columns([3, 2])
        mb = os.path.getsize(sp) / 1e6
        want = c1.checkbox(f"{label} - {mb:.1f} MB", key=f"want_{dl_name}",
                           help="Attiva per preparare il download (file grandi).")
        data = get_bytes(sp, want)
        if data is not None:
            c2.download_button(f"Scarica {dl_name}", data, file_name=dl_name,
                               mime=MIME.get(os.path.splitext(sp)[1].lower(),
                                             "application/octet-stream"),
                               key=f"dl_{dl_name}")

    small = [("particelle.csv", "text/csv"), ("parametri.json", "application/json"),
             ("contrasto_sigma.png", "image/png")]
    cols = st.columns(len(small))
    for col, (fname, mime) in zip(cols, small):
        fp = os.path.join(outdir, fname)
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                col.download_button(f"Scarica {fname}", f.read(), file_name=f"{stem}_{fname}",
                                    mime=mime, key=f"dl_{fname}")

    all_files = [sp for _, sp, _ in big] + [os.path.join(outdir, f) for f, _ in small
                                            if os.path.exists(os.path.join(outdir, f))]
    total_mb = sum(os.path.getsize(f) for f in all_files) / 1e6
    zip_ok = total_mb <= 400
    want_zip = st.checkbox(f"Prepara un unico file ZIP con tutto ({total_mb:.0f} MB)",
                           key="want_zip", disabled=not zip_ok,
                           help="Disponibile fino a 400 MB totali; oltre, scarica i file singoli.")
    if not zip_ok:
        st.caption("Troppo grande per uno ZIP in memoria: usa i download singoli.")
    if want_zip and zip_ok:
        zkey = ("zip", tuple(sorted(all_files)), tuple(os.path.getmtime(f) for f in sorted(all_files)))
        if zkey not in cache:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:   # immagini gia' compresse
                for f in all_files:
                    z.write(f, arcname=f"{stem}_{os.path.basename(f)}")
            cache[zkey] = buf.getvalue()
        st.download_button(f"Scarica {stem}_risultati.zip", cache[zkey],
                           file_name=f"{stem}_risultati.zip", mime="application/zip",
                           key="dl_zip")
    elif not want_zip:
        for k in [k for k in cache if k and k[0] == "zip"]:
            cache.pop(k, None)
