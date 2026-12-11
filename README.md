# Rilevamento particelle su immagine ottica

App Streamlit (`app.py`) e script da riga di comando (`particle_detect.py`) per
rilevare particelle su immagini ottiche, anche mosaici a piu' tessere.
Maschera e overlay vengono salvati con lo stesso formato, dimensioni e metadati dell'input.

## Uso in locale

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Riga di comando:

```
python particle_detect.py immagine.tif --tiles 11x8 --um-per-px auto --min-diam-um 2
```

## Online (Streamlit Community Cloud)

1. Carica questa cartella su un repository GitHub.
2. Su https://share.streamlit.io crea una nuova app: repository, ramo `main`, file `app.py`.
3. (Consigliato) In *Advanced settings > Secrets* aggiungi `APP_PASSWORD = "scegli-una-password"`.

Sul server l'app passa da sola in "modalita' condivisa": niente percorsi locali, risultati da
scaricare dal browser, limite alla dimensione dell'immagine (25 megapixel).

## Variabili d'ambiente

| Variabile | Effetto |
|---|---|
| `APP_PASSWORD` | chiede una password prima di mostrare l'app |
| `PF_SHARED=1` | forza la modalita' condivisa (automatica su Community Cloud) |
| `PF_MAX_MP` | limite in megapixel (default 25 in modalita' condivisa, nessuno in locale) |

Non mettere su GitHub immagini o dati dei campioni.
