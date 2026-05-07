"""
Aplikasi Prediksi Harga Rumah — Berbasis Orange TreeModel
==========================================================
Model   : Orange Decision Tree (TreeModel)
Target  : Y house price of unit area  (regresi numerik)
Fitur   : X1 transaction date  (TimeVariable)
          X2 house age          (ContinuousVariable)
          X3 distance to the nearest MRT station  (ContinuousVariable)
          X4 number of convenience stores          (ContinuousVariable)
          X5 latitude           (ContinuousVariable)
          X6 longitude          (ContinuousVariable)

Deployment : Streamlit Cloud
File model : model_orange.pickle  ← rename dari treehouse.pkcls sebelum push
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# PATH MODEL — selalu gunakan path relatif agar kompatibel Streamlit Cloud.
# Jangan gunakan C:/Users/... atau /content/... atau path absolut lainnya.
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "model_orange.pickle"

# ---------------------------------------------------------------------------
# KONFIGURASI FITUR
# ⚠️  Nama key HARUS sama persis dengan nama kolom saat training di Orange!
#     (Diekstrak dari domain model treehouse.pkcls)
# ---------------------------------------------------------------------------
FEATURE_CONFIG = {
    "X1 transaction date": {
        "type": "time",
        "label": "X1 — Tanggal Transaksi",
        "min_year": 2012,
        "max_year": 2014,
        "default": date(2013, 6, 1),
        "help": "Tanggal transaksi properti. Data training: Agt 2012 – Jul 2013.",
    },
    "X2 house age": {
        "type": "numeric",
        "input": "slider",
        "label": "X2 — Usia Bangunan (tahun)",
        "min": 0.0,
        "max": 45.0,
        "default": 10.0,
        "step": 0.5,
        "help": "Usia bangunan rumah dalam tahun.",
    },
    "X3 distance to the nearest MRT station": {
        "type": "numeric",
        "input": "number",
        "label": "X3 — Jarak ke Stasiun MRT Terdekat (meter)",
        "min": 0.0,
        "max": 7000.0,
        "default": 500.0,
        "step": 10.0,
        "help": "Jarak Euclidean ke stasiun MRT terdekat dalam meter.",
    },
    "X4 number of convenience stores": {
        "type": "numeric",
        "input": "slider",
        "label": "X4 — Jumlah Toko Serba Ada di Sekitar",
        "min": 0,
        "max": 10,
        "default": 5,
        "step": 1,
        "help": "Jumlah minimarket / convenience store dalam radius dekat.",
    },
    "X5 latitude": {
        "type": "numeric",
        "input": "number",
        "label": "X5 — Latitude",
        "min": 24.93,
        "max": 25.01,
        "default": 24.97,
        "step": 0.0001,
        "help": "Koordinat lintang geografis (WGS-84). Contoh: 24.9700",
    },
    "X6 longitude": {
        "type": "numeric",
        "input": "number",
        "label": "X6 — Longitude",
        "min": 121.47,
        "max": 121.57,
        "default": 121.54,
        "step": 0.0001,
        "help": "Koordinat bujur geografis (WGS-84). Contoh: 121.5400",
    },
}

TARGET_LABEL = "Y house price of unit area"
TARGET_UNIT  = "10.000 TWD / ping"


# ---------------------------------------------------------------------------
# FUNGSI: Load Model
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="⏳ Memuat model Decision Tree…")
def load_model():
    """
    Memuat Orange TreeModel dari file pickle.
    Menggunakan st.cache_resource agar model tidak di-load ulang
    setiap kali ada interaksi pengguna.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {MODEL_PATH}\n\n"
            "Pastikan:\n"
            "1. File 'model_orange.pickle' sudah di-upload ke repository GitHub.\n"
            "2. Nama file sudah di-rename dari 'treehouse.pkcls' → 'model_orange.pickle'.\n"
            "3. File berada di folder yang sama dengan app.py."
        )
    with open(MODEL_PATH, "rb") as f:
        mdl = pickle.load(f)
    return mdl


# ---------------------------------------------------------------------------
# FUNGSI: Konversi date → Unix timestamp (detik) untuk Orange TimeVariable
# ---------------------------------------------------------------------------
def date_to_unix(d) -> float:
    """Konversi Python date ke Unix timestamp float (detik sejak epoch)."""
    epoch = date(1970, 1, 1)
    if isinstance(d, date):
        delta = d - epoch
        return float(delta.days * 86400)
    return float(d)


# ---------------------------------------------------------------------------
# FUNGSI: Input Form
# ---------------------------------------------------------------------------
def create_input_form():
    """Membuat form input sesuai FEATURE_CONFIG dan mengembalikan nilainya."""
    input_data = {}

    with st.form("prediction_form"):
        st.subheader("📋 Masukkan Data Properti")
        col1, col2 = st.columns(2)
        items = list(FEATURE_CONFIG.items())

        for idx, (feat_name, cfg) in enumerate(items):
            col = col1 if idx % 2 == 0 else col2
            with col:
                label    = cfg["label"]
                help_txt = cfg.get("help", "")

                if cfg["type"] == "time":
                    val = st.date_input(
                        label=label,
                        value=cfg["default"],
                        min_value=date(cfg["min_year"], 1, 1),
                        max_value=date(cfg["max_year"], 12, 31),
                        help=help_txt,
                    )
                elif cfg["input"] == "slider":
                    val = st.slider(
                        label=label,
                        min_value=cfg["min"],
                        max_value=cfg["max"],
                        value=cfg["default"],
                        step=cfg.get("step", 1),
                        help=help_txt,
                    )
                else:  # number_input
                    step = float(cfg.get("step", 1.0))
                    fmt  = "%.4f" if step < 0.01 else "%.2f"
                    val = st.number_input(
                        label=label,
                        min_value=float(cfg["min"]),
                        max_value=float(cfg["max"]),
                        value=float(cfg["default"]),
                        step=step,
                        format=fmt,
                        help=help_txt,
                    )

                input_data[feat_name] = val

        st.markdown("---")
        submitted = st.form_submit_button(
            "🔮 Prediksi Harga", use_container_width=True, type="primary"
        )

    return submitted, input_data


# ---------------------------------------------------------------------------
# FUNGSI: Prediksi via scikit-learn-like API
# ---------------------------------------------------------------------------
def predict_sklearn(model, input_df: pd.DataFrame):
    """Coba prediksi dengan model.predict(DataFrame)."""
    prediction = model.predict(input_df)
    return prediction, None


# ---------------------------------------------------------------------------
# FUNGSI: Prediksi via Orange API (fallback)
# ---------------------------------------------------------------------------
def predict_orange(model, input_data: dict):
    """
    Fallback: bangun Orange.data.Table dari input lalu jalankan prediksi.
    Digunakan jika model tidak memiliki antarmuka scikit-learn.
    """
    try:
        import Orange.data as od
    except ImportError:
        raise ImportError(
            "Library 'orange3' belum ter-install. "
            "Pastikan 'orange3' ada di requirements.txt."
        )

    domain_attrs = []
    row_values   = []

    for feat_name, cfg in FEATURE_CONFIG.items():
        raw = input_data[feat_name]
        if cfg["type"] == "time":
            var = od.TimeVariable(feat_name)
            row_values.append(date_to_unix(raw))
        else:
            var = od.ContinuousVariable(feat_name)
            row_values.append(float(raw))
        domain_attrs.append(var)

    target_var = od.ContinuousVariable(TARGET_LABEL)
    domain     = od.Domain(domain_attrs, class_vars=target_var)

    X          = np.array([row_values], dtype=float)
    Y          = np.full((1, 1), np.nan, dtype=float)
    orange_tbl = od.Table.from_numpy(domain, X, Y)

    result = model(orange_tbl)

    if hasattr(result, "__len__"):
        return float(result[0]), None
    return float(result), None


# ---------------------------------------------------------------------------
# FUNGSI: Tampilkan Hasil Prediksi
# ---------------------------------------------------------------------------
def display_results(prediction: float, input_data: dict):
    """Tampilkan ringkasan input dan nilai prediksi harga."""
    st.markdown("---")
    st.subheader("📊 Hasil Prediksi")

    # Tabel ringkasan input
    with st.expander("🔍 Data Input yang Digunakan", expanded=True):
        rows = [
            {"Fitur": FEATURE_CONFIG[k]["label"], "Nilai": str(v)}
            for k, v in input_data.items()
        ]
        st.dataframe(
            pd.DataFrame(rows).set_index("Fitur"),
            use_container_width=True,
        )

    # Nilai prediksi
    pred = float(prediction)
    st.success(
        f"**🏠 Prediksi Harga Unit Rumah:** `{pred:.2f}` {TARGET_UNIT}"
    )

    # Progress bar sebagai indikator harga
    max_ref = 120.0
    pct     = min(max(pred / max_ref, 0.0), 1.0)
    color   = "#2ecc71" if pct < 0.4 else "#f39c12" if pct < 0.7 else "#e74c3c"

    st.markdown(
        f"""
        <div style="background:#e0e0e0;border-radius:8px;
                    height:22px;overflow:hidden;margin:8px 0 4px">
            <div style="width:{pct*100:.1f}%;background:{color};
                        height:100%;border-radius:8px;">
            </div>
        </div>
        <span style="font-size:0.8em;color:#666;">
            Skala referensi: 0 — {max_ref:.0f} {TARGET_UNIT}
        </span>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "💡 **Tentang satuan:** 1 unit = 10.000 TWD per *ping* "
        "(satuan luas Taiwan; 1 ping ≈ 3,3 m²). "
        "Dataset: transaksi properti di Sindian Dist., New Taipei City, Taiwan (2012–2013)."
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Prediksi Harga Rumah",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🏠 Panduan Penggunaan")
        st.markdown(
            """
            **Langkah-langkah:**
            1. Isi semua field di form utama.
            2. Klik **🔮 Prediksi Harga**.
            3. Lihat hasil prediksi di bawah form.

            ---
            **Tentang Model**

            Model: **Decision Tree** (Orange TreeModel)
            Dataset: *Real Estate Valuation*
            (New Taipei City, Taiwan, 2012–2013)

            File `model_orange.pickle` disimpan di
            repository GitHub yang sama dengan `app.py`.

            ---
            **Deskripsi Fitur**

            | Kode | Keterangan |
            |------|------------|
            | X1 | Tanggal transaksi |
            | X2 | Usia bangunan (thn) |
            | X3 | Jarak ke MRT (m) |
            | X4 | Jumlah toko serba ada |
            | X5 | Latitude |
            | X6 | Longitude |
            | **Y** | **Harga (target)** |
            """
        )
        st.caption("Streamlit Cloud · Orange Data Mining · TreeModel")

    # ── Header ───────────────────────────────────────────────────────────
    st.title("🏠 Aplikasi Prediksi Harga Rumah")
    st.markdown(
        "Aplikasi ini menggunakan model *machine learning* (**Decision Tree**) "
        "hasil training dari **Orange Data Mining** dan dijalankan melalui "
        "**Streamlit Cloud**. "
        "Masukkan data properti pada form di bawah, lalu tekan **Prediksi Harga**."
    )

    # ── Load Model ───────────────────────────────────────────────────────
    model = None
    try:
        model = load_model()
        st.sidebar.success("✅ Model berhasil dimuat.")
    except FileNotFoundError as exc:
        st.error(f"**File model tidak ditemukan.**\n\n```\n{exc}\n```")
        st.stop()
    except Exception as exc:
        st.error(
            "**Gagal memuat model.**\n\n"
            "Pastikan `model_orange.pickle` adalah file Orange pickle yang valid.\n\n"
            f"`{exc}`"
        )
        st.stop()

    # ── Form & Prediksi ───────────────────────────────────────────────────
    submitted, input_data = create_input_form()

    if submitted:
        prediction = None
        success    = False

        # Percobaan 1: scikit-learn API
        try:
            row = {}
            for feat_name, cfg in FEATURE_CONFIG.items():
                if cfg["type"] == "time":
                    row[feat_name] = date_to_unix(input_data[feat_name])
                else:
                    row[feat_name] = float(input_data[feat_name])
            input_df   = pd.DataFrame([row], columns=list(FEATURE_CONFIG.keys()))
            pred_raw, _ = predict_sklearn(model, input_df)
            prediction  = float(pred_raw) if hasattr(pred_raw, "__len__") else float(pred_raw)
            success     = True
        except Exception as err_sk:
            st.warning(
                f"Antarmuka scikit-learn tidak tersedia (`{err_sk}`). "
                "Mencoba Orange API…"
            )

        # Percobaan 2: Orange API (fallback)
        if not success:
            try:
                prediction, _ = predict_orange(model, input_data)
                success = True
            except ImportError as ie:
                st.error(f"**Library Orange tidak tersedia.**\n\n`{ie}`")
            except KeyError as ke:
                st.error(
                    f"**Nama kolom tidak cocok dengan fitur training.**\n\n"
                    f"Kolom tidak dikenali: `{ke}`\n\n"
                    "Sesuaikan nama key di `FEATURE_CONFIG` dengan nama kolom di Orange."
                )
            except Exception as err_or:
                st.error(
                    "**Prediksi gagal.** Kemungkinan penyebab:\n"
                    "- Format domain Orange tidak cocok.\n"
                    "- Jumlah/urutan fitur tidak sesuai model.\n\n"
                    f"`{err_or}`"
                )

        if success and prediction is not None:
            display_results(prediction, input_data)


if __name__ == "__main__":
    main()
