"""Dashboard NIDS — Klasifikasi Trafik Normal vs Serangan (CICIDS2017 + Random Forest).

Menjalankan:
    streamlit run streamlit_app.py

Catatan ruang lingkup: dashboard ini menjalankan inferensi model pada aliran flow
(replay / unggah CSV). Belum terhubung ke eBPF XDP, sehingga hasilnya belum
merupakan bukti sistem real-time pada jaringan produksi.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "rf_cicids2017.joblib"
META_PATH = BASE / "models" / "metadata.json"
STREAM_PATH = BASE / "models" / "sample_stream.csv"

st.set_page_config(
    page_title="NIDS CICIDS2017 · Random Forest",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Pemuatan artefak
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Memuat model Random Forest…")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metadata():
    return json.loads(META_PATH.read_text())


@st.cache_data(show_spinner="Memuat cuplikan flow…")
def load_stream():
    return pd.read_csv(STREAM_PATH)


def model_size_mb(path: Path) -> float:
    return path.stat().st_size / 1e6 if path.exists() else 0.0


def predict_frame(model, meta, df: pd.DataFrame):
    """Prediksi DataFrame flow mentah -> (probabilitas serangan, keputusan)."""
    feats = meta["features_used"]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} fitur tidak ditemukan pada berkas: {', '.join(missing[:8])}"
            + (" …" if len(missing) > 8 else "")
        )
    X = df[feats].replace([np.inf, -np.inf], np.nan)
    t0 = time.perf_counter()
    proba = model.predict_proba(X)[:, 1]
    elapsed = time.perf_counter() - t0
    return proba, elapsed


if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "Artefak model belum tersedia.\n\n"
        f"Letakkan `rf_cicids2017.joblib` dan `metadata.json` pada folder `{BASE / 'models'}`.\n\n"
        "Keduanya dihasilkan oleh notebook `KLASIFIKASI_RF_CICIDS2017.ipynb` "
        "(sel *Ekspor artefak*)."
    )
    st.stop()

model = load_model()
meta = load_metadata()
features = meta["features_used"]
threshold_default = float(meta.get("threshold", 0.5))
model_mb = model_size_mb(MODEL_PATH)
test_metrics = meta.get("metrics_test", {})
resource = meta.get("resource", {})
sampling = meta.get("sampling", {})
sampling_note = (
    f"maksimum {sampling['max_rows_per_label']:,} per label"
    if sampling.get("max_rows_per_label") else "tanpa pembatasan (seluruh data dalam ruang lingkup)"
)

process = psutil.Process()
if "cpu_base" not in st.session_state:
    process.cpu_percent(interval=None)
    st.session_state.cpu_base = True


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🛡️ NIDS · Random Forest")
    st.caption(
        f"Model: {meta.get('model_name', 'Random Forest')}\n\n"
        f"{meta.get('n_features_used', len(features))} fitur · "
        f"{resource.get('n_estimators', '—')} pohon · {model_mb:.2f} MB"
    )
    st.divider()

    threshold = st.slider(
        "Ambang probabilitas serangan",
        min_value=0.10, max_value=0.90,
        value=min(max(threshold_default, 0.10), 0.90), step=0.05,
        help="Flow diklasifikasikan sebagai serangan bila probabilitas ≥ ambang ini.",
    )

    st.markdown("#### Simulasi aliran flow")
    running = st.toggle("Jalankan replay", value=True)
    tick = st.select_slider("Interval perbarui", options=[0.5, 1.0, 2.0, 3.0], value=1.0,
                            format_func=lambda v: f"{v:g} s")
    batch_size = st.slider("Flow per interval", 1, 100, 10)
    loop_stream = st.toggle("Ulangi dari awal setelah data habis", value=True)

    if st.button("Reset penghitung"):
        for key in ("cursor", "series", "recent", "conf", "total", "attacks"):
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    st.caption(
        f"Data uji: {meta.get('n_test', 0):,} flow  \n"
        f"Bersih: {meta.get('n_rows_after_cleaning', 0):,} flow  \n"
        f"Dilatih: {str(meta.get('trained_at_utc', ''))[:19].replace('T', ' ')} UTC"
    )
    if sampling.get("max_rows_per_label"):
        st.warning(
            f"Model ini dilatih pada maksimum {sampling['max_rows_per_label']:,} flow per label "
            "(batas sumber daya perangkat pelatihan). Jalankan notebook pada data penuh untuk "
            "model yang mewakili seluruh dataset.",
            icon="⚠️",
        )


# --------------------------------------------------------------------------- #
# Header + ringkasan model
# --------------------------------------------------------------------------- #
st.title("Klasifikasi Trafik Normal dan Serangan Jaringan")
st.caption(
    "Random Forest teroptimasi · dataset CICIDS2017 · duplikasi dihapus, imputasi median "
    "fit pada data latih · kelas positif = serangan"
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("F1 kelas serangan", f"{test_metrics.get('f1_serangan', float('nan')):.4f}")
c2.metric("Recall", f"{test_metrics.get('recall', float('nan')):.4f}")
c3.metric("Precision", f"{test_metrics.get('precision', float('nan')):.4f}")
c4.metric("FPR pada BENIGN", f"{test_metrics.get('fpr', float('nan')) * 100:.3f}%")
c5.metric("ROC-AUC", f"{test_metrics.get('roc_auc', float('nan')):.4f}")

tab_live, tab_upload, tab_model, tab_about = st.tabs(
    ["📡 Replay Real-time", "📄 Unggah CSV", "⚙️ Model & Sumber Daya", "ℹ️ Tentang"]
)


# --------------------------------------------------------------------------- #
# Tab 1 — replay
# --------------------------------------------------------------------------- #
with tab_live:
    if not STREAM_PATH.exists():
        st.warning("`models/sample_stream.csv` tidak ditemukan. Jalankan ulang notebook untuk membuatnya.")
        st.stop()

    stream = load_stream()
    stream = stream.replace([np.inf, -np.inf], np.nan)
    has_label = "label_asli" in stream.columns

    defaults = {"cursor": 0, "series": [], "recent": [], "total": 0, "attacks": 0,
                "conf": {"tp": 0, "fp": 0, "fn": 0, "tn": 0}}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    status = st.empty()
    st.caption(
        f"Cuplikan {len(stream):,} flow berlabel dari data uji. Setiap interval, "
        f"{batch_size} flow diinferensikan; grafik dan penghitung diperbarui."
    )


def render_replay():
    state = st.session_state
    if running and state["cursor"] < len(stream):
        idx = np.arange(state["cursor"], min(state["cursor"] + batch_size, len(stream)))
        batch = stream.iloc[idx]
        try:
            proba, elapsed = predict_frame(model, meta, batch)
        except ValueError as exc:
            st.error(str(exc))
            return

        preds = proba >= threshold
        state["total"] += len(batch)
        state["attacks"] += int(preds.sum())

        if has_label:
            truth = ~batch["label_asli"].astype(str).str.upper().str.startswith("BENIGN")
            truth = truth.to_numpy()
            state["conf"]["tp"] += int(((preds == 1) & (truth == 1)).sum())
            state["conf"]["fp"] += int(((preds == 1) & (truth == 0)).sum())
            state["conf"]["fn"] += int(((preds == 0) & (truth == 1)).sum())
            state["conf"]["tn"] += int(((preds == 0) & (truth == 0)).sum())

        stamp = time.strftime("%H:%M:%S")
        state["series"].append({
            "waktu": stamp,
            "serangan": int(preds.sum()),
            "normal": int(len(batch) - preds.sum()),
            "ms_per_flow": round(elapsed * 1000 / max(len(batch), 1), 4),
        })
        state["series"] = state["series"][-120:]

        for i, (_, row) in enumerate(batch.iterrows()):
            state["recent"].append({
                "waktu": stamp,
                "keputusan": "SERANGAN" if preds[i] else "Normal",
                "probabilitas": round(float(proba[i]), 4),
                "kategori_label": (row.get("attack_category") or row.get("label_asli")) if has_label else "—",
                "Flow Duration": row.get("Flow Duration"),
                "Flow Packets/s": row.get("Flow Packets/s"),
                "SYN Flag Count": row.get("SYN Flag Count"),
            })
        state["recent"] = state["recent"][-300:]
        state["cursor"] += len(batch)
        if state["cursor"] >= len(stream) and loop_stream:
            state["cursor"] = 0

    # ---------------- tampilan ----------------
    total = state["total"]
    attacks = state["attacks"]
    lat = [p["ms_per_flow"] for p in state["series"][-30:]]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Flow diproses", f"{total:,}")
    m2.metric("Terdeteksi serangan", f"{attacks:,}")
    m3.metric("Rasio serangan", f"{(attacks / total * 100) if total else 0:.1f}%")
    m4.metric("Latency (ms/flow)", f"{np.median(lat):.4f}" if lat else "—")
    m5.metric("Throughput (flow/s)", f"{(1000 / np.median(lat)):,.0f}" if lat and np.median(lat) > 0 else "—")

    conf = state["conf"]
    tp, fp, fn, tn = conf["tp"], conf["fp"], conf["fn"], conf["tn"]
    if has_label and (tp + fp + fn + tn) > 0:
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        fpr_live = fp / (fp + tn) if (fp + tn) else 0.0
        with st.expander(f"Kinerja akumulatif terhadap label uji — TP {tp:,} · FP {fp:,} · FN {fn:,} · TN {tn:,}",
                         expanded=False):
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Precision", f"{prec:.4f}")
            k2.metric("Recall", f"{rec:.4f}")
            k3.metric("F1", f"{f1:.4f}")
            k4.metric("FPR", f"{fpr_live * 100:.3f}%")

    left, right = st.columns([2, 1])
    with left:
        st.markdown("**Aliran deteksi per interval**")
        if state["series"]:
            chart_df = pd.DataFrame(state["series"]).set_index("waktu")[["serangan", "normal"]]
            st.area_chart(chart_df, height=230, color=["#e76f51", "#2a9d8f"])
        else:
            st.info("Menunggu flow pertama…")

    with right:
        st.markdown("**Kategori terdeteksi**")
        recent_df = pd.DataFrame(state["recent"])
        if len(recent_df) and has_label:
            attacks_only = recent_df[recent_df["keputusan"] == "SERANGAN"]
            if len(attacks_only):
                counts = attacks_only["kategori_label"].value_counts().head(8)
                st.bar_chart(counts, height=230, color="#e76f51")
            else:
                st.info("Belum ada flow yang diklasifikasikan sebagai serangan.")
        else:
            st.info("Menunggu data…")

    st.markdown("**Flow terakhir**")
    if len(recent_df):
        st.dataframe(recent_df.iloc[::-1].head(12), height=280)
    else:
        st.info("Belum ada flow.")

    r1, r2, r3 = st.columns(3)
    rss_mb = process.memory_info().rss / 1e6
    r1.metric("RAM proses dashboard", f"{rss_mb:.0f} MB")
    r2.metric("CPU proses", f"{process.cpu_percent(interval=None):.1f}%")
    r3.metric("Ukuran model", f"{model_mb:.2f} MB")


if hasattr(st, "fragment") and running:
    st.fragment(run_every=f"{tick}s")(render_replay)()
else:
    render_replay()
    if hasattr(st, "fragment"):
        st.button("Muat flow berikutnya")


# --------------------------------------------------------------------------- #
# Tab 2 — unggah CSV
# --------------------------------------------------------------------------- #
with tab_upload:
    st.markdown(
        "Unggah CSV statistik flow (format CICFlowMeter / ekspor `MachineLearningCSV`). "
        f"Model membutuhkan {len(features)} kolom fitur; kolom lain diabaikan."
    )
    uploaded = st.file_uploader("Berkas CSV", type=["csv"], accept_multiple_files=False)

    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded, low_memory=False)
            df_up.columns = [c.strip() for c in df_up.columns]
            proba_up, elapsed = predict_frame(model, meta, df_up)
        except ValueError as exc:
            st.error(f"Kolom tidak lengkap: {exc}")
            st.stop()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Gagal memproses berkas: {exc}")
            st.stop()

        preds_up = proba_up >= threshold
        out = df_up.copy()
        out["proba_serangan"] = np.round(proba_up, 4)
        out["prediksi"] = np.where(preds_up, "SERANGAN", "Normal")

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Jumlah flow", f"{len(out):,}")
        a2.metric("Terdeteksi serangan", f"{int(preds_up.sum()):,}")
        a3.metric("Rasio serangan", f"{preds_up.mean() * 100:.2f}%")
        a4.metric("Latency", f"{elapsed * 1000 / max(len(out), 1):.4f} ms/flow")

        if "Label" in df_up.columns:
            truth = ~df_up["Label"].astype(str).str.upper().str.startswith("BENIGN")
            truth = truth.to_numpy()
            tp = int(((preds_up == 1) & (truth == 1)).sum())
            fp = int(((preds_up == 1) & (truth == 0)).sum())
            fn = int(((preds_up == 0) & (truth == 1)).sum())
            tn = int(((preds_up == 0) & (truth == 0)).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            acc = (tp + tn) / max(tp + tn + fp + fn, 1)
            st.markdown("**Evaluasi terhadap kolom `Label` pada berkas**")
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Accuracy", f"{acc:.4f}")
            b2.metric("Precision", f"{prec:.4f}")
            b3.metric("Recall", f"{rec:.4f}")
            b4.metric("F1", f"{f1:.4f}")
            b5.metric("FPR", f"{(fp / (fp + tn) * 100) if (fp + tn) else 0:.3f}%")

        st.markdown("**Hasil prediksi**")
        st.dataframe(out.head(500), height=360)
        st.download_button(
            "⬇️ Unduh hasil (CSV)",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="hasil_deteksi.csv",
            mime="text/csv",
        )
    else:
        st.info("Belum ada berkas diunggah. Contoh format: `models/sample_stream.csv`.")


# --------------------------------------------------------------------------- #
# Tab 3 — model & sumber daya
# --------------------------------------------------------------------------- #
with tab_model:
    left, right = st.columns([1, 1])

    with left:
        st.markdown("**Metrik pada data uji (20%, tidak dipakai saat pelatihan)**")
        metric_rows = {
            "Accuracy": test_metrics.get("accuracy"),
            "Precision (serangan)": test_metrics.get("precision"),
            "Recall (serangan)": test_metrics.get("recall"),
            "F1 (serangan)": test_metrics.get("f1_serangan"),
            "F1 macro": test_metrics.get("f1_macro"),
            "ROC-AUC": test_metrics.get("roc_auc"),
            "PR-AUC": test_metrics.get("pr_auc"),
            "MCC": test_metrics.get("mcc"),
            "FPR pada BENIGN": test_metrics.get("fpr"),
        }
        st.dataframe(
            pd.DataFrame(
                [(k, f"{v:.4f}" if isinstance(v, (int, float)) else "—") for k, v in metric_rows.items()],
                columns=["Metrik", "Nilai"],
            ),
            hide_index=True,
        )

        st.markdown("**Recall per kategori serangan (data uji)**")
        per_cat = meta.get("per_category_recall_test", {})
        if per_cat:
            sr = pd.Series(per_cat).sort_values()
            st.bar_chart(sr, height=240, color="#2a9d8f")
        else:
            st.info("Tidak tersedia pada metadata.")

    with right:
        st.markdown("**Hyperparameter model akhir**")
        hp = meta.get("hyperparameters", {})
        st.dataframe(
            pd.DataFrame(list(hp.items()), columns=["parameter", "nilai"]),
            hide_index=True,
        )

        st.markdown("**Kebutuhan sumber daya terukur**")
        res_rows = [
            ("Ukuran model (joblib, compress=3)", f"{resource.get('model_size_mb_compressed', model_mb):.2f} MB"),
            ("Ukuran model (tanpa kompresi)", f"{resource.get('model_size_mb_raw', float('nan')):.2f} MB"),
            ("Latency 1 flow (median)", f"{resource.get('latency_ms_batch1_median', float('nan')):.4f} ms"),
            ("Latency per flow (batch 256)", f"{resource.get('latency_us_per_flow_batch256', float('nan')):.3f} µs"),
            ("Throughput (batch 256)", f"{resource.get('throughput_flows_per_s_batch256', 0):,.0f} flow/detik"),
            ("Waktu latih", f"{resource.get('train_time_s', 0):.1f} s"),
            ("Jumlah fitur", f"{meta.get('n_features_used', len(features))}"),
            ("RAM dashboard (saat ini)", f"{process.memory_info().rss / 1e6:.0f} MB"),
        ]
        st.dataframe(pd.DataFrame(res_rows, columns=["Aspek", "Nilai"]),
                     hide_index=True)

        st.markdown("**Versi pustaka saat pelatihan**")
        st.code(json.dumps(meta.get("versions", {}), indent=2), language="json")

    st.divider()
    st.markdown("**15 fitur paling berpengaruh**")
    try:
        rf = model.named_steps["rf"]
        names = meta.get("features_after_variance") or features
        imp = pd.Series(rf.feature_importances_, index=names[: len(rf.feature_importances_)]
                        ).sort_values(ascending=False).head(15)
        st.bar_chart(imp, height=320, color="#457b9d")
    except Exception as exc:  # noqa: BLE001
        st.info(f"Feature importance tidak dapat ditampilkan: {exc}")

    st.divider()
    st.markdown("**Uji latency pada dashboard ini**")
    st.caption("Diukur setelah warm-up, median dari 7 pengulangan pada perangkat yang menjalankan dashboard.")
    if st.button("Jalankan pengukuran latency"):
        rows = []
        for bs in (1, 32, 256):
            batch = stream[features].iloc[:bs]
            model.predict_proba(batch)  # warm-up
            times = []
            for _ in range(7):
                t0 = time.perf_counter()
                model.predict_proba(batch)
                times.append((time.perf_counter() - t0) * 1000)
            med = float(np.median(times))
            rows.append({
                "ukuran_batch": bs,
                "median_ms": round(med, 3),
                "p95_ms": round(float(np.percentile(times, 95)), 3),
                "µs_per_flow": round(med * 1000 / bs, 2),
                "flow_per_detik": round(bs / med * 1000, 0),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)


# --------------------------------------------------------------------------- #
# Tab 4 — tentang
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown(
        f"""
#### Model
- **Algoritma**: Random Forest teroptimasi (`RandomizedSearchCV`) + seleksi fitur Top-K.
- **Dataset**: CICIDS2017 (`MachineLearningCSV`), Canadian Institute for Cybersecurity.
- **Cakupan label**: {', '.join(meta.get('labels_used', [])) or '—'}
- **Label dikecualikan dari pelatihan**: {', '.join(meta.get('labels_excluded', [])) or '—'}
- **Target**: 0 = BENIGN, 1 = serangan (klasifikasi biner).
- **Preprocessing**: Infinity → NaN, duplikasi dihapus, imputasi median (fit pada data latih),
  kolom konstan dibuang otomatis (`VarianceThreshold`), tanpa standardisasi.
- **Data latih**: {meta.get('n_train', 0):,} flow; pembatasan per label: {sampling_note}.
- **Pencarian parameter**: subset {sampling.get('tune_max_rows', '—')} baris,
  {sampling.get('n_iter_search', '—')} kombinasi, {sampling.get('cv_folds', '—')}-fold CV.

#### Batasan yang perlu dinyatakan pada laporan
1. Dashboard melakukan **inferensi offline pada flow** (replay atau unggah CSV).
   Ini **bukan** bukti sistem deteksi real-time dengan eBPF XDP; ekstraksi fitur di kernel
   belum diimplementasikan dan harus diuji kesesuaian definisinya dengan CICFlowMeter.
2. Angka evaluasi berlaku pada data uji CICIDS2017 dan tidak otomatis mewakili trafik
   jaringan kampus atau produksi.
3. Replay memakai cuplikan data uji, sehingga label asli hanya dipakai untuk menghitung
   kinerja akumulatif — model tidak pernah melihat label saat prediksi.

#### Berkas terkait
`KLASIFIKASI_RF_CICIDS2017.ipynb` (pelatihan & evaluasi) ·
`models/rf_cicids2017.joblib` (pipeline) ·
`models/metadata.json` (fitur, threshold, metrik, versi) ·
`outputs/tables` & `outputs/figures` (bahan laporan).
        """
    )
    st.caption(
        "Catatan pengukuran: RAM proses Python bukan ukuran model murni. "
        "Ukuran model diukur dari hasil serialisasi joblib."
    )
