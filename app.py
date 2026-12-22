# Jaya Jaya Institut - Sistem Peringatan Dini Risiko Dropout (Streamlit App)
from __future__ import annotations

import html
import inspect
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# KONFIGURASI PATH & DETEKSI OTOMATIS STRUKTUR FOLDER
BASE_DIR = Path(__file__).resolve().parent
REQUIRED_MODEL_FILES = (
    "model_dropout.joblib",
    "model_sem1_early.joblib",
    "model_metadata.json",
)


def resolve_model_dir() -> Path:
    """Cari artefak model di subfolder `model/` atau langsung satu folder dengan `app.py`."""
    for candidate in (BASE_DIR / "model", BASE_DIR):
        if all((candidate / fname).exists() for fname in REQUIRED_MODEL_FILES):
            return candidate
    return BASE_DIR


def resolve_sample_csv() -> Path | None:
    """Cari `data.csv` bawaan bila tersedia di sebelah `app.py` atau di subfolder `data/`."""
    for candidate in (BASE_DIR / "data.csv", BASE_DIR / "data" / "data.csv"):
        if candidate.exists():
            return candidate
    return None


MODEL_DIR = resolve_model_dir()
SAMPLE_CSV_PATH = resolve_sample_csv()

st.set_page_config(
    page_title="Jaya Jaya Institut - Deteksi Dini Dropout",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# PALET WARNA & STYLING CSS 
COLOR_LOW = "#0F9D8A"
COLOR_MED = "#D97706"
COLOR_HIGH = "#DC2626"
COLOR_ACCENT = "#2563EB"

RISK_COLORS = {
    "Rendah": COLOR_LOW,
    "Sedang": COLOR_MED,
    "Tinggi": COLOR_HIGH,
}

CUSTOM_CSS = """
<style>
.block-container {
  max-width: 1220px;
  padding-top: 1.5rem;
  padding-bottom: 2.5rem;
}
.hero-wrap {
  text-align: center;
  margin-bottom: 1.3rem;
  padding: 0.35rem 0.4rem 0.2rem 0.4rem;
}
.hero-badge {
  display: inline-block;
  padding: 0.26rem 0.85rem;
  border-radius: 999px;
  background: #EFF6FF;
  color: #1D4ED8;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  margin-bottom: 0.55rem;
  border: 1px solid #DBEAFE;
}
.hero-title {
  margin: 0;
  font-size: clamp(1.65rem, 3vw, 2.2rem);
  font-weight: 800;
  letter-spacing: -0.02em;
  line-height: 1.2;
}
.hero-subtitle {
  margin: 0.45rem auto 0 auto;
  max-width: 720px;
  font-size: 0.95rem;
  color: #64748B;
  line-height: 1.5;
}
.kpi-card {
  background: #FFFFFF;
  color: #0F172A;
  border: 1px solid #E2E8F0;
  border-top: 3.5px solid var(--accent, #2563EB);
  border-radius: 12px;
  padding: 0.9rem 1rem;
  height: 100%;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.kpi-label {
  font-size: 0.74rem;
  font-weight: 700;
  color: #64748B;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  margin-bottom: 0.22rem;
}
.kpi-value {
  font-size: clamp(1.4rem, 2.2vw, 1.85rem);
  font-weight: 800;
  color: #0F172A;
  line-height: 1.15;
  margin-bottom: 0.2rem;
}
.kpi-note {
  font-size: 0.79rem;
  color: #475569;
  line-height: 1.38;
}
.insight-card {
  background: #FFFFFF;
  color: #0F172A;
  border: 1px solid #E2E8F0;
  border-left: 4px solid var(--accent, #2563EB);
  border-radius: 12px;
  padding: 0.92rem 1.08rem;
  height: 100%;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.insight-title {
  font-size: 0.87rem;
  font-weight: 700;
  color: #0F172A;
  margin-bottom: 0.2rem;
}
.insight-metric {
  font-size: 1.2rem;
  font-weight: 800;
  color: var(--accent, #2563EB);
  margin-bottom: 0.22rem;
}
.insight-body {
  font-size: 0.83rem;
  color: #475569;
  line-height: 1.48;
}
.risk-banner {
  border-radius: 12px;
  padding: 0.88rem 1.05rem;
  margin: 0.4rem 0 0.85rem 0;
  border: 1px solid var(--border-col, #E2E8F0);
  background: var(--bg-col, #F8FAFC);
  color: #0F172A;
}
.risk-pill {
  display: inline-block;
  padding: 0.2rem 0.68rem;
  border-radius: 999px;
  background: var(--pill-col, #2563EB);
  color: #FFFFFF;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  margin-bottom: 0.42rem;
}
.risk-advice {
  font-size: 0.86rem;
  color: #1E293B;
  line-height: 1.45;
  margin: 0;
}
.whatif-card {
  background: #F8FAFC;
  color: #0F172A;
  border: 1px solid #E2E8F0;
  border-radius: 10px;
  padding: 0.68rem 0.84rem;
  margin-bottom: 0.48rem;
}
.whatif-title {
  font-size: 0.78rem;
  font-weight: 600;
  color: #334155;
  margin-bottom: 0.14rem;
}
.whatif-delta {
  font-size: 1.14rem;
  font-weight: 800;
  line-height: 1.2;
}
.whatif-sub {
  font-size: 0.76rem;
  color: #64748B;
  margin-top: 0.12rem;
}
.section-heading {
  font-size: 1.08rem;
  font-weight: 700;
  margin: 1.2rem 0 0.16rem 0;
}
.section-sub {
  font-size: 0.86rem;
  color: #64748B;
  margin: 0 0 0.72rem 0;
}
button[data-baseweb="tab"] {
  font-weight: 600;
  font-size: 0.94rem;
  padding-left: 0.85rem;
  padding-right: 0.85rem;
}
@media (max-width: 768px) {
  .block-container {
    padding-top: 0.9rem;
    padding-left: 0.8rem;
    padding-right: 0.8rem;
  }
  .kpi-card, .insight-card {
    margin-bottom: 0.5rem;
  }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# HELPER KOMPATIBILITAS STREAMLIT
def _supports_param(func, param_name: str) -> bool:
    try:
        return param_name in inspect.signature(func).parameters
    except (ValueError, TypeError):
        return False


_PLOTLY_HAS_WIDTH = _supports_param(st.plotly_chart, "width")
_PLOTLY_HAS_CONFIG = _supports_param(st.plotly_chart, "config")
_DF_HAS_WIDTH = _supports_param(st.dataframe, "width")
_BTN_HAS_WIDTH = _supports_param(st.button, "width")
_DL_HAS_WIDTH = _supports_param(st.download_button, "width")
_COLS_HAS_VALIGN = _supports_param(st.columns, "vertical_alignment")
_HAS_SEGMENTED = hasattr(st, "segmented_control")


def cols_aligned(spec, valign: str = "top", gap: str = "small"):
    kwargs = {"gap": gap}
    if _COLS_HAS_VALIGN:
        kwargs["vertical_alignment"] = valign
    return st.columns(spec, **kwargs)


def show_chart(fig: go.Figure, key: str | None = None) -> None:
    kwargs = {"key": key, "theme": "streamlit"}
    if _PLOTLY_HAS_WIDTH:
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    if _PLOTLY_HAS_CONFIG:
        kwargs["config"] = {"displayModeBar": False, "responsive": True}
    st.plotly_chart(fig, **kwargs)


def show_df(df: pd.DataFrame, column_config: dict | None = None, height: int | None = None) -> None:
    kwargs: dict = {"hide_index": True}
    if column_config:
        kwargs["column_config"] = column_config
    if height is not None:
        kwargs["height"] = height
    if _DF_HAS_WIDTH:
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    st.dataframe(df, **kwargs)


def stretch_btn_kwargs() -> dict:
    return {"width": "stretch"} if _BTN_HAS_WIDTH else {"use_container_width": True}


def stretch_dl_kwargs() -> dict:
    return {"width": "stretch"} if _DL_HAS_WIDTH else {"use_container_width": True}


def mode_selector(label: str, options: list[str], key: str, default: str) -> str:
    if _HAS_SEGMENTED:
        val = st.segmented_control(label, options=options, default=default, key=key)
        return val if val in options else default
    idx = options.index(default) if default in options else 0
    return st.radio(label, options=options, index=idx, horizontal=True, key=key)


def esc(text: str) -> str:
    return html.escape(str(text))


def render_kpi_card(label: str, value: str, note: str, accent: str = COLOR_ACCENT) -> str:
    return (
        f'<div class="kpi-card" style="--accent:{accent};">'
        f'<div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{esc(value)}</div>'
        f'<div class="kpi-note">{esc(note)}</div>'
        f"</div>"
    )


def render_insight_card(title: str, metric: str, body: str, accent: str = COLOR_ACCENT) -> str:
    return (
        f'<div class="insight-card" style="--accent:{accent};">'
        f'<div class="insight-title">{esc(title)}</div>'
        f'<div class="insight-metric">{esc(metric)}</div>'
        f'<div class="insight-body">{esc(body)}</div>'
        f"</div>"
    )


def fmt_pct_id(val: float, decimals: int = 1) -> str:
    return f"{val * 100:.{decimals}f}%".replace(".", ",")


def shorten_label(text: str, max_len: int = 34) -> str:
    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"


# PEMUATAN MODEL & DATA HISTORIS
@st.cache_resource
def load_artifacts(model_dir_str: str):
    model_dir = Path(model_dir_str)
    model_full = joblib.load(model_dir / "model_dropout.joblib")
    model_sem1 = joblib.load(model_dir / "model_sem1_early.joblib")
    with open(model_dir / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model_full, model_sem1, metadata


@st.cache_data
def load_csv_path(csv_path_str: str) -> pd.DataFrame:
    raw = Path(csv_path_str).read_bytes()
    first_line = raw.decode("utf-8-sig", errors="replace").splitlines()[0]
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    df = pd.read_csv(csv_path_str, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_csv_auto(uploaded_file) -> pd.DataFrame:
    sample = uploaded_file.getvalue().decode("utf-8-sig", errors="replace").splitlines()[0]
    sep = ";" if sample.count(";") > sample.count(",") else ","
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def map_course_series(series: pd.Series, course_map: dict) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    code_str = series.astype(str).str.strip()
    clean_keys = code_str.where(num.isna(), num.fillna(-1).astype(int).astype(str))
    return clean_keys.map(course_map).fillna(code_str)


@st.cache_data
def compute_historical_summary(csv_path_str: str | None) -> dict:
    """Hitung ringkasan insight historis dari `data.csv` bila ada; fallback ke angka terverifikasi."""
    fallback = {
        "source_label": "Dataset historis proyek (4.424 mahasiswa)",
        "total": 4424,
        "dropout_pct": 0.3212,
        "graduate_pct": 0.4993,
        "enrolled_pct": 0.1795,
        "ukt_unpaid_drop": 0.8655,
        "ukt_paid_drop": 0.2474,
        "debtor_yes_drop": 0.6203,
        "debtor_no_drop": 0.2828,
        "scholar_yes_drop": 0.1219,
        "scholar_no_drop": 0.3871,
        "zero_both_n": 180,
        "s1_rate_bins": [
            {"Rentang Lulus MK Sem 1": "0–30%", "Dropout (%)": 88.3, "Jumlah": 674},
            {"Rentang Lulus MK Sem 1": "31–60%", "Dropout (%)": 58.8, "Jumlah": 480},
            {"Rentang Lulus MK Sem 1": "61–85%", "Dropout (%)": 30.7, "Jumlah": 907},
            {"Rentang Lulus MK Sem 1": "86–100%", "Dropout (%)": 8.7, "Jumlah": 2183},
        ],
    }
    if not csv_path_str:
        return fallback

    try:
        df = load_csv_path(csv_path_str)
        needed = {
            "Status", "Tuition_fees_up_to_date", "Debtor", "Scholarship_holder",
            "Course", "Curricular_units_1st_sem_enrolled", "Curricular_units_1st_sem_approved",
            "Curricular_units_2nd_sem_enrolled",
        }
        if not needed.issubset(df.columns):
            return fallback

        is_drop = (df["Status"] == "Dropout").astype(int)
        total = len(df)
        zero_both = (
            (df["Curricular_units_1st_sem_enrolled"] == 0)
            & (df["Curricular_units_2nd_sem_enrolled"] == 0)
        )
        s1_rate = np.where(
            df["Curricular_units_1st_sem_enrolled"] > 0,
            df["Curricular_units_1st_sem_approved"] / df["Curricular_units_1st_sem_enrolled"],
            np.nan,
        )
        tmp = pd.DataFrame({"rate": s1_rate, "drop": is_drop})
        tmp["band"] = pd.cut(
            tmp["rate"],
            bins=[-0.01, 0.30, 0.60, 0.85, 1.01],
            labels=["0–30%", "31–60%", "61–85%", "86–100%"],
        )
        grp = tmp.groupby("band", observed=False)["drop"].agg(["count", "mean"]).reset_index()
        s1_bins = [
            {
                "Rentang Lulus MK Sem 1": str(r["band"]),
                "Dropout (%)": round(float(r["mean"]) * 100, 1) if pd.notna(r["mean"]) else 0.0,
                "Jumlah": int(r["count"]),
            }
            for _, r in grp.iterrows()
        ]

        return {
            "source_label": f"Dihitung langsung dari {Path(csv_path_str).name} ({total:,} mahasiswa)".replace(",", "."),
            "total": int(total),
            "dropout_pct": float(is_drop.mean()),
            "graduate_pct": float((df["Status"] == "Graduate").mean()),
            "enrolled_pct": float((df["Status"] == "Enrolled").mean()),
            "ukt_unpaid_drop": float(is_drop[df["Tuition_fees_up_to_date"] == 0].mean()),
            "ukt_paid_drop": float(is_drop[df["Tuition_fees_up_to_date"] == 1].mean()),
            "debtor_yes_drop": float(is_drop[df["Debtor"] == 1].mean()),
            "debtor_no_drop": float(is_drop[df["Debtor"] == 0].mean()),
            "scholar_yes_drop": float(is_drop[df["Scholarship_holder"] == 1].mean()),
            "scholar_no_drop": float(is_drop[df["Scholarship_holder"] == 0].mean()),
            "zero_both_n": int(zero_both.sum()),
            "s1_rate_bins": s1_bins if len(s1_bins) >= 2 else fallback["s1_rate_bins"],
        }
    except Exception:
        return fallback


# FEATURE ENGINEERING, VALIDASI FITUR, REKOMENDASI & INTERPRETASI MODEL
def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["Approval_rate_1st"] = np.where(
        d["Curricular_units_1st_sem_enrolled"] > 0,
        d["Curricular_units_1st_sem_approved"] / d["Curricular_units_1st_sem_enrolled"],
        0.0,
    )
    d["Approval_rate_2nd"] = np.where(
        d["Curricular_units_2nd_sem_enrolled"] > 0,
        d["Curricular_units_2nd_sem_approved"] / d["Curricular_units_2nd_sem_enrolled"],
        0.0,
    )
    d["Total_enrolled"] = d["Curricular_units_1st_sem_enrolled"] + d["Curricular_units_2nd_sem_enrolled"]
    d["Total_approved"] = d["Curricular_units_1st_sem_approved"] + d["Curricular_units_2nd_sem_approved"]
    d["Total_credited"] = d["Curricular_units_1st_sem_credited"] + d["Curricular_units_2nd_sem_credited"]
    d["Total_without_eval"] = (
        d["Curricular_units_1st_sem_without_evaluations"]
        + d["Curricular_units_2nd_sem_without_evaluations"]
    )
    d["Total_evaluations"] = (
        d["Curricular_units_1st_sem_evaluations"] + d["Curricular_units_2nd_sem_evaluations"]
    )
    d["Overall_approval_rate"] = np.where(
        d["Total_enrolled"] > 0,
        d["Total_approved"] / d["Total_enrolled"],
        0.0,
    )
    d["Zero_enrolled_flag"] = (d["Total_enrolled"] == 0).astype(int)
    d["Avg_grade_2sems"] = (
        d["Curricular_units_1st_sem_grade"] + d["Curricular_units_2nd_sem_grade"]
    ) / 2.0
    d["Grade_change"] = d["Curricular_units_2nd_sem_grade"] - d["Curricular_units_1st_sem_grade"]
    d["Approved_change"] = (
        d["Curricular_units_2nd_sem_approved"] - d["Curricular_units_1st_sem_approved"]
    )
    d["Failed_units_1st"] = np.maximum(
        d["Curricular_units_1st_sem_enrolled"] - d["Curricular_units_1st_sem_approved"], 0
    )
    d["Failed_units_2nd"] = np.maximum(
        d["Curricular_units_2nd_sem_enrolled"] - d["Curricular_units_2nd_sem_approved"], 0
    )
    d["Total_failed"] = d["Failed_units_1st"] + d["Failed_units_2nd"]
    return d


def get_expected_features(model, fallback_cols: list[str]) -> list[str]:
    """Ambil nama dan urutan fitur asli dari `model.feature_names_in_` bila tersedia."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return list(fallback_cols)


def validate_feature_columns(df: pd.DataFrame, expected_cols: list[str]) -> list[str]:
    """Kembalikan daftar fitur yang dibutuhkan model tetapi tidak ditemukan di DataFrame."""
    return [col for col in expected_cols if col not in df.columns]


def classify_risk(prob: float) -> tuple[str, str, str, str]:
    if prob >= 0.60:
        return ("Tinggi", COLOR_HIGH, "#FEF2F2", "#FECACA")
    if prob >= 0.30:
        return ("Sedang", COLOR_MED, "#FFFBEB", "#FDE68A")
    return ("Rendah", COLOR_LOW, "#ECFDF5", "#A7F3D0")


def tailored_recommendations(row: dict, prob: float, is_full: bool) -> list[str]:
    tips: list[str] = []
    if row["Tuition_fees_up_to_date"] == 0:
        tips.append("Prioritaskan kontak bagian keuangan untuk opsi cicilan, penundaan, atau skema bantuan UKT.")
    if row["Debtor"] == 1:
        tips.append("Tinjau status tunggakan/debtor mahasiswa dan tawarkan restrukturisasi pembayaran.")

    enr = row["Curricular_units_1st_sem_enrolled"] + (row["Curricular_units_2nd_sem_enrolled"] if is_full else 0)
    app = row["Curricular_units_1st_sem_approved"] + (row["Curricular_units_2nd_sem_approved"] if is_full else 0)
    if enr > 0 and (app / enr) < 0.60:
        tips.append("Jadwalkan konseling akademik dan remedial untuk menekan jumlah mata kuliah yang tidak lulus.")
    if row["Curricular_units_1st_sem_without_evaluations"] + (
        row["Curricular_units_2nd_sem_without_evaluations"] if is_full else 0
    ) >= 1:
        tips.append("Konfirmasi penyebab mahasiswa tidak mengikuti evaluasi mata kuliah (kehadiran, kerja, atau kendala pribadi).")
    if row["Scholarship_holder"] == 0 and prob >= 0.45:
        tips.append("Evaluasi kelayakan mahasiswa untuk program beasiswa atau bantuan biaya studi kampus.")

    if not tips:
        if prob >= 0.30:
            tips.append("Lakukan mentoring preventif di pertengahan semester dan pantau tren nilai mata kuliah.")
        else:
            tips.append("Pertahankan pemantauan berkala standar serta dorong keaktifan akademik untuk menjaga stabilitas studi.")
    return tips[:3]


def friendly_feature_label(raw_name: str, course_map: dict, app_map: dict, marital_map: dict) -> str:
    clean = raw_name.replace("num__", "").replace("cat__", "")
    if clean.startswith("Course_"):
        code = clean.split("_", 1)[1]
        return f"Prodi: {course_map.get(code, code)}"
    if clean.startswith("Application_mode_"):
        code = clean.split("_", 2)[2]
        return f"Jalur: {app_map.get(code, code)}"
    if clean.startswith("Marital_status_"):
        code = clean.split("_", 2)[2]
        return f"Status Nikah: {marital_map.get(code, code)}"

    labels = {
        "Tuition_fees_up_to_date": "UKT Dibayar Lancar",
        "Debtor": "Memiliki Tunggakan (Debtor)",
        "Scholarship_holder": "Penerima Beasiswa",
        "Approval_rate_1st": "Rasio Lulus MK Sem 1",
        "Approval_rate_2nd": "Rasio Lulus MK Sem 2",
        "Overall_approval_rate": "Rasio Lulus MK Keseluruhan",
        "Failed_units_1st": "Jumlah MK Gagal Sem 1",
        "Failed_units_2nd": "Jumlah MK Gagal Sem 2",
        "Total_failed": "Total MK Gagal (Sem 1 & 2)",
        "Curricular_units_1st_sem_grade": "Nilai Rata-Rata Sem 1",
        "Curricular_units_2nd_sem_grade": "Nilai Rata-Rata Sem 2",
        "Avg_grade_2sems": "Rata-Rata Nilai 2 Sem",
        "Grade_change": "Tren Perubahan Nilai",
        "Approved_change": "Tren Perubahan MK Lulus",
        "Curricular_units_1st_sem_credited": "MK Konversi Sem 1",
        "Curricular_units_2nd_sem_credited": "MK Konversi Sem 2",
        "Curricular_units_1st_sem_approved": "Jumlah MK Lulus Sem 1",
        "Curricular_units_2nd_sem_approved": "Jumlah MK Lulus Sem 2",
        "Curricular_units_1st_sem_enrolled": "Jumlah MK Diambil Sem 1",
        "Curricular_units_2nd_sem_enrolled": "Jumlah MK Diambil Sem 2",
        "Curricular_units_1st_sem_evaluations": "Jumlah Evaluasi Sem 1",
        "Curricular_units_2nd_sem_evaluations": "Jumlah Evaluasi Sem 2",
        "Curricular_units_1st_sem_without_evaluations": "MK Tanpa Evaluasi Sem 1",
        "Curricular_units_2nd_sem_without_evaluations": "MK Tanpa Evaluasi Sem 2",
        "Total_without_eval": "Total MK Tanpa Evaluasi",
        "Zero_enrolled_flag": "Flag 0 MK Diambil (Khusus)",
        "Age_at_enrollment": "Usia Saat Masuk",
        "Admission_grade": "Nilai Ujian Masuk",
        "Previous_qualification_grade": "Nilai Pendidikan Sebelumnya",
        "Gender": "Gender",
        "Daytime_evening_attendance": "Kuliah Kelas Siang",
        "Displaced": "Mahasiswa Perantau",
        "Educational_special_needs": "Kebutuhan Khusus",
        "Application_order": "Urutan Pilihan Prodi",
    }
    return labels.get(clean, clean)


def get_top_contributions(model, input_df: pd.DataFrame, metadata: dict, top_n: int = 4) -> pd.DataFrame:
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    x_trans = prep.transform(input_df)[0]
    names = prep.get_feature_names_out()
    contrib = x_trans * clf.coef_[0]
    c_df = pd.DataFrame({"raw": names, "score": contrib})
    c_df["full_label"] = c_df["raw"].apply(
        lambda x: friendly_feature_label(
            x, metadata["course_map"], metadata["app_mode_map"], metadata["marital_map"]
        )
    )
    c_df["label"] = c_df["full_label"].apply(shorten_label)
    risk = c_df[c_df["score"] > 0.01].sort_values("score", ascending=False).head(top_n).copy()
    risk["direction"] = "Menaikkan Risiko"
    prot = c_df[c_df["score"] < -0.01].sort_values("score", ascending=True).head(top_n).copy()
    prot["direction"] = "Melindungi (Menurunkan Risiko)"
    return pd.concat([prot.sort_values("score"), risk.sort_values("score")], ignore_index=True)


def get_global_factors(model, metadata: dict, top_n: int = 5) -> pd.DataFrame:
    """Ambil koefisien utama model (kecualikan flag anomali teknis Course 171 agar mudah dibaca)."""
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"raw": names, "coef": coefs})
    df = df[~df["raw"].isin(["num__Zero_enrolled_flag", "cat__Course_171"])].copy()
    df["full_label"] = df["raw"].apply(
        lambda x: friendly_feature_label(
            x, metadata["course_map"], metadata["app_mode_map"], metadata["marital_map"]
        )
    )
    df["label"] = df["full_label"].apply(shorten_label)
    pos = df[df["coef"] > 0].sort_values("coef", ascending=False).head(top_n).copy()
    pos["direction"] = "Pendorong Risiko"
    neg = df[df["coef"] < 0].sort_values("coef", ascending=True).head(top_n).copy()
    neg["direction"] = "Faktor Pelindung"
    return pd.concat([neg.sort_values("coef"), pos.sort_values("coef")], ignore_index=True)


def compute_what_if(row: dict, base_prob: float, model, feat_cols: list[str], is_full: bool) -> list[dict]:
    """Hitung simulasi skenario 'bagaimana jika' langsung menggunakan model aktif."""
    scenarios: list[dict] = []

    def eval_variant(title: str, mod: dict) -> None:
        new_row = dict(row)
        new_row.update(mod)
        prob_new = float(model.predict_proba(engineer_features(pd.DataFrame([new_row]))[feat_cols])[0, 1])
        delta = prob_new - base_prob
        if abs(delta) >= 0.002:
            scenarios.append({"title": title, "new_prob": prob_new, "delta": delta})

    if row["Tuition_fees_up_to_date"] == 0:
        eval_variant("Jika UKT dibayar lancar", {"Tuition_fees_up_to_date": 1})
    if row["Debtor"] == 1:
        eval_variant("Jika tunggakan (debtor) lunas", {"Debtor": 0})
    if row["Scholarship_holder"] == 0:
        eval_variant("Jika menerima beasiswa", {"Scholarship_holder": 1})

    if is_full and row["Curricular_units_2nd_sem_approved"] < row["Curricular_units_2nd_sem_enrolled"]:
        eval_variant(
            "Jika lulus +1 MK di Semester 2",
            {"Curricular_units_2nd_sem_approved": row["Curricular_units_2nd_sem_approved"] + 1},
        )
    elif row["Curricular_units_1st_sem_approved"] < row["Curricular_units_1st_sem_enrolled"]:
        eval_variant(
            "Jika lulus +1 MK di Semester 1",
            {"Curricular_units_1st_sem_approved": row["Curricular_units_1st_sem_approved"] + 1},
        )

    if row["Curricular_units_1st_sem_grade"] < 14.0 and row["Curricular_units_1st_sem_enrolled"] > 0:
        mod = {"Curricular_units_1st_sem_grade": min(20.0, row["Curricular_units_1st_sem_grade"] + 2.0)}
        if is_full and row["Curricular_units_2nd_sem_enrolled"] > 0:
            mod["Curricular_units_2nd_sem_grade"] = min(20.0, row["Curricular_units_2nd_sem_grade"] + 2.0)
            eval_variant("Jika nilai rata-rata naik +2 poin", mod)
        else:
            eval_variant("Jika nilai Sem 1 naik +2 poin", mod)

    scenarios.sort(key=lambda s: s["delta"])
    return scenarios[:4]


# BUILDER GRAFIK PLOTLY 
def make_gauge(prob: float) -> go.Figure:
    tier, bar_col, _, _ = classify_risk(prob)
    pct = prob * 100.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40}},
            delta={
                "reference": 30.0,
                "valueformat": ".1f",
                "suffix": " pp",
                "increasing": {"color": COLOR_HIGH},
                "decreasing": {"color": COLOR_LOW},
            },
            title={"text": f"Skor Risiko Dropout · <b>{tier}</b>", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "ticksuffix": "%"},
                "bar": {"color": bar_col, "thickness": 0.28},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(15, 157, 138, 0.18)"},
                    {"range": [30, 60], "color": "rgba(217, 119, 6, 0.20)"},
                    {"range": [60, 100], "color": "rgba(220, 38, 38, 0.18)"},
                ],
                "threshold": {"line": {"color": "#334155", "width": 3}, "thickness": 0.78, "value": 30},
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=42, b=8), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def make_diverging_bar(df: pd.DataFrame, value_col: str, title: str, x_label: str, height: int = 305) -> go.Figure:
    colors = [COLOR_HIGH if v > 0 else COLOR_LOW for v in df[value_col]]
    custom = df[["full_label", "direction"]].values if "full_label" in df.columns else df[["label", "direction"]].values
    fig = go.Figure(
        go.Bar(
            x=df[value_col],
            y=df["label"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            customdata=custom,
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Pengaruh relatif: %{x:+.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#94A3B8")
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title=x_label,
        yaxis_title="",
        height=height,
        margin=dict(l=10, r=18, t=42, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.2)", zeroline=False)
    fig.update_yaxes(automargin=True)
    return fig


def make_confusion_heatmap(cm: list[list[int]], title: str) -> go.Figure:
    z = np.array(cm)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred: Lanjut/Lulus", "Pred: Dropout"],
            y=["Aktual: Lanjut/Lulus", "Aktual: Dropout"],
            text=z,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale=[[0, "#EFF6FF"], [1, "#1D4ED8"]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Jumlah: %{z} mahasiswa<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed"),
    )
    return fig


# PRESET PROFIL SIMULASI
PRESETS = {
    "high": {
        "course": "9147", "app_mode": "1", "marital": "1", "order": 1,
        "att": 1, "age": 22, "gender": 1,
        "tuition": 0, "debtor": 0, "scholar": 0, "displaced": 0, "needs": 0,
        "prev_g": 124.0, "adm_g": 120.0,
        "s1_cred": 0, "s1_enr": 6, "s1_eval": 6, "s1_app": 3, "s1_grade": 11.5, "s1_noeval": 1,
        "s2_cred": 0, "s2_enr": 6, "s2_eval": 6, "s2_app": 3, "s2_grade": 11.0, "s2_noeval": 1,
    },
    "medium": {
        "course": "9147", "app_mode": "1", "marital": "1", "order": 2,
        "att": 1, "age": 21, "gender": 1,
        "tuition": 1, "debtor": 0, "scholar": 0, "displaced": 0, "needs": 0,
        "prev_g": 128.0, "adm_g": 124.0,
        "s1_cred": 0, "s1_enr": 6, "s1_eval": 7, "s1_app": 4, "s1_grade": 11.8, "s1_noeval": 0,
        "s2_cred": 0, "s2_enr": 6, "s2_eval": 7, "s2_app": 4, "s2_grade": 11.5, "s2_noeval": 0,
    },
    "low": {
        "course": "9500", "app_mode": "1", "marital": "1", "order": 1,
        "att": 1, "age": 19, "gender": 0,
        "tuition": 1, "debtor": 0, "scholar": 1, "displaced": 1, "needs": 0,
        "prev_g": 145.0, "adm_g": 142.0,
        "s1_cred": 0, "s1_enr": 6, "s1_eval": 6, "s1_app": 6, "s1_grade": 14.2, "s1_noeval": 0,
        "s2_cred": 0, "s2_enr": 6, "s2_eval": 6, "s2_app": 6, "s2_grade": 14.5, "s2_noeval": 0,
    },
}


def _set_preset_values(name: str, course_codes: list[str], app_codes: list[str], marital_codes: list[str]) -> None:
    data = PRESETS[name].copy()
    if data["course"] not in course_codes:
        data["course"] = course_codes[0]
    if data["app_mode"] not in app_codes:
        data["app_mode"] = app_codes[0]
    if data["marital"] not in marital_codes:
        data["marital"] = marital_codes[0]
    for k, v in data.items():
        st.session_state[f"sim_{k}"] = v


def init_sim_state(course_codes: list[str], app_codes: list[str], marital_codes: list[str]) -> None:
    if "sim_initialized" not in st.session_state or "sim_course" not in st.session_state:
        _set_preset_values("medium", course_codes, app_codes, marital_codes)
        st.session_state["sim_initialized"] = True


def apply_preset(name: str, course_codes: list[str], app_codes: list[str], marital_codes: list[str]) -> None:
    _set_preset_values(name, course_codes, app_codes, marital_codes)
    if hasattr(st, "toast"):
        label_map = {"high": "Risiko Tinggi", "medium": "Risiko Sedang", "low": "Risiko Rendah"}
        st.toast(f"Contoh profil {label_map[name]} dimuat.")


# MUAT MODEL & CEK KESESUAIAN FITUR
try:
    model_full, model_sem1, metadata = load_artifacts(str(MODEL_DIR))
except Exception as exc:
    st.error(
        f"Gagal memuat artefak model dari `{BASE_DIR}` maupun `{BASE_DIR / 'model'}`: {exc}. "
        "Pastikan `model_dropout.joblib`, `model_sem1_early.joblib`, dan `model_metadata.json` "
        "berada satu folder dengan `app.py` atau di dalam subfolder `model/`."
    )
    st.stop()

meta_full_cols = metadata["cat_cols"] + metadata["num_cols_full"]
meta_sem1_cols = metadata["cat_cols"] + metadata["num_cols_sem1"]
expected_full_cols = get_expected_features(model_full, meta_full_cols)
expected_sem1_cols = get_expected_features(model_sem1, meta_sem1_cols)

if set(expected_full_cols) != set(meta_full_cols):
    st.warning(
        "Peringatan: daftar fitur pada `model_dropout.joblib` (`feature_names_in_`) "
        "berbeda dengan `model_metadata.json`. Aplikasi mengikuti `feature_names_in_`."
    )
if set(expected_sem1_cols) != set(meta_sem1_cols):
    st.warning(
        "Peringatan: daftar fitur pada `model_sem1_early.joblib` (`feature_names_in_`) "
        "berbeda dengan `model_metadata.json`. Aplikasi mengikuti `feature_names_in_`."
    )

course_map = metadata["course_map"]
marital_map = metadata["marital_map"]
app_mode_map = metadata["app_mode_map"]
course_codes = sorted(course_map.keys(), key=lambda k: course_map[k])
marital_codes = sorted(marital_map.keys(), key=lambda k: int(k))
app_codes = sorted(app_mode_map.keys(), key=lambda k: int(k))

init_sim_state(course_codes, app_codes, marital_codes)

# HERO HEADER
HERO_HTML = (
    '<div class="hero-wrap">'
    '<div class="hero-badge">JAYA JAYA INSTITUT · SISTEM PERINGATAN DINI</div>'
    '<h1 class="hero-title">Deteksi Dini Risiko Dropout Mahasiswa</h1>'
    '<p class="hero-subtitle">'
    "Simulasikan skenario mahasiswa secara langsung, analisis data angkatan dalam satu unggahan, "
    "dan pahami faktor utama yang memengaruhi retensi studi."
    "</p></div>"
)
st.markdown(HERO_HTML, unsafe_allow_html=True)

tab_sim, tab_batch, tab_insight = st.tabs([
    "Simulasi Mahasiswa",
    "Analisis Batch (CSV)",
    "Insight Model",
])

# TAB 1: SIMULASI MAHASISWA 
with tab_sim:
    top_l, top_r = cols_aligned([1.15, 1.35], valign="center", gap="medium")
    with top_l:
        sim_mode = mode_selector(
            "Mode evaluasi",
            ["Evaluasi Lengkap (Sem 1 & 2)", "Deteksi Dini (Sem 1)"],
            key="sim_mode",
            default="Evaluasi Lengkap (Sem 1 & 2)",
        )
    with top_r:
        st.caption("Muat contoh profil cepat (hasil langsung berubah):")
        p1, p2, p3 = st.columns(3)
        p1.button(
            "Risiko Tinggi",
            key="btn_preset_high",
            on_click=apply_preset,
            args=("high", course_codes, app_codes, marital_codes),
            **stretch_btn_kwargs(),
        )
        p2.button(
            "Risiko Sedang",
            key="btn_preset_med",
            on_click=apply_preset,
            args=("medium", course_codes, app_codes, marital_codes),
            **stretch_btn_kwargs(),
        )
        p3.button(
            "Risiko Rendah",
            key="btn_preset_low",
            on_click=apply_preset,
            args=("low", course_codes, app_codes, marital_codes),
            **stretch_btn_kwargs(),
        )

    is_full = sim_mode == "Evaluasi Lengkap (Sem 1 & 2)"
    col_in, col_out = cols_aligned([1.08, 0.92], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown("**1. Finansial & Beasiswa**")
            st.caption("Ubah status UKT, tunggakan, atau beasiswa untuk melihat perubahan skor secara langsung.")
            f1, f2, f3 = st.columns(3)
            with f1:
                tuition_ok = st.selectbox(
                    "Pembayaran UKT",
                    [1, 0],
                    format_func=lambda x: "Lancar" if x == 1 else "Menunggak",
                    key="sim_tuition",
                )
            with f2:
                debtor = st.selectbox(
                    "Status Tunggakan",
                    [0, 1],
                    format_func=lambda x: "Ada (Debtor)" if x == 1 else "Tidak Ada",
                    key="sim_debtor",
                )
            with f3:
                scholarship = st.selectbox(
                    "Beasiswa",
                    [0, 1],
                    format_func=lambda x: "Penerima" if x == 1 else "Tidak",
                    key="sim_scholar",
                )

        with st.container(border=True):
            st.markdown("**2. Performa Akademik — Semester 1**")
            a1, a2 = st.columns(2)
            with a1:
                s1_enr = st.slider("MK Diambil (Sem 1)", 0, 26, key="sim_s1_enr")
                s1_app = st.slider("MK Lulus (Sem 1)", 0, 26, key="sim_s1_app")
            with a2:
                s1_grade = st.slider("Nilai Rata-Rata (0–20)", 0.0, 20.0, step=0.1, key="sim_s1_grade")
                s1_noeval = st.slider("MK Tanpa Evaluasi (Sem 1)", 0, 20, key="sim_s1_noeval")

            with st.expander("Detail tambahan Semester 1 (opsional)"):
                d1, d2 = st.columns(2)
                s1_cred = d1.number_input("MK Konversi/Diakui (Sem 1)", 0, 26, key="sim_s1_cred")
                s1_eval = d2.number_input("Total Evaluasi (Sem 1)", 0, 45, key="sim_s1_eval")

        if is_full:
            with st.container(border=True):
                st.markdown("**3. Performa Akademik — Semester 2**")
                b1, b2 = st.columns(2)
                with b1:
                    s2_enr = st.slider("MK Diambil (Sem 2)", 0, 26, key="sim_s2_enr")
                    s2_app = st.slider("MK Lulus (Sem 2)", 0, 26, key="sim_s2_app")
                with b2:
                    s2_grade = st.slider("Nilai Rata-Rata Sem 2 (0–20)", 0.0, 20.0, step=0.1, key="sim_s2_grade")
                    s2_noeval = st.slider("MK Tanpa Evaluasi (Sem 2)", 0, 20, key="sim_s2_noeval")

                with st.expander("Detail tambahan Semester 2 (opsional)"):
                    e1, e2 = st.columns(2)
                    s2_cred = e1.number_input("MK Konversi/Diakui (Sem 2)", 0, 26, key="sim_s2_cred")
                    s2_eval = e2.number_input("Total Evaluasi (Sem 2)", 0, 40, key="sim_s2_eval")
        else:
            s2_enr = int(st.session_state.get("sim_s2_enr", 0))
            s2_app = int(st.session_state.get("sim_s2_app", 0))
            s2_grade = float(st.session_state.get("sim_s2_grade", 0.0))
            s2_noeval = int(st.session_state.get("sim_s2_noeval", 0))
            s2_cred = int(st.session_state.get("sim_s2_cred", 0))
            s2_eval = int(st.session_state.get("sim_s2_eval", 0))

        active_course_label = course_map.get(st.session_state["sim_course"], st.session_state["sim_course"])
        with st.expander(f"Profil & Pendaftaran Mahasiswa — {active_course_label}"):
            pr1, pr2 = st.columns(2)
            with pr1:
                course_sel = st.selectbox(
                    "Program Studi",
                    course_codes,
                    format_func=lambda k: course_map[k],
                    key="sim_course",
                )
                app_mode_sel = st.selectbox(
                    "Jalur Pendaftaran",
                    app_codes,
                    format_func=lambda k: app_mode_map[k],
                    key="sim_app_mode",
                )
                marital_sel = st.selectbox(
                    "Status Pernikahan",
                    marital_codes,
                    format_func=lambda k: marital_map[k],
                    key="sim_marital",
                )
                attendance = st.selectbox(
                    "Jadwal Kuliah",
                    [1, 0],
                    format_func=lambda x: "Siang" if x == 1 else "Malam",
                    key="sim_att",
                )
                app_order = st.number_input("Urutan Pilihan Prodi (0–9)", 0, 9, key="sim_order")
            with pr2:
                age = st.slider("Usia Saat Mendaftar", 17, 70, key="sim_age")
                gender = st.selectbox(
                    "Gender",
                    [0, 1],
                    format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan",
                    key="sim_gender",
                )
                displaced = st.selectbox(
                    "Mahasiswa Perantau",
                    [0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="sim_displaced",
                )
                special_needs = st.selectbox(
                    "Kebutuhan Khusus",
                    [0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="sim_needs",
                )
                prev_grade = st.number_input("Nilai Pendidikan Sebelumnya (0–200)", 0.0, 200.0, key="sim_prev_g")
                adm_grade = st.number_input("Nilai Ujian Masuk (0–200)", 0.0, 200.0, key="sim_adm_g")

    row_in = {
        "Marital_status": int(marital_sel),
        "Application_mode": int(app_mode_sel),
        "Application_order": int(app_order),
        "Course": int(course_sel),
        "Daytime_evening_attendance": int(attendance),
        "Previous_qualification_grade": float(prev_grade),
        "Admission_grade": float(adm_grade),
        "Displaced": int(displaced),
        "Educational_special_needs": int(special_needs),
        "Debtor": int(debtor),
        "Tuition_fees_up_to_date": int(tuition_ok),
        "Gender": int(gender),
        "Scholarship_holder": int(scholarship),
        "Age_at_enrollment": int(age),
        "Curricular_units_1st_sem_credited": int(s1_cred),
        "Curricular_units_1st_sem_enrolled": int(s1_enr),
        "Curricular_units_1st_sem_evaluations": int(s1_eval),
        "Curricular_units_1st_sem_approved": int(s1_app),
        "Curricular_units_1st_sem_grade": float(s1_grade),
        "Curricular_units_1st_sem_without_evaluations": int(s1_noeval),
        "Curricular_units_2nd_sem_credited": int(s2_cred) if is_full else 0,
        "Curricular_units_2nd_sem_enrolled": int(s2_enr) if is_full else 0,
        "Curricular_units_2nd_sem_evaluations": int(s2_eval) if is_full else 0,
        "Curricular_units_2nd_sem_approved": int(s2_app) if is_full else 0,
        "Curricular_units_2nd_sem_grade": float(s2_grade) if is_full else 0.0,
        "Curricular_units_2nd_sem_without_evaluations": int(s2_noeval) if is_full else 0,
    }

    active_model = model_full if is_full else model_sem1
    expected_cols = expected_full_cols if is_full else expected_sem1_cols
    x_fe = engineer_features(pd.DataFrame([row_in]))
    missing_feats = validate_feature_columns(x_fe, expected_cols)

    with col_out:
        if missing_feats:
            st.error(
                "Ketidaksesuaian fitur antara form input dan `model.feature_names_in_`: "
                f"{missing_feats}. Pastikan seluruh fitur yang dilatih di notebook tersedia di `app.py`."
            )
        else:
            x_model = x_fe[expected_cols]
            prob = float(active_model.predict_proba(x_model)[0, 1])
            tier, tier_col, bg_col, border_col = classify_risk(prob)
            recs = tailored_recommendations(row_in, prob, is_full)
            whatifs = compute_what_if(row_in, prob, active_model, expected_cols, is_full)
            contrib_df = get_top_contributions(active_model, x_model, metadata, top_n=4)

            if row_in["Course"] == 171 or (
                row_in["Curricular_units_1st_sem_enrolled"] == 0
                and (not is_full or row_in["Curricular_units_2nd_sem_enrolled"] == 0)
            ):
                st.warning(
                    "Catatan khusus: Prodi Animation & Multimedia Design (kode 171) atau kondisi 0 MK diambil "
                    "memiliki pola kurikulum berbeda pada data historis. Verifikasi hasil secara manual bersama bagian akademik."
                )
            if row_in["Curricular_units_1st_sem_approved"] > row_in["Curricular_units_1st_sem_enrolled"] + row_in["Curricular_units_1st_sem_credited"]:
                st.caption("Info input: Jumlah MK Lulus Sem 1 melebihi MK Diambil + Konversi. Pastikan angka sudah sesuai.")

            with st.container(border=True):
                show_chart(make_gauge(prob), key="sim_gauge")

                rec_html = "".join(f'<li style="margin-bottom:0.2rem;">{esc(t)}</li>' for t in recs)
                st.markdown(
                    f'<div class="risk-banner" style="--bg-col:{bg_col};--border-col:{border_col};--pill-col:{tier_col};">'
                    f'<div class="risk-pill">KATEGORI RISIKO {tier.upper()}</div>'
                    f'<p class="risk-advice"><strong>Langkah yang disarankan:</strong></p>'
                    f'<ul style="margin:0.32rem 0 0 1.1rem;padding:0;font-size:0.85rem;color:#1E293B;line-height:1.45;">{rec_html}</ul>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

                st.markdown("**Simulasi Cepat: Dampak Perubahan**")
                if whatifs:
                    w_cols = st.columns(2)
                    for idx, sc in enumerate(whatifs):
                        delta_pp = sc["delta"] * 100.0
                        d_col = COLOR_LOW if delta_pp < 0 else COLOR_HIGH
                        sign = "" if delta_pp < 0 else "+"
                        with w_cols[idx % 2]:
                            st.markdown(
                                f'<div class="whatif-card">'
                                f'<div class="whatif-title">{esc(sc["title"])}</div>'
                                f'<div class="whatif-delta" style="color:{d_col};">{sign}{delta_pp:.1f} pp</div>'
                                f'<div class="whatif-sub">Menjadi {fmt_pct_id(sc["new_prob"])}</div>'
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                else:
                    st.caption("Profil saat ini sudah berada pada kondisi finansial dan akademik yang relatif optimal.")

            with st.container(border=True):
                if not contrib_df.empty:
                    show_chart(
                        make_diverging_bar(
                            contrib_df,
                            value_col="score",
                            title="Faktor Terkuat pada Profil Ini",
                            x_label="Kiri: Menurunkan Risiko  |  Kanan: Menaikkan Risiko",
                            height=280,
                        ),
                        key="sim_contrib_bar",
                    )
                else:
                    st.caption("Belum ada faktor dominan yang menonjol pada kombinasi input ini.")

# TAB 2: ANALISIS BATCH (UPLOAD CSV ATAU MUAT data.csv)
with tab_batch:
    st.markdown('<div class="section-heading">Analisis Risiko Massal</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Unggah file CSV berformat <code>data.csv</code> (pemisah <code>;</code> atau <code>,</code> terdeteksi otomatis) '
        "untuk memetakan prioritas bimbingan seluruh angkatan.</p>",
        unsafe_allow_html=True,
    )

    up_col, smp_col = cols_aligned([1.6, 0.9], valign="bottom", gap="medium")
    with up_col:
        uploaded = st.file_uploader("Unggah file CSV mahasiswa", type=["csv"], key="batch_uploader")
    with smp_col:
        if SAMPLE_CSV_PATH is not None:
            if st.button("Gunakan data.csv bawaan", key="btn_load_sample", **stretch_btn_kwargs()):
                st.session_state["use_sample_csv"] = True
            if st.session_state.get("use_sample_csv") and uploaded is None:
                if st.button("Bersihkan dataset bawaan", key="btn_clear_sample", **stretch_btn_kwargs()):
                    st.session_state["use_sample_csv"] = False
                    st.rerun()

    raw_df: pd.DataFrame | None = None
    source_name = ""
    if uploaded is not None:
        raw_df = load_csv_auto(uploaded)
        source_name = uploaded.name
        st.session_state["use_sample_csv"] = False
    elif st.session_state.get("use_sample_csv") and SAMPLE_CSV_PATH is not None:
        raw_df = load_csv_path(str(SAMPLE_CSV_PATH))
        source_name = f"{SAMPLE_CSV_PATH.name} (bawaan)"

    if raw_df is None:
        with st.container(border=True):
            st.markdown(
                "**Belum ada data yang dimuat.** Unggah file CSV mahasiswa di atas"
                + (" atau klik **Gunakan data.csv bawaan** untuk langsung mencoba visualisasi." if SAMPLE_CSV_PATH else ".")
            )
            st.caption(
                "Kolom minimal: data profil/pendaftaran, status UKT/debtor/beasiswa, serta MK diambil/lulus "
                "dan nilai Semester 1 (ditambah Semester 2 untuk Evaluasi Lengkap)."
            )
    else:
        with st.container(border=True):
            c_m, c_th, c_rf, c_cf = st.columns([1.2, 1.0, 1.1, 1.2])
            with c_m:
                batch_mode = st.selectbox(
                    "Model prediksi",
                    ["Evaluasi Lengkap (Sem 1 & 2)", "Deteksi Dini (Sem 1)"],
                    key="batch_mode",
                )
            with c_th:
                alert_thr = st.slider(
                    "Ambang prioritas intervensi (%)",
                    min_value=20,
                    max_value=70,
                    value=30,
                    step=5,
                    key="batch_alert_thr",
                )
            with c_rf:
                risk_filter = st.multiselect(
                    "Kategori risiko",
                    ["Tinggi", "Sedang", "Rendah"],
                    default=["Tinggi", "Sedang", "Rendah"],
                    key="batch_risk_filter",
                )
            with c_cf:
                avail_courses = (
                    sorted(map_course_series(raw_df["Course"].dropna(), course_map).unique().tolist())
                    if "Course" in raw_df.columns
                    else []
                )
                course_filter = st.multiselect(
                    "Filter program studi (opsional)",
                    avail_courses,
                    default=[],
                    placeholder="Semua program studi",
                    key="batch_course_filter",
                )

        required_base = [
            "Marital_status", "Application_mode", "Application_order", "Course",
            "Daytime_evening_attendance", "Previous_qualification_grade", "Admission_grade",
            "Displaced", "Educational_special_needs", "Debtor", "Tuition_fees_up_to_date",
            "Gender", "Scholarship_holder", "Age_at_enrollment",
            "Curricular_units_1st_sem_credited", "Curricular_units_1st_sem_enrolled",
            "Curricular_units_1st_sem_evaluations", "Curricular_units_1st_sem_approved",
            "Curricular_units_1st_sem_grade", "Curricular_units_1st_sem_without_evaluations",
        ]
        is_batch_full = batch_mode == "Evaluasi Lengkap (Sem 1 & 2)"
        sem2_cols = [
            "Curricular_units_2nd_sem_credited", "Curricular_units_2nd_sem_enrolled",
            "Curricular_units_2nd_sem_evaluations", "Curricular_units_2nd_sem_approved",
            "Curricular_units_2nd_sem_grade", "Curricular_units_2nd_sem_without_evaluations",
        ]
        if is_batch_full:
            required_cols = required_base + sem2_cols
            b_model = model_full
            b_expected_cols = expected_full_cols
        else:
            required_cols = required_base
            b_model = model_sem1
            b_expected_cols = expected_sem1_cols

        missing = [c for c in required_cols if c not in raw_df.columns]
        if missing:
            st.error(f"Kolom wajib berikut belum ada di `{source_name}`: {missing}")
        else:
            work_df = raw_df.copy()
            for col in sem2_cols:
                if col not in work_df.columns:
                    work_df[col] = 0

            fe_df = engineer_features(work_df)
            missing_model_feats = validate_feature_columns(fe_df, b_expected_cols)
            if missing_model_feats:
                st.error(
                    "Ketidaksesuaian fitur antara data batch dan `model.feature_names_in_`: "
                    f"{missing_model_feats}"
                )
            else:
                probs = b_model.predict_proba(fe_df[b_expected_cols])[:, 1]

                out_df = raw_df.copy()
                out_df["Program_Studi"] = map_course_series(out_df["Course"], course_map)
                out_df["Probabilitas_Dropout"] = np.round(probs, 4)
                out_df["Skor_Risiko_Pct"] = np.round(probs * 100.0, 1)
                out_df["Kategori_Risiko"] = pd.cut(
                    probs,
                    bins=[-0.01, 0.30, 0.60, 1.01],
                    labels=["Rendah", "Sedang", "Tinggi"],
                ).astype(str)
                out_df["Rasio_Lulus_MK"] = np.round(
                    (fe_df["Overall_approval_rate"] if is_batch_full else fe_df["Approval_rate_1st"]) * 100.0,
                    1,
                )
                out_df["Status_UKT"] = np.where(out_df["Tuition_fees_up_to_date"] == 1, "Lancar", "Menunggak")

                filt_df = out_df[out_df["Kategori_Risiko"].isin(risk_filter)].copy()
                if course_filter:
                    filt_df = filt_df[filt_df["Program_Studi"].isin(course_filter)].copy()

                st.caption(
                    f"Sumber data: **{source_name}** · Menampilkan **{len(filt_df):,}** dari {len(out_df):,} mahasiswa."
                    .replace(",", ".")
                )

                n_filt = len(filt_df)
                n_high = int((filt_df["Kategori_Risiko"] == "Tinggi").sum()) if n_filt else 0
                n_alert = int((filt_df["Skor_Risiko_Pct"] >= alert_thr).sum()) if n_filt else 0
                n_low = int((filt_df["Kategori_Risiko"] == "Rendah").sum()) if n_filt else 0
                avg_risk = float(filt_df["Probabilitas_Dropout"].mean()) if n_filt else 0.0

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.markdown(render_kpi_card("Total Mahasiswa", f"{n_filt:,}".replace(",", "."), "Sesuai filter aktif", COLOR_ACCENT), unsafe_allow_html=True)
                k2.markdown(render_kpi_card("Risiko Tinggi", f"{n_high:,}".replace(",", "."), "Skor >= 60% (segera tindak)", COLOR_HIGH), unsafe_allow_html=True)
                k3.markdown(
                    render_kpi_card(
                        f"Perlu Alert (>={alert_thr}%)",
                        f"{n_alert:,}".replace(",", "."),
                        fmt_pct_id(n_alert / n_filt) if n_filt else "0%",
                        COLOR_MED,
                    ),
                    unsafe_allow_html=True,
                )
                k4.markdown(render_kpi_card("Risiko Rendah", f"{n_low:,}".replace(",", "."), "Skor < 30% (pantau rutin)", COLOR_LOW), unsafe_allow_html=True)
                k5.markdown(render_kpi_card("Rata-Rata Risiko", fmt_pct_id(avg_risk), "Rata-rata skor kelompok", "#475569"), unsafe_allow_html=True)

                if n_filt > 0:
                    st.markdown('<div class="section-heading">Ringkasan Cepat Data Terfilter</div>', unsafe_allow_html=True)
                    ins1, ins2, ins3 = st.columns(3)

                    hr_only = filt_df[filt_df["Kategori_Risiko"] == "Tinggi"]
                    if not hr_only.empty:
                        top_p = hr_only["Program_Studi"].value_counts()
                        top_p_name = str(top_p.index[0])
                        top_p_cnt = int(top_p.iloc[0])
                        ukt_share = float((hr_only["Tuition_fees_up_to_date"] == 0).mean())
                    else:
                        top_p_name, top_p_cnt, ukt_share = "-", 0, 0.0

                    c171_cnt = int((pd.to_numeric(filt_df["Course"], errors="coerce") == 171).sum())
                    ins1.markdown(
                        render_insight_card(
                            "Prodi Beban Risiko Tertinggi",
                            f"{top_p_cnt} mahasiswa" if top_p_cnt else "0 mahasiswa",
                            f"{top_p_name} memiliki jumlah mahasiswa risiko tinggi terbanyak." if top_p_cnt else "Tidak ada kategori risiko tinggi pada filter ini.",
                            COLOR_HIGH,
                        ),
                        unsafe_allow_html=True,
                    )
                    ins2.markdown(
                        render_insight_card(
                            "Tunggakan UKT di Risiko Tinggi",
                            fmt_pct_id(ukt_share),
                            "Proporsi mahasiswa risiko tinggi yang pembayaran UKT-nya menunggak.",
                            COLOR_MED,
                        ),
                        unsafe_allow_html=True,
                    )
                    ins3.markdown(
                        render_insight_card(
                            "Catatan Khusus Prodi 171",
                            f"{c171_cnt} mahasiswa",
                            "Animation & Multimedia Design perlu verifikasi manual bila tercatat 0 MK diambil."
                            if c171_cnt
                            else "Tidak ada catatan dari Program Studi 171 pada filter aktif.",
                            COLOR_ACCENT,
                        ),
                        unsafe_allow_html=True,
                    )

                    st.write("")
                    g1, g2 = st.columns(2)
                    with g1:
                        with st.container(border=True):
                            fig_hist = px.histogram(
                                filt_df,
                                x="Skor_Risiko_Pct",
                                color="Kategori_Risiko",
                                nbins=25,
                                title="Distribusi Skor Risiko Dropout",
                                labels={"Skor_Risiko_Pct": "Skor Risiko (%)", "count": "Jumlah Mahasiswa"},
                                color_discrete_map=RISK_COLORS,
                                category_orders={"Kategori_Risiko": ["Rendah", "Sedang", "Tinggi"]},
                            )
                            fig_hist.add_vline(
                                x=alert_thr,
                                line_dash="dash",
                                line_color="#0F172A",
                                line_width=2,
                                annotation_text=f"Ambang {alert_thr}%",
                                annotation_position="top right",
                            )
                            fig_hist.update_layout(
                                height=320,
                                margin=dict(l=10, r=15, t=44, b=36),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                legend_title_text="",
                                legend=dict(orientation="h", yanchor="bottom", y=-0.30, x=0.0),
                            )
                            fig_hist.update_yaxes(title_text="Jumlah Mahasiswa", gridcolor="rgba(148,163,184,0.2)")
                            show_chart(fig_hist, key="batch_hist")

                    with g2:
                        with st.container(border=True):
                            bar_metric = mode_selector(
                                "Tampilkan per prodi berdasarkan",
                                ["Jumlah Risiko Tinggi", "Persentase Risiko Tinggi"],
                                key="batch_bar_metric",
                                default="Jumlah Risiko Tinggi",
                            )
                            prodi_agg = filt_df.groupby("Program_Studi", as_index=False).agg(
                                Total=("Skor_Risiko_Pct", "size"),
                                Risiko_Tinggi=("Kategori_Risiko", lambda s: int((s == "Tinggi").sum())),
                            )
                            prodi_agg["Pct_Tinggi"] = np.where(
                                prodi_agg["Total"] > 0,
                                prodi_agg["Risiko_Tinggi"] / prodi_agg["Total"] * 100.0,
                                0.0,
                            )
                            if bar_metric == "Jumlah Risiko Tinggi":
                                top_df = prodi_agg.sort_values("Risiko_Tinggi", ascending=False).head(10)
                                x_col, x_lbl = "Risiko_Tinggi", "Jumlah Mahasiswa Risiko Tinggi"
                                hover_tmpl = "<b>%{y}</b><br>Risiko Tinggi: %{x} mhs<br>Total Prodi: %{customdata[0]} mhs<extra></extra>"
                            else:
                                top_df = prodi_agg.sort_values("Pct_Tinggi", ascending=False).head(10)
                                x_col, x_lbl = "Pct_Tinggi", "Persentase Risiko Tinggi (%)"
                                hover_tmpl = "<b>%{y}</b><br>Risiko Tinggi: %{x:.1f}%<br>Total Prodi: %{customdata[0]} mhs<extra></extra>"

                            fig_bar = go.Figure(
                                go.Bar(
                                    x=top_df[x_col],
                                    y=top_df["Program_Studi"].apply(shorten_label),
                                    orientation="h",
                                    marker_color=COLOR_HIGH,
                                    customdata=top_df[["Total"]].values,
                                    hovertemplate=hover_tmpl,
                                )
                            )
                            fig_bar.update_layout(
                                title=dict(text=f"Top 10 Program Studi ({bar_metric})", font=dict(size=14)),
                                xaxis_title=x_lbl,
                                height=275,
                                margin=dict(l=10, r=18, t=40, b=32),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                yaxis=dict(categoryorder="total ascending", automargin=True),
                            )
                            fig_bar.update_xaxes(gridcolor="rgba(148,163,184,0.2)")
                            show_chart(fig_bar, key="batch_prodi_bar")

                    g3, g4 = st.columns([0.85, 1.15])
                    with g3:
                        with st.container(border=True):
                            pie_df = (
                                filt_df["Kategori_Risiko"]
                                .value_counts()
                                .reindex(["Rendah", "Sedang", "Tinggi"], fill_value=0)
                                .reset_index()
                            )
                            pie_df.columns = ["Kategori", "Jumlah"]
                            fig_donut = px.pie(
                                pie_df,
                                names="Kategori",
                                values="Jumlah",
                                hole=0.58,
                                title="Komposisi Kategori Risiko",
                                color="Kategori",
                                color_discrete_map=RISK_COLORS,
                            )
                            fig_donut.update_traces(
                                textposition="inside",
                                textinfo="percent",
                                hovertemplate="<b>%{label}</b><br>%{value} mahasiswa (%{percent})<extra></extra>",
                            )
                            fig_donut.update_layout(
                                height=310,
                                margin=dict(l=10, r=10, t=44, b=20),
                                paper_bgcolor="rgba(0,0,0,0)",
                                legend=dict(orientation="h", yanchor="bottom", y=-0.12, x=0.12),
                            )
                            show_chart(fig_donut, key="batch_donut")

                    with g4:
                        with st.container(border=True):
                            sample_sc = filt_df.sample(n=1200, random_state=42) if len(filt_df) > 1200 else filt_df
                            fig_sc = px.scatter(
                                sample_sc,
                                x="Rasio_Lulus_MK",
                                y="Skor_Risiko_Pct",
                                color="Kategori_Risiko",
                                opacity=0.68,
                                title="Hubungan Rasio Kelulusan MK vs Skor Risiko",
                                labels={
                                    "Rasio_Lulus_MK": "Rasio Kelulusan MK (%)",
                                    "Skor_Risiko_Pct": "Skor Risiko Dropout (%)",
                                },
                                hover_data={
                                    "Program_Studi": True,
                                    "Status_UKT": True,
                                    "Age_at_enrollment": True,
                                    "Kategori_Risiko": False,
                                },
                                color_discrete_map=RISK_COLORS,
                                category_orders={"Kategori_Risiko": ["Rendah", "Sedang", "Tinggi"]},
                            )
                            fig_sc.add_hline(y=alert_thr, line_dash="dash", line_color="#475569", line_width=1.4)
                            fig_sc.update_layout(
                                height=310,
                                margin=dict(l=10, r=15, t=44, b=36),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                legend_title_text="",
                                legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0.0),
                            )
                            fig_sc.update_xaxes(range=[-3, 103], gridcolor="rgba(148,163,184,0.2)")
                            fig_sc.update_yaxes(range=[-3, 103], gridcolor="rgba(148,163,184,0.2)")
                            show_chart(fig_sc, key="batch_scatter")

                    st.markdown('<div class="section-heading">Daftar Prioritas Tindak Lanjut</div>', unsafe_allow_html=True)
                    t_search, t_dl = cols_aligned([2.2, 0.8], valign="bottom", gap="medium")
                    with t_search:
                        search_txt = st.text_input(
                            "Cari program studi, status UKT, atau kategori risiko",
                            placeholder="Contoh: Nursing, Informatics, Menunggak...",
                            key="batch_search",
                        )
                    table_df = filt_df.sort_values("Probabilitas_Dropout", ascending=False).copy()
                    if search_txt.strip():
                        q = search_txt.strip().lower()
                        mask = (
                            table_df["Program_Studi"].str.lower().str.contains(q, na=False)
                            | table_df["Status_UKT"].str.lower().str.contains(q, na=False)
                            | table_df["Kategori_Risiko"].str.lower().str.contains(q, na=False)
                        )
                        table_df = table_df[mask].copy()

                    export_bytes = table_df.to_csv(index=False).encode("utf-8")
                    with t_dl:
                        st.download_button(
                            "Download CSV Hasil",
                            data=export_bytes,
                            file_name="hasil_prediksi_dropout_jaya_jaya_institut.csv",
                            mime="text/csv",
                            **stretch_dl_kwargs(),
                        )

                    preview_cols = [
                        "Program_Studi",
                        "Skor_Risiko_Pct",
                        "Kategori_Risiko",
                        "Status_UKT",
                        "Rasio_Lulus_MK",
                        "Age_at_enrollment",
                    ]
                    view_df = table_df[preview_cols].head(200).copy()
                    view_df.columns = [
                        "Program Studi",
                        "Skor Risiko (%)",
                        "Kategori",
                        "Status UKT",
                        "Rasio Lulus MK (%)",
                        "Usia",
                    ]
                    show_df(
                        view_df,
                        column_config={
                            "Skor Risiko (%)": st.column_config.ProgressColumn(
                                "Skor Risiko (%)", format="%.1f%%", min_value=0, max_value=100
                            ),
                            "Rasio Lulus MK (%)": st.column_config.NumberColumn(
                                "Rasio Lulus MK (%)", format="%.1f%%"
                            ),
                        },
                        height=360,
                    )
                else:
                    st.info("Tidak ada mahasiswa yang cocok dengan kombinasi filter saat ini.")

# TAB 3: INSIGHT MODEL
with tab_insight:
    mf = metadata["metrics_full"]
    ms = metadata["metrics_sem1"]
    hist = compute_historical_summary(str(SAMPLE_CSV_PATH) if SAMPLE_CSV_PATH else None)

    st.markdown('<div class="section-heading">Seberapa Andal Sistem Ini?</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Ringkasan kemampuan model pada data uji yang belum pernah dilihat sebelumnya — '
        "disajikan dalam bahasa sederhana tanpa tumpukan istilah teknis.</p>",
        unsafe_allow_html=True,
    )

    mk1, mk2, mk3, mk4 = st.columns(4)
    mk1.markdown(
        render_kpi_card(
            "Daya Tangkap Risiko (Ambang 30%)",
            fmt_pct_id(mf["recall_at_30pct"]),
            f"Menangkap sekitar {round(mf['recall_at_30pct'] * 100)} dari 100 mahasiswa yang benar-benar dropout.",
            COLOR_HIGH,
        ),
        unsafe_allow_html=True,
    )
    mk2.markdown(
        render_kpi_card(
            "Akurasi Model Lengkap",
            fmt_pct_id(mf["test_acc"]),
            "Ketepatan klasifikasi keseluruhan setelah nilai Semester 1 & 2 tersedia.",
            COLOR_ACCENT,
        ),
        unsafe_allow_html=True,
    )
    mk3.markdown(
        render_kpi_card(
            "Deteksi Dini Semester 1",
            fmt_pct_id(ms["recall_at_30pct"]),
            f"Sudah menjaring sekitar {round(ms['recall_at_30pct'] * 100)} dari 100 risiko dropout sejak akhir Sem 1.",
            COLOR_MED,
        ),
        unsafe_allow_html=True,
    )
    mk4.markdown(
        render_kpi_card(
            "Daya Pembeda Skor (AUC)",
            f"{mf['test_auc']:.2f}".replace(".", ","),
            "Skala 0,50–1,00. Sangat kuat untuk mengurutkan siapa yang paling butuh bantuan.",
            COLOR_LOW,
        ),
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Perbandingan Dua Mode Evaluasi</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Semakin lengkap data semester yang masuk, semakin tajam pemetaan risiko yang dihasilkan.</p>',
        unsafe_allow_html=True,
    )
    cmp_l, cmp_r = cols_aligned([1.28, 0.72], gap="medium")
    with cmp_l:
        with st.container(border=True):
            metric_names = [
                "Daya Tangkap (30%)",
                "Akurasi Umum",
                "Ketepatan Prediksi",
                "Keseimbangan (F1)",
            ]
            sem1_vals = [
                ms["recall_at_30pct"] * 100,
                ms["test_acc"] * 100,
                ms["test_prec"] * 100,
                ms["test_f1"] * 100,
            ]
            full_vals = [
                mf["recall_at_30pct"] * 100,
                mf["test_acc"] * 100,
                mf["test_prec"] * 100,
                mf["test_f1"] * 100,
            ]
            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Bar(
                    name="Deteksi Dini (Sem 1)",
                    x=metric_names,
                    y=sem1_vals,
                    marker_color="#60A5FA",
                    text=[f"{v:.1f}%" for v in sem1_vals],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Deteksi Dini Sem 1: %{y:.1f}%<extra></extra>",
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    name="Evaluasi Lengkap (Sem 1 & 2)",
                    x=metric_names,
                    y=full_vals,
                    marker_color=COLOR_ACCENT,
                    text=[f"{v:.1f}%" for v in full_vals],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Evaluasi Lengkap Sem 1 & 2: %{y:.1f}%<extra></extra>",
                )
            )
            fig_cmp.update_layout(
                barmode="group",
                yaxis=dict(range=[65, 108], ticksuffix="%", gridcolor="rgba(148,163,184,0.2)"),
                height=295,
                margin=dict(l=10, r=10, t=20, b=48),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=-0.26, x=0.14),
            )
            show_chart(fig_cmp, key="insight_cmp_bar")

    with cmp_r:
        st.markdown(
            render_insight_card(
                "Deteksi Dini (Semester 1)",
                "Mulai Akhir Sem 1",
                "Cocok untuk penyaringan awal saat nilai Semester 2 belum tersedia. Fokusnya mencegah mahasiswa terlambat tertolong.",
                "#60A5FA",
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            render_insight_card(
                "Evaluasi Lengkap (Sem 1 & 2)",
                "Paling Presisi",
                "Gunakan setelah nilai Semester 2 keluar untuk memvalidasi prioritas konseling, beasiswa, dan rencana remedial tahun berikutnya.",
                COLOR_ACCENT,
            ),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Insight Utama dari Data Mahasiswa</div>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="section-sub">{esc(hist["source_label"])} — '
        f'Dropout {fmt_pct_id(hist["dropout_pct"])}, Lulus {fmt_pct_id(hist["graduate_pct"])}, '
        f'Masih Aktif {fmt_pct_id(hist["enrolled_pct"])}.</p>',
        unsafe_allow_html=True,
    )

    h1, h2 = st.columns(2)
    with h1:
        with st.container(border=True):
            fin_df = pd.DataFrame([
                {"Faktor": "UKT Menunggak", "Dropout (%)": round(hist["ukt_unpaid_drop"] * 100, 1), "Grup": "Risiko"},
                {"Faktor": "UKT Lancar", "Dropout (%)": round(hist["ukt_paid_drop"] * 100, 1), "Grup": "Aman"},
                {"Faktor": "Ada Tunggakan (Debtor)", "Dropout (%)": round(hist["debtor_yes_drop"] * 100, 1), "Grup": "Risiko"},
                {"Faktor": "Tanpa Tunggakan", "Dropout (%)": round(hist["debtor_no_drop"] * 100, 1), "Grup": "Aman"},
                {"Faktor": "Non-Beasiswa", "Dropout (%)": round(hist["scholar_no_drop"] * 100, 1), "Grup": "Risiko"},
                {"Faktor": "Penerima Beasiswa", "Dropout (%)": round(hist["scholar_yes_drop"] * 100, 1), "Grup": "Aman"},
            ])
            fig_fin = px.bar(
                fin_df,
                x="Dropout (%)",
                y="Faktor",
                orientation="h",
                color="Grup",
                text="Dropout (%)",
                title="Tingkat Dropout Berdasarkan Kondisi Finansial",
                color_discrete_map={"Risiko": COLOR_HIGH, "Aman": COLOR_LOW},
            )
            fig_fin.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Tingkat Dropout: %{x:.1f}%<extra></extra>",
            )
            fig_fin.update_layout(
                height=295,
                xaxis=dict(range=[0, 108], ticksuffix="%", gridcolor="rgba(148,163,184,0.2)"),
                yaxis=dict(categoryorder="total ascending", title=""),
                margin=dict(l=10, r=24, t=42, b=34),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            show_chart(fig_fin, key="insight_fin_bar")

    with h2:
        with st.container(border=True):
            s1_df = pd.DataFrame(hist["s1_rate_bins"])
            fig_s1 = px.bar(
                s1_df,
                x="Rentang Lulus MK Sem 1",
                y="Dropout (%)",
                text="Dropout (%)",
                title="Tingkat Dropout Berdasarkan Kelulusan MK Sem 1",
                color="Dropout (%)",
                color_continuous_scale=[COLOR_LOW, COLOR_MED, COLOR_HIGH],
                custom_data=["Jumlah"],
            )
            fig_s1.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                hovertemplate="<b>Lulus MK Sem 1: %{x}</b><br>Tingkat Dropout: %{y:.1f}%<br>Jumlah: %{customdata[0]} mahasiswa<extra></extra>",
            )
            fig_s1.update_layout(
                height=295,
                yaxis=dict(range=[0, 108], ticksuffix="%", gridcolor="rgba(148,163,184,0.2)"),
                xaxis=dict(title="Persentase MK Lulus di Semester 1"),
                margin=dict(l=10, r=15, t=42, b=38),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
            )
            show_chart(fig_s1, key="insight_s1_bar")

    st.markdown('<div class="section-heading">Faktor Paling Berpengaruh Menurut Model</div>', unsafe_allow_html=True)
    fm_l, fm_r = cols_aligned([1.3, 0.7], gap="medium")
    with fm_l:
        with st.container(border=True):
            factor_mode = mode_selector(
                "Tampilkan faktor dari",
                ["Evaluasi Lengkap (Sem 1 & 2)", "Deteksi Dini (Sem 1)"],
                key="insight_factor_mode",
                default="Evaluasi Lengkap (Sem 1 & 2)",
            )
            chosen_m = model_full if factor_mode == "Evaluasi Lengkap (Sem 1 & 2)" else model_sem1
            gf = get_global_factors(chosen_m, metadata, top_n=5)
            show_chart(
                make_diverging_bar(
                    gf,
                    value_col="coef",
                    title="Pengaruh Relatif Fitur terhadap Risiko Dropout",
                    x_label="Kiri: Melindungi (Menurunkan Risiko)  |  Kanan: Menaikkan Risiko",
                    height=330,
                ),
                key="insight_global_bar",
            )
            st.caption(
                "Catatan: Indikator teknis khusus untuk kasus 0 MK diambil (Prodi 171) disembunyikan "
                "dari grafik ini agar tidak disalahartikan sebagai faktor pelindung umum."
            )

    with fm_r:
        ukt_ratio = hist["ukt_unpaid_drop"] / hist["ukt_paid_drop"] if hist["ukt_paid_drop"] else 0.0
        s1_low = hist["s1_rate_bins"][0]["Dropout (%)"]
        s1_high = hist["s1_rate_bins"][-1]["Dropout (%)"]
        st.markdown(
            render_insight_card(
                "Sinyal Finansial Paling Tajam",
                f"{ukt_ratio:.1f}x lebih tinggi".replace(".", ","),
                f"Mahasiswa dengan UKT menunggak mencatat dropout {fmt_pct_id(hist['ukt_unpaid_drop'])} dibanding {fmt_pct_id(hist['ukt_paid_drop'])} saat UKT lancar.",
                COLOR_HIGH,
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            render_insight_card(
                "Efek Proteksi Beasiswa",
                f"{fmt_pct_id(hist['scholar_yes_drop'])} vs {fmt_pct_id(hist['scholar_no_drop'])}",
                "Tingkat dropout penerima beasiswa jauh lebih rendah dibandingkan mahasiswa non-beasiswa.",
                COLOR_LOW,
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            render_insight_card(
                "Momentum Semester Pertama",
                f"{s1_low:.1f}% vs {s1_high:.1f}%".replace(".", ","),
                "Selisih dropout antara mahasiswa yang lulus <=30% MK di Sem 1 dibanding yang lulus >85% MK.",
                COLOR_MED,
            ),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Panduan Tindak Lanjut 3 Tingkat Risiko</div>', unsafe_allow_html=True)
    rt1, rt2, rt3 = st.columns(3)
    rt1.markdown(
        render_insight_card(
            "Risiko Rendah (< 30%)",
            "Pantau Rutin",
            "Performa akademik dan finansial relatif stabil. Cukup lakukan pemantauan berkala dan dorong keterlibatan kegiatan kampus.",
            COLOR_LOW,
        ),
        unsafe_allow_html=True,
    )
    rt2.markdown(
        render_insight_card(
            "Risiko Sedang (30% – 59%)",
            "Mentoring Preventif",
            "Mulai muncul sinyal peringatan awal. Lakukan cek perkembangan studi di tengah semester dan konfirmasi kesiapan biaya kuliah.",
            COLOR_MED,
        ),
        unsafe_allow_html=True,
    )
    rt3.markdown(
        render_insight_card(
            "Risiko Tinggi (>= 60%)",
            "Intervensi Segera",
            "Prioritas utama bimbingan dosen wali, evaluasi beban studi atau remedial, serta penawaran opsi cicilan/beasiswa.",
            COLOR_HIGH,
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    n1, n2 = st.columns(2)
    n1.markdown(
        render_insight_card(
            "Catatan Data: Prodi 171",
            f"{hist['zero_both_n']} mahasiswa",
            "Seluruh catatan dengan 0 MK diambil pada Semester 1 & 2 berasal dari Animation and Multimedia Design. "
            "Hasil prediksi untuk prodi ini wajib dikonfirmasi manual ke bagian akademik.",
            COLOR_ACCENT,
        ),
        unsafe_allow_html=True,
    )
    n2.markdown(
        render_insight_card(
            "Prinsip Penggunaan Bertanggung Jawab",
            "Pendukung Bimbingan",
            "Skor risiko dipakai semata-mata untuk mengarahkan konseling, remedial, dan bantuan finansial — "
            "bukan untuk sanksi, penilaian akhir, atau diskriminasi mahasiswa.",
            "#475569",
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    with st.expander("Lihat detail teknis model (opsional untuk tim data / evaluasi)"):
        st.caption(
            f"Algoritma: Logistic Regression (L2, C=0.5) · "
            f"Jumlah fitur (feature_names_in_): Sem 1 & 2 = {len(expected_full_cols)}, Sem 1 = {len(expected_sem1_cols)} · "
            f"scikit-learn tercatat: {metadata.get('sklearn_version', '-')} · "
            "Semua metrik dihitung pada data uji terpisah."
        )
        tech_df = pd.DataFrame([
            {
                "Model": "Evaluasi Lengkap (Sem 1 & 2)",
                "5-Fold CV AUC": f"{mf['cv_auc_mean']:.4f} ± {mf['cv_auc_std']:.4f}",
                "Test AUC": mf["test_auc"],
                "PR-AUC": mf["test_pr_auc"],
                "Accuracy": mf["test_acc"],
                "Precision": mf["test_prec"],
                "Recall": mf["test_rec"],
                "F1": mf["test_f1"],
                "Brier Score": mf["test_brier"],
                "Recall @30%": mf["recall_at_30pct"],
                "Precision @30%": mf["precision_at_30pct"],
            },
            {
                "Model": "Deteksi Dini (Sem 1 Saja)",
                "5-Fold CV AUC": f"{ms['cv_auc_mean']:.4f} ± {ms['cv_auc_std']:.4f}",
                "Test AUC": ms["test_auc"],
                "PR-AUC": ms["test_pr_auc"],
                "Accuracy": ms["test_acc"],
                "Precision": ms["test_prec"],
                "Recall": ms["test_rec"],
                "F1": ms["test_f1"],
                "Brier Score": ms["test_brier"],
                "Recall @30%": ms["recall_at_30pct"],
                "Precision @30%": ms["precision_at_30pct"],
            },
        ])
        show_df(tech_df)
        cm1, cm2 = st.columns(2)
        with cm1:
            show_chart(
                make_confusion_heatmap(mf["confusion_matrix"], "Confusion Matrix — Sem 1 & 2 (Ambang 50%)"),
                key="tech_cm_full",
            )
        with cm2:
            show_chart(
                make_confusion_heatmap(ms["confusion_matrix"], "Confusion Matrix — Sem 1 (Ambang 50%)"),
                key="tech_cm_sem1",
            )
