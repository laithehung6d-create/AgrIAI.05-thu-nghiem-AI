from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import unicodedata
import tempfile
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import PurePosixPath
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from PIL import Image

# -----------------------------------------------------------------------------
# AGRIAI – phiên bản nâng cấp
# Giữ nguyên cơ sở dữ liệu observations và thư mục uploads của bản cũ.
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "agriai_demo.sqlite3"
UPLOAD_DIR = APP_DIR / "uploads"
WEIGHTS_DIR = APP_DIR / "weights"
ROBOFLOW_MODEL_ID = "aphids-svqjl/1"  # mô hình aphid công khai của Jrichi99 trên Roboflow Universe
ROBOFLOW_API_URL = "https://serverless.roboflow.com"
UPLOAD_DIR.mkdir(exist_ok=True)
WEIGHTS_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="AgriAI | Nghiên cứu chế phẩm sinh học",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

REQUIRED_COLUMNS = [
    "record_id", "plant", "formula", "ratio", "group_type", "replicate",
    "time_hours", "aphids_alive", "aphids_dead",
    "leaf_damage_before_pct", "leaf_damage_after_pct",
    "pre_image", "post_image", "note", "source",
]

# CSS chỉ làm đẹp giao diện; không thay đổi phép tính hoặc kết quả nghiên cứu.
CUSTOM_CSS = """
<style>
:root { color-scheme: light; }
[data-testid="stAppViewContainer"] { background: #f5f8f5; color: #243b2a; }
[data-testid="stAppViewContainer"] h1, [data-testid="stAppViewContainer"] h2, [data-testid="stAppViewContainer"] h3, [data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] label { color: #243b2a; }
[data-testid="stHeader"] { background: rgba(245,248,245,.88); }
[data-testid="stAppViewContainer"] input, [data-testid="stAppViewContainer"] textarea { background: #ffffff; color: #243b2a; }
[data-testid="stSidebar"] { background: #edf4ee; border-right: 1px solid #dce8dd; }
[data-testid="stSidebar"] * { color: #243b2a; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }
.hero { background: linear-gradient(115deg,#174d2d 0%,#2c8050 60%,#6b9c59 100%); padding: 1.35rem 1.6rem; border-radius: 18px; color: white; margin-bottom: 1.1rem; box-shadow: 0 8px 24px rgba(27,83,48,.12); }
.hero h1 { color: white !important; margin: 0 0 .25rem 0; font-size: 2rem; }
.hero p { color: #e7f4e8; margin: 0; font-size: .96rem; }
.section-note { color: #607267; font-size: .88rem; margin-top: -.35rem; }
div[data-testid="stMetric"] { background: white; border: 1px solid #e1eae2; padding: 15px 16px; border-radius: 14px; box-shadow: 0 2px 8px rgba(25,60,35,.035); }
div[data-testid="stMetricLabel"] p { color: #5e7163; }
div[data-testid="stMetricValue"] { color: #205d36; }
.stButton button, .stDownloadButton button { border-radius: 10px; min-height: 2.55rem; font-weight: 600; }
.stButton button[kind="primary"] { background: #287746; border-color: #287746; }
div[data-testid="stForm"] { background: white; padding: 1rem 1.1rem; border: 1px solid #e1eae2; border-radius: 14px; }
div[data-testid="stDataFrame"] { border: 1px solid #e1eae2; border-radius: 12px; overflow: hidden; }
hr { border-color: #e0e9e1; }
.small-muted { color: #687b6d; font-size: .82rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@contextmanager
def db_connect():
    """Mở kết nối SQLite và luôn đóng sau mỗi thao tác."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Tạo bảng nếu chưa có; tuyệt đối không xóa bảng observations cũ."""
    with db_connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                record_id TEXT PRIMARY KEY,
                plant TEXT NOT NULL,
                formula TEXT NOT NULL,
                ratio TEXT NOT NULL,
                group_type TEXT NOT NULL,
                replicate INTEGER NOT NULL,
                time_hours INTEGER NOT NULL,
                aphids_alive INTEGER NOT NULL,
                aphids_dead INTEGER NOT NULL,
                leaf_damage_before_pct REAL NOT NULL,
                leaf_damage_after_pct REAL NOT NULL,
                pre_image TEXT,
                post_image TEXT,
                note TEXT,
                source TEXT NOT NULL DEFAULT 'user'
            )
            """
        )
        # Bảng mới để lưu kết quả phân tích ảnh. Không tác động dữ liệu observations cũ.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS photo_analyses (
                analysis_id TEXT PRIMARY KEY,
                plant TEXT NOT NULL,
                formula TEXT NOT NULL,
                ratio TEXT NOT NULL,
                group_type TEXT NOT NULL,
                replicate INTEGER NOT NULL,
                time_hours INTEGER NOT NULL,
                image_stage TEXT NOT NULL,
                analysis_type TEXT NOT NULL,
                image_path TEXT,
                detected_count INTEGER,
                damage_pct REAL,
                confidence REAL,
                model_file TEXT,
                note TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        # ------------------------------------------------------------------
        # PHASE 1-2: experiment registry, treatment/control groups, timepoints,
        # and image records. These are NEW additive tables. We do not rename,
        # drop, clear, or rewrite the legacy observations/photo_analyses tables.
        # ------------------------------------------------------------------
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                experiment_code TEXT NOT NULL UNIQUE,
                experiment_name TEXT NOT NULL,
                crop TEXT NOT NULL,
                aphid_species TEXT NOT NULL DEFAULT 'Chưa xác nhận',
                start_date TEXT NOT NULL,
                location TEXT,
                time_unit TEXT NOT NULL DEFAULT 'ngày',
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'Đang thực hiện',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_groups (
                group_id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                group_code TEXT NOT NULL,
                group_name TEXT NOT NULL,
                group_type TEXT NOT NULL,
                formula TEXT,
                ratio TEXT,
                batch_code TEXT,
                planned_replicates INTEGER NOT NULL DEFAULT 3,
                application_rate TEXT,
                application_method TEXT,
                application_interval TEXT,
                notes TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(experiment_id, group_code),
                FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id) ON DELETE RESTRICT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_timepoints (
                timepoint_id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                timepoint_code TEXT NOT NULL,
                timepoint_label TEXT NOT NULL,
                time_value REAL NOT NULL,
                time_unit TEXT NOT NULL,
                sort_order INTEGER NOT NULL,
                UNIQUE(experiment_id, timepoint_code),
                UNIQUE(experiment_id, time_value, time_unit),
                FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id) ON DELETE RESTRICT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_photos (
                photo_id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                group_id TEXT NOT NULL,
                timepoint_id TEXT NOT NULL,
                replicate_no INTEGER NOT NULL,
                plant_code TEXT NOT NULL,
                leaf_code TEXT NOT NULL,
                capture_date TEXT NOT NULL,
                capture_time TEXT,
                image_purpose TEXT NOT NULL,
                camera_view TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                image_width INTEGER,
                image_height INTEGER,
                ai_aphid_count INTEGER,
                manual_aphid_count INTEGER,
                ai_confidence REAL,
                ai_model TEXT,
                analysis_status TEXT NOT NULL DEFAULT 'Chưa phân tích',
                notes TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(experiment_id, file_sha256),
                FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id) ON DELETE RESTRICT,
                FOREIGN KEY(group_id) REFERENCES experiment_groups(group_id) ON DELETE RESTRICT,
                FOREIGN KEY(timepoint_id) REFERENCES experiment_timepoints(timepoint_id) ON DELETE RESTRICT
            )
            """
        )
        # Bổ sung cột kết quả AI cho ảnh gắn với hồ sơ thí nghiệm.
        # Migration chỉ thêm cột, không xóa hay ghi đè dữ liệu cũ.
        existing_exp_photo_columns = {row[1] for row in conn.execute("PRAGMA table_info(experiment_photos)").fetchall()}
        if "annotated_image_path" not in existing_exp_photo_columns:
            conn.execute("ALTER TABLE experiment_photos ADD COLUMN annotated_image_path TEXT")
        if "ai_note" not in existing_exp_photo_columns:
            conn.execute("ALTER TABLE experiment_photos ADD COLUMN ai_note TEXT")

        # Cột mới lưu ảnh đã khoanh vùng cho bảng AI độc lập; migration an toàn.
        existing_photo_columns = {row[1] for row in conn.execute("PRAGMA table_info(photo_analyses)").fetchall()}
        if "annotated_image_path" not in existing_photo_columns:
            conn.execute("ALTER TABLE photo_analyses ADD COLUMN annotated_image_path TEXT")
        # Decision-support thresholds: intentionally NULL until the researcher sets locally valid thresholds.
        existing_experiment_columns = {row[1] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()}
        for column_name, column_type in [
            ("yellow_threshold_per_leaf", "REAL"),
            ("red_threshold_per_leaf", "REAL"),
            ("threshold_reference", "TEXT"),
            ("threshold_notes", "TEXT"),
        ]:
            if column_name not in existing_experiment_columns:
                conn.execute(f"ALTER TABLE experiments ADD COLUMN {column_name} {column_type}")

        existing_exp_photo_columns = {row[1] for row in conn.execute("PRAGMA table_info(experiment_photos)").fetchall()}
        if "ai_count_approved" not in existing_exp_photo_columns:
            conn.execute("ALTER TABLE experiment_photos ADD COLUMN ai_count_approved INTEGER NOT NULL DEFAULT 0")

        existing_group_columns = {row[1] for row in conn.execute("PRAGMA table_info(experiment_groups)").fetchall()}
        for column_name in ("application_rate", "application_method", "application_interval"):
            if column_name not in existing_group_columns:
                conn.execute(f"ALTER TABLE experiment_groups ADD COLUMN {column_name} TEXT")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_obs_time_formula ON observations(time_hours, formula)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_photo_formula ON photo_analyses(formula, time_hours)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_group ON experiment_groups(experiment_id, group_code)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_time ON experiment_timepoints(experiment_id, sort_order)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_photos_scope ON experiment_photos(experiment_id, group_id, timepoint_id)")




def display_text(value: object, fallback: str = "Chưa ghi") -> str:
    """Render nullable values without exposing the literal string 'nan'."""
    if value is None or pd.isna(value):
        return fallback
    cleaned = str(value).strip()
    return cleaned if cleaned else fallback


def parse_optional_aphid_count(value: object) -> Optional[int]:
    """Blank means fall back to AI; zero is a valid manual count."""
    cleaned = "" if value is None else str(value).strip()
    if not cleaned:
        return None
    try:
        count = int(cleaned)
    except (TypeError, ValueError):
        raise ValueError("Số rệp thủ công phải là số nguyên không âm hoặc để trống.")
    if count < 0:
        raise ValueError("Số rệp thủ công không được âm.")
    if count > 2**63 - 1:
        raise ValueError("Số rệp vượt giới hạn lưu trữ. Hãy kiểm tra lại số nhập.")
    return count


def normalize_group_type(value: object) -> str:
    """Chuẩn hóa cả dữ liệu cũ không dấu và dữ liệu mới có dấu."""
    raw = str(value or "").strip().lower().replace("đ", "d")
    normalized = "".join(
        ch for ch in unicodedata.normalize("NFD", raw)
        if unicodedata.category(ch) != "Mn"
    )
    if normalized in {"doi chung", "control", "blank", "khong xu ly"}:
        return "Đối chứng"
    return "Xử lý"


def read_data() -> pd.DataFrame:
    with db_connect() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM observations ORDER BY time_hours, formula, replicate", conn
        )
    return df if not df.empty else pd.DataFrame(columns=REQUIRED_COLUMNS)




def save_uploaded_file(uploaded_file, prefix: str) -> Optional[str]:
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        suffix = ".jpg"
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}{suffix}"
    target = UPLOAD_DIR / filename
    target.write_bytes(uploaded_file.getvalue())
    return str(target.relative_to(APP_DIR))


def resolve_saved_path(relative_path: Optional[str]) -> Optional[Path]:
    if relative_path is None or pd.isna(relative_path):
        return None
    relative_path = str(relative_path).strip()
    if not relative_path:
        return None
    candidate = (APP_DIR / relative_path).resolve()
    try:
        candidate.relative_to(APP_DIR.resolve())
    except ValueError:
        return None
    return candidate if candidate.exists() and candidate.is_file() else None






def read_experiments() -> pd.DataFrame:
    with db_connect() as conn:
        return pd.read_sql_query(
            "SELECT * FROM experiments ORDER BY created_at DESC", conn
        )


def read_experiment_groups(experiment_id: Optional[str] = None) -> pd.DataFrame:
    query = "SELECT * FROM experiment_groups"
    params = ()
    if experiment_id:
        query += " WHERE experiment_id = ?"
        params = (experiment_id,)
    query += " ORDER BY CASE WHEN group_type = 'Đối chứng' THEN 0 ELSE 1 END, group_code"
    with db_connect() as conn:
        return pd.read_sql_query(query, conn, params=params)


def read_experiment_timepoints(experiment_id: Optional[str] = None) -> pd.DataFrame:
    query = "SELECT * FROM experiment_timepoints"
    params = ()
    if experiment_id:
        query += " WHERE experiment_id = ?"
        params = (experiment_id,)
    query += " ORDER BY sort_order"
    with db_connect() as conn:
        return pd.read_sql_query(query, conn, params=params)


def read_experiment_photos(experiment_id: Optional[str] = None) -> pd.DataFrame:
    query = """
        SELECT p.*, e.experiment_code, e.experiment_name, e.crop,
               e.aphid_species, g.group_code, g.group_name, g.group_type,
               g.formula, g.ratio, tp.timepoint_code, tp.timepoint_label,
               tp.time_value, tp.time_unit
        FROM experiment_photos p
        JOIN experiments e ON e.experiment_id = p.experiment_id
        JOIN experiment_groups g ON g.group_id = p.group_id
        JOIN experiment_timepoints tp ON tp.timepoint_id = p.timepoint_id
    """
    params = ()
    if experiment_id:
        query += " WHERE p.experiment_id = ?"
        params = (experiment_id,)
    query += " ORDER BY e.experiment_code, g.group_code, tp.sort_order, p.replicate_no, p.plant_code, p.leaf_code"
    with db_connect() as conn:
        return pd.read_sql_query(query, conn, params=params)


def create_experiment(
    *, experiment_code: str, experiment_name: str, crop: str,
    aphid_species: str, start_date: str, location: str,
    time_unit: str, followup_values: list[float],
    planned_replicates: int, notes: str,
) -> str:
    """Create an experiment, T0, user-defined follow-up timepoints and a default control group."""
    experiment_id = uuid.uuid4().hex
    created_at = datetime.now().isoformat(timespec="seconds")
    code = experiment_code.strip().upper()
    with db_connect() as conn:
        conn.execute(
            """INSERT INTO experiments
               (experiment_id, experiment_code, experiment_name, crop, aphid_species,
                start_date, location, time_unit, notes, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Đang thực hiện', ?)""",
            (experiment_id, code, experiment_name.strip(), crop.strip(), aphid_species,
             start_date, location.strip(), time_unit, notes.strip(), created_at),
        )
        conn.execute(
            """INSERT INTO experiment_groups
               (group_id, experiment_id, group_code, group_name, group_type, formula,
                ratio, batch_code, planned_replicates, notes, created_at)
               VALUES (?, ?, 'CTRL', 'Đối chứng không xử lý', 'Đối chứng',
                       'Không xử lý', 'Không áp dụng', '', ?,
                       'Nhóm đối chứng mặc định; theo dõi tại cùng các mốc với nhóm xử lý.', ?)""",
            (uuid.uuid4().hex, experiment_id, int(planned_replicates), created_at),
        )
        timepoints = [("T0", "Trước xử lý (mốc ban đầu)", 0.0, 0)]
        for idx, value in enumerate(followup_values, start=1):
            unit_label = "giờ" if time_unit == "giờ" else "ngày"
            display_value = int(value) if float(value).is_integer() else value
            timepoints.append((f"T{idx}", f"Sau {display_value} {unit_label}", float(value), idx))
        for code_tp, label, value, order in timepoints:
            conn.execute(
                """INSERT INTO experiment_timepoints
                   (timepoint_id, experiment_id, timepoint_code, timepoint_label,
                    time_value, time_unit, sort_order)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (uuid.uuid4().hex, experiment_id, code_tp, label, value, time_unit, order),
            )
    return experiment_id


def create_experiment_group(
    *, experiment_id: str, group_code: str, group_name: str,
    group_type: str, formula: str, ratio: str,
    batch_code: str, planned_replicates: int, notes: str,
    application_rate: str = "", application_method: str = "", application_interval: str = "",
) -> None:
    with db_connect() as conn:
        conn.execute(
            """INSERT INTO experiment_groups
               (group_id, experiment_id, group_code, group_name, group_type,
                formula, ratio, batch_code, planned_replicates,
                application_rate, application_method, application_interval, notes, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (uuid.uuid4().hex, experiment_id, group_code.strip().upper(),
             group_name.strip(), group_type, formula.strip(), ratio.strip(),
             batch_code.strip(), int(planned_replicates), application_rate.strip(),
             application_method.strip(), application_interval.strip(), notes.strip(),
             datetime.now().isoformat(timespec="seconds")),
        )


def render_group_form(selected_exp: str) -> None:
    existing_groups_for_exp = read_experiment_groups(selected_exp)
    ctrl_rows_for_exp = existing_groups_for_exp[existing_groups_for_exp["group_type"] == "Đối chứng"] if not existing_groups_for_exp.empty else pd.DataFrame()
    default_group_reps = int(ctrl_rows_for_exp.iloc[0]["planned_replicates"]) if not ctrl_rows_for_exp.empty else 3
    with st.form(f"add_group_{selected_exp}", clear_on_submit=True):
        st.markdown("**Thêm nhóm xử lý mới**")
        g1, g2 = st.columns(2)
        with g1:
            group_code = st.text_input("Mã nhóm", value="CT-A", help="Ví dụ: CT-A, CT-B. Nhóm CTRL đã được tạo sẵn.")
            group_name = st.text_input("Tên nhóm", value="Công thức A")
            group_type = st.selectbox("Loại nhóm", ["Xử lý", "Đối chứng"])
            formula = st.text_input("Mã công thức theo đề cương", value="CT-A")
        with g2:
            ratio = st.text_input("Mô tả tỷ lệ / phiên bản công thức", value="Chờ xác nhận theo đề cương")
            batch_code = st.text_input("Mã lô chế phẩm (nếu có)", value="")
            planned_reps = st.number_input("Số lần lặp dự kiến", min_value=1, max_value=100, value=default_group_reps)
            application_rate = st.text_input("Liều/nồng độ đã thử nghiệm", value="", help="Ghi đúng liều hoặc nồng độ đã dùng trong thí nghiệm; không điền ước lượng.")
            application_method = st.text_input("Cách áp dụng", value="", help="Ghi đúng cách xử lý đã thực hiện theo đề cương.")
            application_interval = st.text_input("Lịch/lần áp dụng", value="", help="Ghi số lần và khoảng cách áp dụng đúng theo thiết kế thí nghiệm.")
        group_notes = st.text_input("Ghi chú nhóm", value="")
        group_submitted = st.form_submit_button("Thêm nhóm", type="primary", use_container_width=True)
    if group_submitted:
        try:
            if not group_code.strip() or not group_name.strip():
                raise ValueError("Cần nhập mã nhóm và tên nhóm.")
            if group_code.strip().upper() == "CTRL":
                raise ValueError("Mã CTRL đã dành cho nhóm đối chứng mặc định.")
            create_experiment_group(
                experiment_id=selected_exp, group_code=group_code,
                group_name=group_name, group_type=group_type,
                formula=formula, ratio=ratio, batch_code=batch_code,
                planned_replicates=int(planned_reps), notes=group_notes,
                application_rate=application_rate, application_method=application_method,
                application_interval=application_interval,
            )
            st.success(f"Đã thêm nhóm {group_code.upper()}.")
            st.rerun()
        except sqlite3.IntegrityError:
            st.error("Mã nhóm này đã tồn tại trong thí nghiệm. Hãy nhập mã khác.")
        except Exception as exc:
            st.error(f"Không thêm được nhóm: {exc}")


def update_experiment_thresholds(
    experiment_id: str, yellow_threshold: float, red_threshold: float,
    reference: str, notes: str,
) -> None:
    """Save researcher-defined action thresholds; never invent universal thresholds."""
    yellow = float(yellow_threshold)
    red = float(red_threshold)
    if yellow <= 0 or red <= yellow:
        raise ValueError("Ngưỡng vàng phải lớn hơn 0 và ngưỡng đỏ phải lớn hơn ngưỡng vàng.")
    with db_connect() as conn:
        cursor = conn.execute(
            """UPDATE experiments
               SET yellow_threshold_per_leaf = ?, red_threshold_per_leaf = ?,
                   threshold_reference = ?, threshold_notes = ?
               WHERE experiment_id = ?""",
            (yellow, red, reference.strip(), notes.strip(), experiment_id),
        )
        if cursor.rowcount == 0:
            raise ValueError("Không tìm thấy thí nghiệm cần cấu hình ngưỡng.")


def delete_experiment(experiment_id: str) -> None:
    """Delete one experiment and its dependent records/files after explicit UI confirmation."""
    with db_connect() as conn:
        exp = conn.execute(
            "SELECT experiment_id FROM experiments WHERE experiment_id = ?", (experiment_id,)
        ).fetchone()
        if exp is None:
            raise ValueError("Không tìm thấy thí nghiệm cần xóa.")
        photo_paths = conn.execute(
            "SELECT image_path, annotated_image_path FROM experiment_photos WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchall()
        conn.execute("DELETE FROM experiment_photos WHERE experiment_id = ?", (experiment_id,))
        conn.execute("DELETE FROM experiment_groups WHERE experiment_id = ?", (experiment_id,))
        conn.execute("DELETE FROM experiment_timepoints WHERE experiment_id = ?", (experiment_id,))
        conn.execute("DELETE FROM experiments WHERE experiment_id = ?", (experiment_id,))
    for row in photo_paths:
        _delete_file_if_unreferenced(row["image_path"])
        _delete_file_if_unreferenced(row["annotated_image_path"])


def delete_all_experiments() -> int:
    """Delete all current experiment records and only files no longer referenced."""
    with db_connect() as conn:
        ids = [str(row[0]) for row in conn.execute("SELECT experiment_id FROM experiments").fetchall()]
    for experiment_id in ids:
        delete_experiment(experiment_id)
    return len(ids)


def delete_observation(record_id: str) -> None:
    """Delete one legacy observation and its image files only when no other row references them."""
    with db_connect() as conn:
        row = conn.execute(
            "SELECT pre_image, post_image FROM observations WHERE record_id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise ValueError("Không tìm thấy bản ghi số liệu cũ.")
        conn.execute("DELETE FROM observations WHERE record_id = ?", (record_id,))
    _delete_file_if_unreferenced(row["pre_image"])
    _delete_file_if_unreferenced(row["post_image"])


def delete_all_legacy_photo_analyses() -> int:
    """Delete archived standalone AI analyses; experiment photo records are not affected."""
    with db_connect() as conn:
        rows = conn.execute("SELECT image_path, annotated_image_path FROM photo_analyses").fetchall()
        count = conn.execute("SELECT COUNT(*) FROM photo_analyses").fetchone()[0]
        conn.execute("DELETE FROM photo_analyses")
    for row in rows:
        _delete_file_if_unreferenced(row["image_path"])
        _delete_file_if_unreferenced(row["annotated_image_path"])
    return int(count)


def delete_all_legacy_observations() -> int:
    """Delete legacy observation rows and their no-longer-referenced images."""
    with db_connect() as conn:
        rows = conn.execute("SELECT pre_image, post_image FROM observations").fetchall()
        count = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        conn.execute("DELETE FROM observations")
    for row in rows:
        _delete_file_if_unreferenced(row["pre_image"])
        _delete_file_if_unreferenced(row["post_image"])
    return int(count)


def add_count_source_columns(photos: pd.DataFrame) -> pd.DataFrame:
    """Manual count overrides AI; if blank, use the AI result on the same photo record."""
    result = photos.copy()
    if result.empty:
        result["count_used"] = pd.Series(dtype="float64")
        result["count_source_used"] = pd.Series(dtype="object")
        return result
    manual_raw = result["manual_aphid_count"] if "manual_aphid_count" in result else pd.Series(pd.NA, index=result.index)
    ai_raw = result["ai_aphid_count"] if "ai_aphid_count" in result else pd.Series(pd.NA, index=result.index)
    manual = pd.to_numeric(manual_raw, errors="coerce")
    ai = pd.to_numeric(ai_raw, errors="coerce")
    use_manual = manual.notna()
    use_ai = (~use_manual) & ai.notna()
    result["count_used"] = pd.NA
    result.loc[use_manual, "count_used"] = manual[use_manual]
    result.loc[use_ai, "count_used"] = ai[use_ai]
    result["count_source_used"] = "Chưa có số đếm"
    result.loc[use_manual, "count_source_used"] = "Đếm thủ công"
    result.loc[use_ai, "count_source_used"] = "AI (dùng khi không có số thủ công)"
    result["count_used"] = pd.to_numeric(result["count_used"], errors="coerce")
    return result


def sample_count_table(photos: pd.DataFrame, group_id: str, timepoint_id: str) -> pd.DataFrame:
    """Collapse multiple photos of one leaf into one sampling unit to avoid pseudo-replication."""
    data = add_count_source_columns(photos)
    subset = data[
        (data["group_id"].astype(str) == str(group_id))
        & (data["timepoint_id"].astype(str) == str(timepoint_id))
    ].copy()
    usable = subset.dropna(subset=["count_used"]).copy()
    if usable.empty:
        return pd.DataFrame(columns=["replicate_no", "plant_code", "leaf_code", "count_used", "source_used", "image_n"])
    keys = ["replicate_no", "plant_code", "leaf_code"]
    usable["replicate_no"] = usable["replicate_no"].astype(str)
    usable["plant_code"] = usable["plant_code"].astype(str)
    usable["leaf_code"] = usable["leaf_code"].astype(str)
    sample_rows = []
    for key_values, sample in usable.groupby(keys, dropna=False, sort=False):
        manual_rows = sample[sample["count_source_used"] == "Đếm thủ công"]
        if not manual_rows.empty:
            chosen = pd.to_numeric(manual_rows["count_used"], errors="coerce").dropna()
            source = "Đếm thủ công"
        else:
            ai_rows = sample[sample["count_source_used"] == "AI (dùng khi không có số thủ công)"]
            chosen = pd.to_numeric(ai_rows["count_used"], errors="coerce").dropna()
            source = "AI"
        if chosen.empty:
            continue
        sample_rows.append({
            "replicate_no": key_values[0], "plant_code": key_values[1], "leaf_code": key_values[2],
            "count_used": float(chosen.mean()), "source_used": source,
            "image_n": int(len(sample)), "manual_n": int(len(manual_rows)),
            "ai_n": int((sample["count_source_used"] == "AI (dùng khi không có số thủ công)").sum()),
        })
    return pd.DataFrame(sample_rows, columns=["replicate_no", "plant_code", "leaf_code", "count_used", "source_used", "image_n", "manual_n", "ai_n"])


def group_timepoint_summary(photos: pd.DataFrame, group_id: str, timepoint_id: str) -> dict:
    """Summarize counts by leaf sampling unit, not by raw image count."""
    samples = sample_count_table(photos, group_id, timepoint_id)
    counts = pd.to_numeric(samples["count_used"], errors="coerce").dropna() if not samples.empty else pd.Series(dtype=float)
    return {
        "mean": float(counts.mean()) if len(counts) else None,
        "sd": float(counts.std(ddof=1)) if len(counts) > 1 else None,
        "n": int(len(counts)),
        "replicates": int(samples["replicate_no"].nunique()) if not samples.empty else 0,
        "manual_n": int((samples["source_used"] == "Đếm thủ công").sum()) if not samples.empty else 0,
        "ai_n": int((samples["source_used"] == "AI").sum()) if not samples.empty else 0,
        "total_photos": int(samples["image_n"].sum()) if not samples.empty else 0,
    }


def classify_aphid_pressure(mean_count: Optional[float], yellow_threshold: Optional[float], red_threshold: Optional[float]) -> str:
    if mean_count is None or pd.isna(mean_count):
        return "Chưa đủ dữ liệu"
    if yellow_threshold is None or red_threshold is None or pd.isna(yellow_threshold) or pd.isna(red_threshold):
        return "Chưa thiết lập ngưỡng"
    if float(yellow_threshold) <= 0 or float(red_threshold) <= float(yellow_threshold):
        return "Ngưỡng chưa hợp lệ"
    if mean_count < float(yellow_threshold):
        return "Xanh – dưới ngưỡng cảnh báo"
    if mean_count < float(red_threshold):
        return "Vàng – cần theo dõi sát"
    return "Đỏ – đạt/vượt ngưỡng hành động"


def henderson_tilton_reduction(t_t0: Optional[float], t_now: Optional[float],
                               c_t0: Optional[float], c_now: Optional[float]) -> Optional[float]:
    """Relative reduction in aphid presence vs untreated control, not mortality."""
    values = [t_t0, t_now, c_t0, c_now]
    if any(v is None or pd.isna(v) for v in values):
        return None
    t0, tn, c0, cn = [float(v) for v in values]
    # Do not inject pseudo-counts: zero baselines/control means make this ratio undefined.
    if t0 <= 0 or c0 <= 0 or cn <= 0:
        return None
    return (1.0 - (tn / t0) * (c0 / cn)) * 100.0


def save_experiment_photo_file(uploaded_file, experiment_code: str, group_code: str,
                               timepoint_code: str, payload: bytes) -> str:
    """Save image below uploads/experiments using sanitized folder names."""
    def safe_part(value: str) -> str:
        value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip())
        return value.strip("_")[:48] or "item"

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Chỉ chấp nhận JPG, JPEG, PNG hoặc WEBP.")
    folder = UPLOAD_DIR / "experiments" / safe_part(experiment_code) / safe_part(group_code) / safe_part(timepoint_code)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{uuid.uuid4().hex[:12]}{suffix}"
    target.write_bytes(payload)
    return str(target.relative_to(APP_DIR))


def experiment_photo_hash_exists(experiment_id: str, file_sha256: str) -> bool:
    with db_connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM experiment_photos WHERE experiment_id = ? AND file_sha256 = ? LIMIT 1",
            (experiment_id, file_sha256),
        ).fetchone()
    return row is not None


def add_experiment_photo(values: dict) -> None:
    columns = [
        "photo_id", "experiment_id", "group_id", "timepoint_id", "replicate_no",
        "plant_code", "leaf_code", "capture_date", "capture_time", "image_purpose",
        "camera_view", "original_filename", "image_path", "file_sha256", "image_width",
        "image_height", "ai_aphid_count", "manual_aphid_count", "ai_confidence",
        "ai_model", "analysis_status", "notes", "created_at",
        "annotated_image_path", "ai_note", "ai_count_approved",
    ]
    with db_connect() as conn:
        conn.execute(
            f"INSERT INTO experiment_photos ({','.join(columns)}) VALUES ({','.join(['?'] * len(columns))})",
            tuple(values.get(column) for column in columns),
        )


def update_experiment_photo(photo_id: str, values: dict) -> None:
    """Update only editable/AI fields for one experiment photo record."""
    allowed = {
        "group_id", "timepoint_id", "replicate_no", "plant_code", "leaf_code", "capture_date", "capture_time",
        "image_purpose", "camera_view", "manual_aphid_count",
        "notes", "ai_aphid_count", "ai_confidence", "ai_model",
        "analysis_status", "annotated_image_path", "ai_note", "ai_count_approved",
    }
    updates = {key: value for key, value in values.items() if key in allowed}
    if not updates:
        return
    with db_connect() as conn:
        current = conn.execute("SELECT experiment_id FROM experiment_photos WHERE photo_id = ?", (photo_id,)).fetchone()
        if current is None:
            raise ValueError("Không tìm thấy ảnh cần cập nhật.")
        experiment_id = current["experiment_id"]
        if "group_id" in updates:
            valid = conn.execute("SELECT 1 FROM experiment_groups WHERE group_id = ? AND experiment_id = ?", (updates["group_id"], experiment_id)).fetchone()
            if valid is None:
                raise ValueError("Nhóm được chọn không thuộc thí nghiệm của ảnh.")
        if "timepoint_id" in updates:
            valid = conn.execute("SELECT 1 FROM experiment_timepoints WHERE timepoint_id = ? AND experiment_id = ?", (updates["timepoint_id"], experiment_id)).fetchone()
            if valid is None:
                raise ValueError("Mốc thời gian được chọn không thuộc thí nghiệm của ảnh.")
        assignments = ", ".join(f"{key} = ?" for key in updates)
        cursor = conn.execute(
            f"UPDATE experiment_photos SET {assignments} WHERE photo_id = ?",
            tuple(updates.values()) + (photo_id,),
        )
        if cursor.rowcount == 0:
            raise ValueError("Không tìm thấy ảnh cần cập nhật.")


def _delete_file_if_unreferenced(relative_path: Optional[str]) -> None:
    """Delete a managed upload only when no remaining DB record references it."""
    if not relative_path:
        return
    with db_connect() as conn:
        checks = [
            ("experiment_photos", "image_path", relative_path),
            ("experiment_photos", "annotated_image_path", relative_path),
            ("photo_analyses", "image_path", relative_path),
            ("photo_analyses", "annotated_image_path", relative_path),
            ("observations", "pre_image", relative_path),
            ("observations", "post_image", relative_path),
        ]
        for table, column, value in checks:
            found = conn.execute(
                f"SELECT 1 FROM {table} WHERE {column} = ? LIMIT 1", (value,)
            ).fetchone()
            if found:
                return
    path = resolve_saved_path(relative_path)
    if path and (UPLOAD_DIR.resolve() in path.resolve().parents):
        path.unlink(missing_ok=True)


def delete_experiment_photo(photo_id: str) -> None:
    with db_connect() as conn:
        row = conn.execute(
            "SELECT image_path, annotated_image_path FROM experiment_photos WHERE photo_id = ?",
            (photo_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Không tìm thấy ảnh cần xóa.")
        conn.execute("DELETE FROM experiment_photos WHERE photo_id = ?", (photo_id,))
    _delete_file_if_unreferenced(row["image_path"])
    _delete_file_if_unreferenced(row["annotated_image_path"])






def photo_path_exists(relative_path: Optional[str]) -> Optional[Path]:
    return resolve_saved_path(relative_path)


def clear_demo_data() -> None:
    with db_connect() as conn:
        conn.execute("DELETE FROM observations WHERE source='demo'")


def get_roboflow_api_key() -> Optional[str]:
    """Đọc khóa từ Streamlit Secrets hoặc biến môi trường; không ghi khóa vào mã nguồn."""
    key = None
    try:
        key = st.secrets.get("ROBOFLOW_API_KEY")
    except Exception:
        key = None
    key = key or os.environ.get("ROBOFLOW_API_KEY")
    return str(key).strip() if key else None


@st.cache_resource(show_spinner=False)
def load_roboflow_client(api_key: str, confidence_threshold: float):
    from inference_sdk import InferenceHTTPClient, InferenceConfiguration
    client = InferenceHTTPClient(
        api_url=ROBOFLOW_API_URL,
        api_key=api_key,
    )
    # Gửi ngưỡng tin cậy tới cả máy chủ Roboflow, không chỉ lọc ở giao diện.
    # Giữ API key trong header, không đưa khóa lên query string.
    configuration = InferenceConfiguration(
        api_key_transport="header",
        confidence_threshold=float(confidence_threshold),
    )
    return client.configure(configuration)


def run_roboflow_aphid_model(image: Image.Image, confidence_threshold: float):
    """Gọi mô hình aphid có sẵn trên Roboflow và dựng ảnh có khung đánh dấu."""
    api_key = get_roboflow_api_key()
    if not api_key:
        raise RuntimeError("Chưa cấu hình ROBOFLOW_API_KEY trong Streamlit Secrets.")
    client = load_roboflow_client(api_key, confidence_threshold)
    result = client.infer(image.convert("RGB"), model_id=ROBOFLOW_MODEL_ID)
    predictions = result.get("predictions") if isinstance(result, dict) else None
    if not isinstance(predictions, list):
        raise ValueError("Phản hồi từ Roboflow không có danh sách predictions hợp lệ.")

    annotated = image.convert("RGB").copy()
    from PIL import ImageDraw
    draw = ImageDraw.Draw(annotated)
    accepted = []
    unknown_classes = set()
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        label = str(prediction.get("class", prediction.get("class_name", "aphid"))).strip()
        label_norm = label.casefold()
        if not any(token in label_norm for token in ("aphid", "rệp", "rep")):
            unknown_classes.add(label or "(không tên)")
            continue
        try:
            confidence = float(prediction.get("confidence", 0.0))
            x = float(prediction["x"])
            y = float(prediction["y"])
            width = float(prediction["width"])
            height = float(prediction["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if confidence < float(confidence_threshold):
            continue
        x1 = max(0, int(round(x - width / 2)))
        y1 = max(0, int(round(y - height / 2)))
        x2 = min(annotated.width - 1, int(round(x + width / 2)))
        y2 = min(annotated.height - 1, int(round(y + height / 2)))
        if x2 <= x1 or y2 <= y1:
            continue
        accepted.append(confidence)
        draw.rectangle((x1, y1, x2, y2), outline=(255, 50, 50), width=max(2, annotated.width // 500))
        caption = f"{label} {confidence:.2f}"
        text_box = draw.textbbox((x1, max(0, y1 - 18)), caption)
        draw.rectangle(text_box, fill=(255, 50, 50))
        draw.text((x1, max(0, y1 - 18)), caption, fill=(255, 255, 255))

    note = (
        "Mô hình thử nghiệm từ Roboflow Universe; cần kiểm tra khung đánh dấu bằng mắt. "
        f"Dịch vụ trả về {len(predictions)} dự đoán; ứng dụng chấp nhận {len(accepted)} "
        f"dự đoán với ngưỡng {float(confidence_threshold):.0%}."
    )
    if unknown_classes:
        note += " Có nhãn khác 'aphid' nên đã bỏ qua: " + ", ".join(sorted(unknown_classes)) + "."
    if not accepted:
        if not predictions:
            note += " Máy chủ không trả về dự đoán nào ở ngưỡng này. Hãy thử ảnh cận cảnh, rõ nét hoặc kiểm tra trực tiếp cùng ảnh trên trang Roboflow."
        else:
            note += " Các dự đoán trả về không đạt điều kiện nhãn/khung/độ tin cậy của ứng dụng."
    mean_conf = float(sum(accepted) / len(accepted)) if accepted else None
    return len(accepted), mean_conf, annotated, note


def save_pil_image(image: Image.Image, prefix: str) -> str:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}.png"
    target = UPLOAD_DIR / filename
    image.convert("RGB").save(target, format="PNG", optimize=True)
    return str(target.relative_to(APP_DIR))




def backup_zip_bytes() -> bytes:
    """Tạo ZIP đầy đủ: snapshot SQLite, ảnh đã tải và trọng số AI hiện có."""
    output = io.BytesIO()
    with tempfile.TemporaryDirectory() as temp_dir:
        snapshot = Path(temp_dir) / "agriai_demo.sqlite3"
        if DB_PATH.exists():
            src = sqlite3.connect(DB_PATH)
            dst = sqlite3.connect(snapshot)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
        manifest = {
            "format": "AgriAI-backup",
            "backup_version": 2,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "includes": ["agriai_demo.sqlite3", "uploads/", "weights/"],
        }
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if snapshot.exists():
                zf.write(snapshot, "agriai_demo.sqlite3")
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for folder in [UPLOAD_DIR, WEIGHTS_DIR]:
                if folder.exists():
                    for file_path in folder.rglob("*"):
                        if file_path.is_file() and not file_path.is_symlink():
                            zf.write(file_path, str(file_path.relative_to(APP_DIR)).replace("\\", "/"))
    return output.getvalue()


def restore_backup_zip(zip_payload: bytes) -> dict:
    """Khôi phục trọn gói ZIP. Chỉ chấp nhận DB, uploads và weights; chặn ZIP path traversal."""
    max_uncompressed = 250 * 1024 * 1024
    max_entries = 5000
    staging = APP_DIR / f".agriai_restore_{uuid.uuid4().hex}"
    rollback = staging / "rollback"
    extracted = staging / "new"
    staging.mkdir(parents=True, exist_ok=False)
    extracted.mkdir()
    rollback.mkdir()
    try:
        with zipfile.ZipFile(io.BytesIO(zip_payload), "r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if not infos or len(infos) > max_entries:
                raise ValueError("Gói ZIP rỗng hoặc chứa quá nhiều tệp.")
            if sum(info.file_size for info in infos) > max_uncompressed:
                raise ValueError("Gói sao lưu vượt giới hạn giải nén 250 MB.")
            for info in infos:
                raw_name = info.filename.replace("\\", "/")
                relative = PurePosixPath(raw_name)
                if relative.is_absolute() or ".." in relative.parts or ":" in raw_name:
                    raise ValueError("Gói ZIP có đường dẫn không an toàn.")
                if raw_name != "agriai_demo.sqlite3" and raw_name != "manifest.json" and not raw_name.startswith(("uploads/", "weights/")):
                    raise ValueError(f"Gói ZIP có tệp ngoài phạm vi cho phép: {raw_name}")
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise ValueError("Không chấp nhận liên kết tượng trưng trong gói ZIP.")
                target = (extracted / Path(*relative.parts)).resolve()
                target.relative_to(extracted.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

        staged_db = extracted / "agriai_demo.sqlite3"
        if not staged_db.exists():
            raise ValueError("Không tìm thấy agriai_demo.sqlite3 trong gói sao lưu.")
        check = sqlite3.connect(staged_db)
        try:
            integrity = check.execute("PRAGMA quick_check").fetchone()[0]
            tables = {row[0] for row in check.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            check.close()
        if integrity != "ok" or "observations" not in tables:
            raise ValueError("Cơ sở dữ liệu trong ZIP không hợp lệ hoặc không phải bản sao lưu AgriAI.")

        # Sao chép trạng thái hiện tại để có thể quay lui nếu thao tác chép thất bại.
        if DB_PATH.exists():
            shutil.copy2(DB_PATH, rollback / "agriai_demo.sqlite3")
        for folder_name in ("uploads", "weights"):
            live_folder = APP_DIR / folder_name
            if live_folder.exists():
                shutil.copytree(live_folder, rollback / folder_name)

        try:
            temp_db = APP_DIR / f".agriai_db_restore_{uuid.uuid4().hex}.sqlite3"
            shutil.copy2(staged_db, temp_db)
            os.replace(temp_db, DB_PATH)
            for folder_name in ("uploads", "weights"):
                live_folder = APP_DIR / folder_name
                staged_folder = extracted / folder_name
                if live_folder.exists():
                    shutil.rmtree(live_folder)
                if staged_folder.exists():
                    shutil.copytree(staged_folder, live_folder)
                else:
                    live_folder.mkdir(parents=True, exist_ok=True)
        except Exception:
            # Khôi phục dữ liệu cũ nếu không thể thay toàn bộ gói.
            old_db = rollback / "agriai_demo.sqlite3"
            if old_db.exists():
                shutil.copy2(old_db, DB_PATH)
            for folder_name in ("uploads", "weights"):
                live_folder = APP_DIR / folder_name
                old_folder = rollback / folder_name
                if live_folder.exists():
                    shutil.rmtree(live_folder)
                if old_folder.exists():
                    shutil.copytree(old_folder, live_folder)
                else:
                    live_folder.mkdir(parents=True, exist_ok=True)
            raise

        return {"database_tables": len(tables), "restored_files": sum(1 for _ in extracted.rglob("*") if _.is_file())}
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def file_status(path: Path) -> str:
    return "Đã có" if path.exists() else "Chưa có"


init_db()

# Điều hướng do nút trong Thư viện ảnh yêu cầu được áp dụng trước khi tạo widget radio.
_pending_page = st.session_state.pop("_pending_page", None)
if _pending_page:
    st.session_state["main_page"] = _pending_page

# -----------------------------------------------------------------------------
# SIDEBAR & HEADER
# -----------------------------------------------------------------------------
if st.session_state.get("main_page") in {"Phân tích tổn thương lá", "Nhập số liệu thí nghiệm"}:
    st.session_state["main_page"] = "Tổng quan"

with st.sidebar:
    st.markdown("## 🌿 AgriAI")
    st.caption("Nghiên cứu chế phẩm sinh học")
    st.divider()
    page = st.radio(
        "DANH MỤC",
        [
            "Tổng quan",
            "Quản lý thí nghiệm",
            "Tải ảnh theo thời điểm",
            "Thư viện ảnh",
            "Phân tích ảnh rệp",
            "Đánh giá mức độ rệp",
            "So sánh công thức",
            "Dữ liệu & sao lưu",
        ],
        label_visibility="visible",
        key="main_page",
    )
    st.divider()
    st.markdown("**Trạng thái mô hình**")
    aphid_model_ready = bool(get_roboflow_api_key())
    st.caption(f"{'🟢' if bool(get_roboflow_api_key()) else '⚪'} AI thử nghiệm Roboflow: {'Đã cấu hình API' if get_roboflow_api_key() else 'Chưa có API key'}")
    st.divider()

st.markdown(
    '<div class="hero"><h1>🌿 AgriAI</h1>'
    '<p>Theo dõi mật độ rệp, phân tích ảnh và so sánh hiệu quả các công thức xử lý.</p></div>',
    unsafe_allow_html=True,
)

# Read after the sidebar actions so the screen refreshes from the database.
experiments_df = read_experiments()
experiment_photos_df = read_experiment_photos()

# -----------------------------------------------------------------------------
# PAGE 1 – OVERVIEW
# -----------------------------------------------------------------------------
if page == "Tổng quan":
    st.subheader("Tổng quan nghiên cứu")
    st.markdown('<p class="section-note">Theo dõi thí nghiệm, mật độ rệp và kết quả xử lý.</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Thí nghiệm đã tạo", len(experiments_df))
    c2.metric("Nhóm xử lý/đối chứng", int(len(read_experiment_groups())))
    c3.metric("Ảnh trong hồ sơ thí nghiệm", len(experiment_photos_df))
    if len(experiments_df) > 0:
        st.caption("Dữ liệu thí nghiệm mới được quản lý riêng theo mã thí nghiệm, nhóm, mốc thời gian, cây/lá và lần lặp. Bảng dữ liệu cũ vẫn được giữ nguyên.")

    st.markdown("#### Trạng thái nhận diện rệp")
    if get_roboflow_api_key():
        st.success("Đã cấu hình Roboflow. Lưu ý mô hình hiện tại nhận diện rệp trắng tốt hơn rệp đen; số đếm AI được dùng khi ô thủ công để trống.")
    else:
        st.warning("Chưa cấu hình ROBOFLOW_API_KEY. Bạn vẫn có thể lưu ảnh và nhập số đếm thủ công.")

# -----------------------------------------------------------------------------
# PAGE 2 – EXPERIMENT MANAGEMENT
# -----------------------------------------------------------------------------
elif page == "Quản lý thí nghiệm":
    st.subheader("Quản lý thí nghiệm")
    st.markdown('<p class="section-note">Tạo mã thí nghiệm, nhóm đối chứng/công thức và các mốc chụp. Mỗi thí nghiệm tự có một nhóm đối chứng mặc định.</p>', unsafe_allow_html=True)
    tab_create, tab_groups, tab_thresholds, tab_progress, tab_delete = st.tabs([
        "Tạo thí nghiệm", "Nhóm xử lý & đối chứng", "Ngưỡng xanh-vàng-đỏ",
        "Tiến độ thu thập ảnh", "Xóa thí nghiệm",
    ])

    with tab_create:
        st.markdown("#### Thông tin chung")
        with st.form("create_experiment_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                exp_code = st.text_input("Mã thí nghiệm", value="TN-001", help="Ví dụ: TN-001. Mã này không được trùng.")
                exp_name = st.text_input("Tên thí nghiệm", value="Theo dõi biến động rệp theo nhóm xử lý")
                crop = st.text_input("Cây trồng", value="Chưa xác định")
                aphid_species = st.selectbox(
                    "Loài/nhóm rệp",
                    ["Chưa xác nhận", "Aphis gossypii", "Myzus persicae", "Brevicoryne brassicae", "Rệp sáp / nhóm khác – cần xác minh"],
                )
            with c2:
                start_date = st.date_input("Ngày bắt đầu", value=datetime.now().date())
                location = st.text_input("Địa điểm / khu vực mẫu", value="")
                time_unit = st.selectbox("Đơn vị mốc theo dõi", ["ngày", "giờ"], index=0)
                initial_replicates = st.number_input("Số lần lặp dự kiến cho mỗi nhóm", min_value=1, max_value=100, value=3, help="Điều chỉnh theo đề cương đã được giáo viên/người phụ trách phê duyệt.")
            followup_text = st.text_input(
                "Các mốc sau T0, cách nhau bằng dấu phẩy",
                value="1, 3, 5, 7" if time_unit == "ngày" else "6, 24, 48, 72",
                help="Ví dụ nếu chọn ngày: 1, 3, 5, 7. T0 được tạo tự động là mốc trước xử lý. Hãy sửa theo lịch theo dõi thực tế đã được duyệt.",
            )
            exp_notes = st.text_area("Ghi chú / điều kiện nghiên cứu", value="")
            create_submitted = st.form_submit_button("Tạo thí nghiệm và các mốc theo dõi", type="primary", use_container_width=True)
        if create_submitted:
            try:
                if not exp_code.strip() or not exp_name.strip() or not crop.strip():
                    raise ValueError("Cần nhập mã thí nghiệm, tên thí nghiệm và cây trồng.")
                parsed_values = []
                for item in followup_text.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    value = float(item)
                    if value <= 0:
                        raise ValueError("Các mốc sau T0 phải là số dương.")
                    if value in parsed_values:
                        raise ValueError("Mốc thời gian bị lặp. Hãy nhập mỗi mốc một lần.")
                    parsed_values.append(value)
                parsed_values.sort()
                if not parsed_values:
                    raise ValueError("Hãy nhập ít nhất một mốc theo dõi sau T0.")
                new_id = create_experiment(
                    experiment_code=exp_code, experiment_name=exp_name, crop=crop,
                    aphid_species=aphid_species, start_date=start_date.isoformat(),
                    location=location, time_unit=time_unit, followup_values=parsed_values,
                    planned_replicates=int(initial_replicates), notes=exp_notes,
                )
                st.success(f"Đã tạo thí nghiệm {exp_code.upper()} và tự tạo nhóm đối chứng CTRL cùng {len(parsed_values) + 1} mốc thời gian.")
                st.info("Tiếp theo, mở tab 'Nhóm xử lý & đối chứng' để thêm các công thức A, B, C theo đề cương.")
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("Mã thí nghiệm đã tồn tại. Hãy chọn mã khác.")
            except Exception as exc:
                st.error(f"Chưa tạo được thí nghiệm: {exc}")

    with tab_groups:
        current_experiments = read_experiments()
        if current_experiments.empty:
            st.info("Chưa có thí nghiệm. Hãy tạo thí nghiệm ở tab đầu tiên.")
        else:
            exp_ids = current_experiments["experiment_id"].tolist()
            selected_exp = st.selectbox(
                "Chọn thí nghiệm",
                exp_ids,
                format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_name'].iloc[0]}",
                key="group_manage_exp",
            )
            selected_exp_row = current_experiments[current_experiments["experiment_id"] == selected_exp].iloc[0]
            st.caption(f"Cây trồng: {selected_exp_row['crop']} · Loài rệp: {selected_exp_row['aphid_species']} · Bắt đầu: {selected_exp_row['start_date']}")
            render_group_form(selected_exp)

            groups_now = read_experiment_groups(selected_exp)
            times_now = read_experiment_timepoints(selected_exp)
            st.markdown("#### Các nhóm của thí nghiệm")
            if not groups_now.empty:
                group_cols = ["group_code", "group_name", "group_type", "formula", "ratio", "batch_code", "planned_replicates", "application_rate", "application_method", "application_interval"]
                st.dataframe(groups_now[group_cols], use_container_width=True, hide_index=True)
            st.markdown("#### Các mốc theo dõi")
            if not times_now.empty:
                st.dataframe(times_now[["timepoint_code", "timepoint_label", "time_value", "time_unit"]], use_container_width=True, hide_index=True)
            st.caption("Nhóm CTRL là đối chứng không xử lý và được theo dõi tại các mốc giống các nhóm xử lý. Không xóa hoặc bỏ qua đối chứng khi tổng hợp dữ liệu.")

    with tab_thresholds:
        current_experiments = read_experiments()
        if current_experiments.empty:
            st.info("Hãy tạo thí nghiệm trước khi cấu hình ngưỡng quản lý rệp.")
        else:
            threshold_exp_id = st.selectbox(
                "Thí nghiệm cần cấu hình ngưỡng", current_experiments["experiment_id"].tolist(),
                format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'crop'].iloc[0]}",
                key="threshold_exp_id",
            )
            threshold_row = current_experiments[current_experiments["experiment_id"] == threshold_exp_id].iloc[0]
            st.info("Ngưỡng được cấu hình theo số rệp trung bình trên một lá/mẫu quan sát. AgriAI không tự đặt ngưỡng chung vì ngưỡng phụ thuộc cây trồng, giai đoạn và điều kiện canh tác.")
            with st.form("aphid_thresholds_form"):
                t1, t2 = st.columns(2)
                with t1:
                    yellow_value = st.number_input(
                        "Ngưỡng vàng (rệp/lá)", min_value=0.0, max_value=100000.0,
                        value=float(threshold_row.get("yellow_threshold_per_leaf")) if pd.notna(threshold_row.get("yellow_threshold_per_leaf")) else 0.0, step=1.0,
                        help="Mật độ bắt đầu cần theo dõi sát. Nhập theo tài liệu/hướng dẫn phù hợp với cây trồng.",
                    )
                with t2:
                    red_value = st.number_input(
                        "Ngưỡng đỏ (rệp/lá)", min_value=0.0, max_value=100000.0,
                        value=float(threshold_row.get("red_threshold_per_leaf")) if pd.notna(threshold_row.get("red_threshold_per_leaf")) else 0.0, step=1.0,
                        help="Ngưỡng hành động đã được người phụ trách nghiên cứu xác định.",
                    )
                threshold_reference = st.text_input(
                    "Nguồn xác định ngưỡng", value=str(threshold_row.get("threshold_reference")) if pd.notna(threshold_row.get("threshold_reference")) else "",
                    help="Ví dụ: tài liệu khuyến nông, hướng dẫn chuyên môn hoặc đề cương đã được phê duyệt.",
                )
                threshold_notes = st.text_area("Ghi chú về điều kiện áp dụng", value=str(threshold_row.get("threshold_notes")) if pd.notna(threshold_row.get("threshold_notes")) else "")
                threshold_submit = st.form_submit_button("Lưu ngưỡng cho thí nghiệm", type="primary")
            if threshold_submit:
                try:
                    update_experiment_thresholds(threshold_exp_id, yellow_value, red_value, threshold_reference, threshold_notes)
                    st.success("Đã lưu ngưỡng xanh – vàng – đỏ cho thí nghiệm.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Không lưu được ngưỡng: {exc}")
            if pd.notna(threshold_row.get("yellow_threshold_per_leaf")) and pd.notna(threshold_row.get("red_threshold_per_leaf")):
                st.caption(f"Đang áp dụng: Xanh < {threshold_row['yellow_threshold_per_leaf']:g}; Vàng từ {threshold_row['yellow_threshold_per_leaf']:g} đến dưới {threshold_row['red_threshold_per_leaf']:g}; Đỏ ≥ {threshold_row['red_threshold_per_leaf']:g} rệp/lá.")

    with tab_progress:
        current_experiments = read_experiments()
        if current_experiments.empty:
            st.info("Chưa có thí nghiệm để thống kê tiến độ.")
        else:
            selected_progress_exp = st.selectbox(
                "Thí nghiệm cần xem tiến độ", current_experiments["experiment_id"].tolist(),
                format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_name'].iloc[0]}",
                key="progress_exp",
            )
            groups_now = read_experiment_groups(selected_progress_exp)
            times_now = read_experiment_timepoints(selected_progress_exp)
            photos_now = read_experiment_photos(selected_progress_exp)
            if groups_now.empty or times_now.empty:
                st.info("Thí nghiệm chưa có đủ nhóm hoặc mốc thời gian.")
            else:
                matrix = pd.DataFrame(0, index=groups_now["group_code"], columns=times_now["timepoint_code"])
                if not photos_now.empty:
                    counts = photos_now.groupby(["group_code", "timepoint_code"]).size()
                    for (gcode, tcode), count in counts.items():
                        if gcode in matrix.index and tcode in matrix.columns:
                            matrix.loc[gcode, tcode] = int(count)
                st.markdown("**Số ảnh đã tải theo từng nhóm và mốc**")
                st.dataframe(matrix, use_container_width=True)
                st.caption("Ô có số 0 nghĩa là chưa có ảnh được lưu tại nhóm/mốc đó. Đây là kiểm tra độ đầy đủ dữ liệu, không phải kết quả hiệu quả chế phẩm.")
                st.metric("Tổng ảnh đã lưu cho thí nghiệm", len(photos_now))

    with tab_delete:
        current_experiments = read_experiments()
        if current_experiments.empty:
            st.info("Không có thí nghiệm nào để xóa.")
        else:
            delete_exp_id = st.selectbox(
                "Chọn thí nghiệm cần xóa", current_experiments["experiment_id"].tolist(),
                format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_name'].iloc[0]}",
                key="delete_exp_id",
            )
            delete_exp_row = current_experiments[current_experiments["experiment_id"] == delete_exp_id].iloc[0]
            exp_photo_count = int((read_experiment_photos(delete_exp_id)).shape[0])
            exp_group_count = int((read_experiment_groups(delete_exp_id)).shape[0])
            st.warning(f"Xóa thí nghiệm {delete_exp_row['experiment_code']} sẽ xóa {exp_group_count} nhóm, các mốc theo dõi, {exp_photo_count} hồ sơ ảnh và các tệp ảnh chỉ được hồ sơ đó sử dụng. Thao tác không thể hoàn tác.")
            delete_code_confirm = st.text_input("Nhập lại chính xác mã thí nghiệm để xác nhận", key="delete_exp_code_confirm")
            if st.button("Xóa toàn bộ thí nghiệm đã chọn", type="secondary", disabled=(delete_code_confirm.strip().upper() != str(delete_exp_row['experiment_code']).upper())):
                try:
                    delete_experiment(delete_exp_id)
                    st.success("Đã xóa thí nghiệm và dữ liệu phụ thuộc.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Không xóa được thí nghiệm: {exc}")

# -----------------------------------------------------------------------------
# PAGE 3 – UPLOAD PHOTOS BY EXPERIMENT / GROUP / TIMEPOINT
# -----------------------------------------------------------------------------
elif page == "Tải ảnh theo thời điểm":
    st.subheader("Tải ảnh theo nhóm và mốc thời gian")
    st.markdown('<p class="section-note">Ảnh được lưu trực tiếp vào hồ sơ thí nghiệm. Có thể yêu cầu AI phân tích ngay trong cùng lượt tải; kết quả sẽ xuất hiện ở Thư viện ảnh và có thể sửa/xóa tại đó.</p>', unsafe_allow_html=True)
    st.info("Tải ảnh đối chứng ở T0, T1, T2... giống như các nhóm xử lý. Mỗi lượt tải nên gồm ảnh cùng nhóm, cùng mốc và cùng mã cây/lá. Kết quả AI là tham khảo và cần kiểm tra thủ công.")
    st.warning("Lưu ý về mô hình hiện tại: qua thử nghiệm của bạn, mô hình Aphids – Jrichi99 nhận diện rệp trắng tốt hơn rệp đen. Ảnh rệp đen có thể bị bỏ sót; không coi kết quả 0 là bằng chứng chắc chắn không có rệp.")
    st.caption("Đơn vị lấy mẫu là tổ hợp lần lặp + mã cây + mã lá trong một nhóm và một mốc. Nhiều ảnh của cùng một lá được gộp thành một mẫu; lá khác nhau phải có mã lá riêng.")
    current_experiments = read_experiments()
    if current_experiments.empty:
        st.warning("Bạn chưa tạo thí nghiệm. Hãy vào 'Quản lý thí nghiệm' để tạo thí nghiệm, nhóm CTRL và lịch mốc trước.")
    else:
        exp_ids = current_experiments["experiment_id"].tolist()
        selected_exp = st.selectbox(
            "1. Chọn thí nghiệm", exp_ids,
            format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_name'].iloc[0]}",
            key="upload_exp",
        )
        groups_now = read_experiment_groups(selected_exp)
        times_now = read_experiment_timepoints(selected_exp)
        if groups_now.empty or times_now.empty:
            st.warning("Thí nghiệm này chưa có nhóm hoặc mốc theo dõi. Hãy hoàn thiện ở trang Quản lý thí nghiệm.")
        else:
            only_controls = groups_now["group_type"].map(normalize_group_type).eq("Đối chứng").all()
            if only_controls:
                st.info("Thí nghiệm hiện chỉ có nhóm đối chứng CTRL. Mở mục bên dưới để thêm công thức rồi chọn nhóm cho ảnh.")
            with st.expander("Thêm nhóm xử lý / công thức cho thí nghiệm này", expanded=bool(only_controls)):
                render_group_form(selected_exp)
            with st.form("experiment_photo_upload_form", clear_on_submit=True):
                c1, c2 = st.columns(2)
                with c1:
                    selected_group_id = st.selectbox(
                        "2. Nhóm xử lý / đối chứng", groups_now["group_id"].tolist(),
                        format_func=lambda x: f"{groups_now.loc[groups_now['group_id'] == x, 'group_code'].iloc[0]} – {groups_now.loc[groups_now['group_id'] == x, 'group_name'].iloc[0]}",
                    )
                    selected_timepoint_id = st.selectbox(
                        "3. Mốc thời gian", times_now["timepoint_id"].tolist(),
                        format_func=lambda x: f"{times_now.loc[times_now['timepoint_id'] == x, 'timepoint_code'].iloc[0]} – {times_now.loc[times_now['timepoint_id'] == x, 'timepoint_label'].iloc[0]}",
                    )
                    replicate_no = st.number_input("4. Lần lặp", min_value=1, max_value=100, value=1, step=1)
                    plant_code = st.text_input("5. Mã cây / mẫu", value="C01")
                    leaf_code = st.text_input("6. Mã lá", value="L01")
                with c2:
                    capture_date = st.date_input("Ngày chụp", value=datetime.now().date())
                    capture_time = st.time_input("Giờ chụp", value=datetime.now().time().replace(second=0, microsecond=0))
                    image_purpose = st.selectbox("Mục đích ảnh", ["Theo dõi mật độ rệp", "Đếm rệp", "Ảnh tư liệu"])
                    camera_view = st.selectbox("Góc / mặt chụp", ["Mặt dưới lá", "Mặt trên lá", "Toàn bộ lá", "Cận cảnh vùng có rệp", "Toàn cây", "Khác"])
                image_notes = st.text_area("Ghi chú ảnh", value="")
                manual_count_text = st.text_input(
                    "Số rệp đếm thủ công (không bắt buộc)",
                    value="",
                    placeholder="Để trống để dùng kết quả AI",
                    help="Nhập số rệp bạn tự đếm. Số 0 hợp lệ. Nếu để trống, hệ thống dùng số AI sau khi phân tích.",
                )
                uploaded_images = st.file_uploader(
                    "7. Chọn ảnh JPG / PNG / WEBP của cùng một mẫu lá",
                    type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                    help="Các ảnh trong lượt tải dùng chung nhóm, mốc, lần lặp, mã cây và mã lá. Chỉ chọn nhiều ảnh nếu đó là nhiều góc chụp của cùng một lá; lá khác nhau cần mã lá riêng và lượt tải riêng.",
                )
                auto_ai_analyze = st.checkbox(
                    "Tự động gửi từng ảnh đến AI sau khi lưu", value=aphid_model_ready, disabled=not aphid_model_ready,
                    help="AI sẽ phân tích từng ảnh đã lưu và ghi kết quả vào đúng hồ sơ ảnh. Bỏ chọn nếu ảnh có rệp đen hoặc không phù hợp với mô hình hiện tại.",
                )
                auto_ai_confidence = st.slider(
                    "Ngưỡng tin cậy khi tự động phân tích", 0.05, 0.90, 0.25, 0.05,
                    help="Ngưỡng thấp có thể tăng nhận nhầm; không khắc phục được việc mô hình chưa học loại rệp trong ảnh.",
                )
                upload_submitted = st.form_submit_button("Lưu ảnh vào hồ sơ thí nghiệm", type="primary", use_container_width=True)

            if uploaded_images:
                st.caption(f"Đã chọn {len(uploaded_images)} ảnh. Tất cả ảnh trong lượt này sẽ gắn chung một mã lá; nếu là lá khác nhau, hãy tải từng lá trong lượt riêng.")
                preview_cols = st.columns(min(4, len(uploaded_images)))
                for idx, image_file in enumerate(uploaded_images[:4]):
                    try:
                        preview_cols[idx % len(preview_cols)].image(image_file, caption=image_file.name, use_container_width=True)
                    except Exception:
                        pass

            if upload_submitted:
                try:
                    manual_count_value = parse_optional_aphid_count(manual_count_text)
                    manual_count_error = None
                except ValueError as count_exc:
                    manual_count_value = None
                    manual_count_error = str(count_exc)
                if manual_count_error:
                    st.error(manual_count_error)
                elif manual_count_value is not None and uploaded_images and len(uploaded_images) > 1:
                    st.error("Khi tải nhiều ảnh, hãy để trống số thủ công lúc tải. Sau khi lưu, nhập riêng cho từng ảnh ngay bên dưới.")
                elif not plant_code.strip() or not leaf_code.strip():
                    st.error("Cần nhập mã cây và mã lá trước khi lưu ảnh.")
                elif not uploaded_images:
                    st.error("Bạn chưa chọn ảnh.")
                else:
                    auto_ai_analyze = auto_ai_analyze and bool(get_roboflow_api_key())
                    exp_row = current_experiments[current_experiments["experiment_id"] == selected_exp].iloc[0]
                    group_row = groups_now[groups_now["group_id"] == selected_group_id].iloc[0]
                    time_row = times_now[times_now["timepoint_id"] == selected_timepoint_id].iloc[0]
                    saved_count = 0
                    duplicate_count = 0
                    ai_success_count = 0
                    ai_failed = []
                    failed = []
                    saved_photo_ids = []
                    for image_file in uploaded_images:
                        payload = image_file.getvalue()
                        if len(payload) > 20 * 1024 * 1024:
                            failed.append(f"{image_file.name}: vượt quá 20 MB.")
                            continue
                        try:
                            image_hash = hashlib.sha256(payload).hexdigest()
                            if experiment_photo_hash_exists(selected_exp, image_hash):
                                duplicate_count += 1
                                continue
                            with Image.open(io.BytesIO(payload)) as check_image:
                                check_image.verify()
                            with Image.open(io.BytesIO(payload)) as check_image:
                                width, height = check_image.size
                                rgb_image = check_image.convert("RGB")

                            saved_path = save_experiment_photo_file(
                                image_file, exp_row["experiment_code"],
                                group_row["group_code"], time_row["timepoint_code"], payload,
                            )
                            photo_id = uuid.uuid4().hex
                            ai_aphid_count = None
                            ai_confidence = None
                            ai_model = None
                            ai_note = None
                            annotated_image_path = None
                            analysis_status = "Chưa phân tích"

                            if auto_ai_analyze:
                                try:
                                    ai_aphid_count, ai_confidence, annotated_image, ai_note = run_roboflow_aphid_model(
                                        rgb_image, float(auto_ai_confidence)
                                    )
                                    annotated_image_path = save_pil_image(annotated_image, f"exp_ai_{photo_id[:10]}")
                                    ai_model = f"Roboflow Universe: {ROBOFLOW_MODEL_ID}"
                                    analysis_status = "AI đã phân tích - cần kiểm tra"
                                    ai_success_count += 1
                                except Exception as ai_exc:
                                    analysis_status = "Đã lưu - AI chưa phân tích được"
                                    ai_note = f"{type(ai_exc).__name__}: {ai_exc}"
                                    ai_failed.append(f"{image_file.name}: {type(ai_exc).__name__}")

                            try:
                                add_experiment_photo({
                                    "photo_id": photo_id,
                                    "experiment_id": selected_exp,
                                    "group_id": selected_group_id,
                                    "timepoint_id": selected_timepoint_id,
                                    "replicate_no": int(replicate_no),
                                    "plant_code": plant_code.strip(),
                                    "leaf_code": leaf_code.strip(),
                                    "capture_date": capture_date.isoformat(),
                                    "capture_time": capture_time.strftime("%H:%M:%S"),
                                    "image_purpose": image_purpose,
                                    "camera_view": camera_view,
                                    "original_filename": image_file.name,
                                    "image_path": saved_path,
                                    "file_sha256": image_hash,
                                    "image_width": int(width),
                                    "image_height": int(height),
                                    "ai_aphid_count": ai_aphid_count,
                                    "manual_aphid_count": manual_count_value,
                                    "ai_confidence": ai_confidence,
                                    "ai_model": ai_model,
                                    "ai_count_approved": 1 if ai_aphid_count is not None else 0,
                                    "analysis_status": analysis_status,
                                    "notes": image_notes.strip(),
                                    "created_at": datetime.now().isoformat(timespec="seconds"),
                                    "annotated_image_path": annotated_image_path,
                                    "ai_note": ai_note,
                                })
                                saved_count += 1
                                saved_photo_ids.append(photo_id)
                            except Exception:
                                saved_file = resolve_saved_path(saved_path)
                                if saved_file:
                                    saved_file.unlink(missing_ok=True)
                                if annotated_image_path:
                                    annotated_file = resolve_saved_path(annotated_image_path)
                                    if annotated_file:
                                        annotated_file.unlink(missing_ok=True)
                                raise
                        except Exception as exc:
                            failed.append(f"{image_file.name}: {exc}")

                    if saved_count:
                        st.session_state["recent_uploaded_photo_ids"] = saved_photo_ids
                        st.success(f"Đã lưu {saved_count} ảnh vào đúng thí nghiệm / nhóm / mốc thời gian.")
                    if auto_ai_analyze:
                        st.info(f"AI đã xử lý thành công {ai_success_count}/{saved_count} ảnh. Các kết quả được gắn vào chính hồ sơ ảnh, không tạo bản ghi ảnh rời.")
                    if duplicate_count:
                        st.warning(f"Bỏ qua {duplicate_count} ảnh trùng đã có trong thí nghiệm này.")
                    if ai_failed:
                        st.warning("Một số ảnh đã lưu nhưng AI chưa phân tích được:\n- " + "\n- ".join(ai_failed))
                    if failed:
                        st.error("Một số ảnh chưa lưu được:\n- " + "\n- ".join(failed))
                    if saved_count:
                        st.caption("Kết quả và ô nhập số đếm thủ công sẽ xuất hiện ngay bên dưới; không cần chuyển sang mục khác.")

            # Keep the latest upload results on this page so manual verification stays in the same workflow.
            recent_upload_ids = st.session_state.get("recent_uploaded_photo_ids", [])
            if recent_upload_ids:
                current_upload_records = read_experiment_photos(selected_exp)
                if not current_upload_records.empty:
                    current_upload_records = current_upload_records[
                        current_upload_records["photo_id"].astype(str).isin([str(x) for x in recent_upload_ids])
                    ]
                    if not current_upload_records.empty:
                        st.divider()
                        st.markdown("### Kết quả AI và nhập số đếm thủ công")
                        st.caption("Nhập số thủ công ngay tại đây nếu AI đếm sai. Để trống để dùng số AI. Dữ liệu được lưu vào cùng hồ sơ ảnh và tự đồng bộ với thư viện, đánh giá xanh–vàng–đỏ và so sánh công thức.")
                        for record in current_upload_records.to_dict("records"):
                            photo_id = str(record["photo_id"])
                            with st.container(border=True):
                                result_cols = st.columns([3, 2])
                                with result_cols[0]:
                                    marked_image = resolve_saved_path(record.get("annotated_image_path"))
                                    if marked_image:
                                        st.image(str(marked_image), caption="Kết quả nhận diện của AI", use_container_width=True)
                                    else:
                                        original = resolve_saved_path(record.get("image_path"))
                                        if original:
                                            st.image(str(original), caption="Ảnh gốc", use_container_width=True)
                                        if pd.notna(record.get("ai_aphid_count")):
                                            st.caption("Chưa tìm thấy ảnh đánh dấu đã lưu cho hồ sơ này.")
                                with result_cols[1]:
                                    ai_value = record.get("ai_aphid_count")
                                    manual_value = record.get("manual_aphid_count")
                                    st.write(f"**{record.get('original_filename', 'Ảnh')}**")
                                    if pd.notna(ai_value):
                                        st.metric("AI phát hiện", int(ai_value))
                                        if pd.notna(record.get("ai_confidence")):
                                            st.caption(f"Độ tin cậy trung bình: {float(record['ai_confidence']):.1%}")
                                    else:
                                        st.info("Ảnh chưa có kết quả AI. Bạn có thể nhập số thủ công tại đây hoặc chạy AI sau.")
                                    inline_manual_default = str(int(manual_value)) if pd.notna(manual_value) else ""
                                    with st.form(f"inline_manual_count_form_{photo_id}"):
                                        inline_manual_text = st.text_input(
                                            "Số rệp đếm thủ công (để trống để dùng AI)",
                                            value=inline_manual_default,
                                            placeholder="Để trống để dùng kết quả AI",
                                            key=f"inline_manual_count_{photo_id}",
                                        )
                                        inline_save = st.form_submit_button("Lưu số đếm cho ảnh này", type="primary")
                                    if inline_save:
                                        try:
                                            inline_count = parse_optional_aphid_count(inline_manual_text)
                                            update_experiment_photo(photo_id, {
                                                "manual_aphid_count": inline_count,
                                                "ai_count_approved": 1 if pd.notna(ai_value) else 0,
                                                "analysis_status": "Đã nhập số đếm thủ công" if inline_count is not None else ("AI được dùng khi không có số thủ công" if pd.notna(ai_value) else "Chưa có số đếm"),
                                            })
                                            st.success("Đã lưu số đếm. Các trang khác sẽ dùng đúng giá trị trong hồ sơ ảnh này.")
                                            st.rerun()
                                        except ValueError as count_exc:
                                            st.error(str(count_exc))
                                        except Exception as save_exc:
                                            st.error(f"Không lưu được số đếm: {save_exc}")

    st.divider()
    st.markdown("#### Ảnh đã lưu gần đây")
    recent_photos = read_experiment_photos()
    if not recent_photos.empty and "created_at" in recent_photos.columns:
        recent_photos = recent_photos.sort_values("created_at", ascending=False)
    if recent_photos.empty:
        st.info("Chưa có ảnh thuộc hồ sơ thí nghiệm.")
    else:
        display_cols = ["experiment_code", "group_code", "timepoint_code", "replicate_no", "plant_code", "leaf_code", "original_filename", "analysis_status", "ai_aphid_count", "manual_aphid_count"]
        st.dataframe(recent_photos[display_cols].head(20), use_container_width=True, hide_index=True)

# PAGE 4 – SAVED IMAGE GALLERY
# -----------------------------------------------------------------------------
elif page == "Thư viện ảnh":
    st.subheader("Thư viện ảnh đã lưu")
    st.caption("Đây là nơi quản lý tập trung ảnh theo thí nghiệm: xem ảnh gốc/kết quả AI, sửa thông tin, phân tích lại hoặc xóa hồ sơ ảnh.")
    with st.container():
        gallery_experiment_photos = read_experiment_photos()
        if gallery_experiment_photos.empty:
            st.info("Chưa có ảnh được lưu theo thí nghiệm. Hãy tải ảnh trong mục 'Tải ảnh theo thời điểm'.")
        else:
            search_exp_photo = st.text_input("Tìm ảnh theo thí nghiệm / nhóm / mốc / cây / lá / tên file", key="gallery_exp_search").strip().casefold()
            photo_rows = gallery_experiment_photos.to_dict("records")
            if search_exp_photo:
                photo_rows = [r for r in photo_rows if search_exp_photo in " ".join(str(r.get(k, "")) for k in ("experiment_code", "group_code", "timepoint_code", "plant_code", "leaf_code", "original_filename", "analysis_status")).casefold()]
            st.metric("Số hồ sơ ảnh", len(photo_rows))
            if photo_rows:
                per_page = st.selectbox("Số hồ sơ hiển thị mỗi trang", [4, 8, 12, 20], index=1, key="gallery_exp_per_page")
                max_page = max(1, (len(photo_rows) + int(per_page) - 1) // int(per_page))
                if int(st.session_state.get("gallery_exp_page", 1)) > max_page:
                    st.session_state["gallery_exp_page"] = 1
                page_no = st.number_input("Trang thư viện", min_value=1, max_value=max_page, value=int(st.session_state.get("gallery_exp_page", 1)), step=1, key="gallery_exp_page")
                start_row = (int(page_no) - 1) * int(per_page)
                photo_rows = photo_rows[start_row:start_row + int(per_page)]
            for row in photo_rows:
                photo_id = str(row["photo_id"])
                title = f"{row['experiment_code']} · {row['group_code']} · {row['timepoint_code']} · {row['plant_code']}/{row['leaf_code']}"
                with st.expander(f"{title} — {row['original_filename']} — {row['analysis_status']}", expanded=False):
                    img_col1, img_col2 = st.columns(2)
                    original_path = resolve_saved_path(row.get("image_path"))
                    annotated_path = resolve_saved_path(row.get("annotated_image_path"))
                    with img_col1:
                        if original_path:
                            st.image(str(original_path), caption="Ảnh gốc", use_container_width=True)
                        else:
                            st.warning("Không tìm thấy ảnh gốc trên máy chủ.")
                    with img_col2:
                        if annotated_path:
                            st.image(str(annotated_path), caption="Kết quả AI đã đánh dấu", use_container_width=True)
                        else:
                            st.info("Ảnh này chưa có ảnh AI đánh dấu.")
                    count_view = add_count_source_columns(pd.DataFrame([row])).iloc[0]
                    ai_cols = st.columns(4)
                    with ai_cols[0]:
                        st.metric("AI phát hiện", row.get("ai_aphid_count") if pd.notna(row.get("ai_aphid_count")) else "—")
                    with ai_cols[1]:
                        conf_value = row.get("ai_confidence")
                        st.metric("Độ tin cậy TB", f"{float(conf_value):.1%}" if pd.notna(conf_value) else "—")
                    with ai_cols[2]:
                        st.metric("Đếm thủ công", row.get("manual_aphid_count") if pd.notna(row.get("manual_aphid_count")) else "—")
                    with ai_cols[3]:
                        used_value = count_view.get("count_used")
                        used_source = str(count_view.get("count_source_used", ""))
                        st.metric("Số dùng thống kê", int(used_value) if pd.notna(used_value) else "—")
                        st.caption(used_source)
                    if row.get("ai_note") and pd.notna(row.get("ai_note")):
                        st.caption(f"Ghi chú AI: {row['ai_note']}")

                    with st.form(f"edit_exp_photo_form_{photo_id}"):
                        st.markdown("**Sửa thông tin hồ sơ ảnh**")
                        e1, e2, e3 = st.columns(3)
                        with e1:
                            edit_replicate = st.number_input("Lần lặp", min_value=1, max_value=100, value=int(row.get("replicate_no") or 1), key=f"edit_rep_{photo_id}")
                            edit_plant = st.text_input("Mã cây / mẫu", value=str(row.get("plant_code") or ""), key=f"edit_plant_{photo_id}")
                            edit_leaf = st.text_input("Mã lá", value=str(row.get("leaf_code") or ""), key=f"edit_leaf_{photo_id}")
                        edit_groups = read_experiment_groups(str(row.get("experiment_id")))
                        edit_timepoints = read_experiment_timepoints(str(row.get("experiment_id")))
                        with e2:
                            edit_group_options = edit_groups["group_id"].astype(str).tolist()
                            edit_time_options = edit_timepoints["timepoint_id"].astype(str).tolist()
                            current_group_id = str(row.get("group_id"))
                            current_timepoint_id = str(row.get("timepoint_id"))
                            edit_group_id = st.selectbox("Nhóm", edit_group_options, index=edit_group_options.index(current_group_id) if current_group_id in edit_group_options else 0, format_func=lambda x: f"{edit_groups.loc[edit_groups['group_id'].astype(str) == str(x), 'group_code'].iloc[0]} – {edit_groups.loc[edit_groups['group_id'].astype(str) == str(x), 'group_name'].iloc[0]}", key=f"edit_group_{photo_id}")
                            edit_timepoint_id = st.selectbox("Mốc thời gian", edit_time_options, index=edit_time_options.index(current_timepoint_id) if current_timepoint_id in edit_time_options else 0, format_func=lambda x: f"{edit_timepoints.loc[edit_timepoints['timepoint_id'].astype(str) == str(x), 'timepoint_code'].iloc[0]} – {edit_timepoints.loc[edit_timepoints['timepoint_id'].astype(str) == str(x), 'timepoint_label'].iloc[0]}", key=f"edit_tp_{photo_id}")
                            edit_date = st.text_input("Ngày chụp (YYYY-MM-DD)", value=str(row.get("capture_date") or ""), key=f"edit_date_{photo_id}")
                            edit_time = st.text_input("Giờ chụp (HH:MM:SS)", value=str(row.get("capture_time") or ""), key=f"edit_time_{photo_id}")
                            purpose_options = ["Theo dõi mật độ rệp", "Đếm rệp", "Ảnh tư liệu"]
                            current_purpose = str(row.get("image_purpose") or purpose_options[0])
                            if current_purpose not in purpose_options:
                                purpose_options.append(current_purpose)
                            edit_purpose = st.selectbox("Mục đích ảnh", purpose_options, index=purpose_options.index(current_purpose), key=f"edit_purpose_{photo_id}")
                        with e3:
                            view_options = ["Mặt dưới lá", "Mặt trên lá", "Toàn bộ lá", "Cận cảnh vùng có rệp", "Toàn cây", "Khác"]
                            current_view = str(row.get("camera_view") or view_options[0])
                            if current_view not in view_options:
                                view_options.append(current_view)
                            edit_view = st.selectbox("Góc / mặt chụp", view_options, index=view_options.index(current_view), key=f"edit_view_{photo_id}")
                            ai_count_value = row.get("ai_aphid_count")
                            current_manual_text = str(int(row.get("manual_aphid_count"))) if pd.notna(row.get("manual_aphid_count")) else ""
                            edit_manual_count_text = st.text_input(
                                "Số rệp đếm thủ công (để trống để dùng AI)",
                                value=current_manual_text,
                                placeholder="Để trống để dùng kết quả AI",
                                key=f"edit_manual_count_{photo_id}",
                            )
                            st.caption("Số thủ công được ưu tiên; để trống thì dùng kết quả AI nếu có.")
                        edit_notes = st.text_area("Ghi chú", value=str(row.get("notes") or ""), key=f"edit_notes_{photo_id}")
                        edit_submitted = st.form_submit_button("Lưu thay đổi", type="primary", use_container_width=True)
                    if edit_submitted:
                        try:
                            datetime.strptime(edit_date.strip(), "%Y-%m-%d")
                            if edit_time.strip():
                                datetime.strptime(edit_time.strip(), "%H:%M:%S")
                            edit_manual_count_value = parse_optional_aphid_count(edit_manual_count_text)
                            update_experiment_photo(photo_id, {
                                "group_id": str(edit_group_id), "timepoint_id": str(edit_timepoint_id),
                                "replicate_no": int(edit_replicate), "plant_code": edit_plant.strip(),
                                "leaf_code": edit_leaf.strip(), "capture_date": edit_date.strip(),
                                "capture_time": edit_time.strip(), "image_purpose": edit_purpose,
                                "camera_view": edit_view,
                                "manual_aphid_count": edit_manual_count_value,
                                "ai_count_approved": 1 if pd.notna(ai_count_value) else 0,
                                "notes": edit_notes.strip(),
                            })
                            st.success("Đã cập nhật thông tin ảnh.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(f"Không lưu được. Kiểm tra ngày/giờ hoặc dữ liệu nhập: {exc}")

                    action1, action2 = st.columns(2)
                    with action1:
                        if st.button("Mở phân tích AI cho ảnh này", key=f"open_ai_{photo_id}", use_container_width=True):
                            st.session_state["selected_experiment_photo_id"] = photo_id
                            st.session_state.pop("saved_ai_photo_selector", None)
                            st.session_state["_pending_page"] = "Phân tích ảnh rệp"
                            st.rerun()
                    with action2:
                        confirm_delete = st.checkbox("Xác nhận xóa hồ sơ và tệp ảnh này", key=f"confirm_delete_{photo_id}")
                        if st.button("Xóa ảnh", key=f"delete_exp_photo_{photo_id}", type="secondary", use_container_width=True):
                            if not confirm_delete:
                                st.warning("Hãy đánh dấu xác nhận trước khi xóa.")
                            else:
                                try:
                                    delete_experiment_photo(photo_id)
                                    st.success("Đã xóa hồ sơ ảnh. Tệp ảnh chỉ bị xóa nếu không còn bản ghi khác sử dụng.")
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Không xóa được ảnh: {exc}")

    st.caption("Ảnh và kết quả AI kiểu cũ vẫn được bảo lưu trong kho dữ liệu lịch sử; có thể xuất hoặc xóa trong mục 'Dữ liệu & sao lưu'.")

# PAGE 5 – APHID AI
# -----------------------------------------------------------------------------
elif page == "Phân tích ảnh rệp":
    st.subheader("Phân tích AI trên ảnh đã lưu")
    st.caption("Trang này chỉ xử lý ảnh đã có trong hồ sơ thí nghiệm. Kết quả được cập nhật vào đúng hồ sơ ảnh, không tạo bản ghi ảnh độc lập.")
    st.warning("Mô hình Aphids – Jrichi99 hiện nhận diện rệp trắng tốt hơn rệp đen theo thử nghiệm của bạn. Kết quả 0 hoặc khung nhận diện sai không được xem là số liệu thực tế nếu chưa kiểm tra.")
    saved_photos = read_experiment_photos()
    if saved_photos.empty:
        st.info("Chưa có ảnh trong hồ sơ thí nghiệm. Hãy tải ảnh tại mục 'Tải ảnh theo thời điểm' trước.")
    else:
        photo_ids = saved_photos["photo_id"].astype(str).tolist()
        preferred_id = st.session_state.get("selected_experiment_photo_id")
        if preferred_id not in photo_ids:
            preferred_id = photo_ids[0]
        selected_id = st.selectbox(
            "Chọn ảnh đã lưu", photo_ids,
            index=photo_ids.index(preferred_id),
            format_func=lambda pid: (lambda r: f"{r['experiment_code']} · {r['group_code']} · {r['timepoint_code']} · {r['plant_code']}/{r['leaf_code']} · {r['original_filename']}")(saved_photos[saved_photos["photo_id"].astype(str) == str(pid)].iloc[0]),
            key="saved_ai_photo_selector",
        )
        selected_row = saved_photos[saved_photos["photo_id"].astype(str) == str(selected_id)].iloc[0]
        image_path = resolve_saved_path(selected_row.get("image_path"))
        if image_path is None:
            st.error("Không tìm thấy tệp ảnh trên máy chủ. Hãy khôi phục ảnh từ bản sao lưu nếu có.")
        else:
            c1, c2 = st.columns([2, 1])
            with c1:
                st.image(str(image_path), caption=selected_row["original_filename"], use_container_width=True)
            with c2:
                st.write(f"**Thí nghiệm:** {selected_row['experiment_code']}")
                st.write(f"**Nhóm:** {selected_row['group_code']} – {selected_row['group_name']}")
                st.write(f"**Mốc:** {selected_row['timepoint_code']} – {selected_row['timepoint_label']}")
                st.write(f"**Trạng thái:** {selected_row['analysis_status']}")
                if pd.notna(selected_row.get("manual_aphid_count")):
                    st.metric("Số đếm thủ công đang lưu", int(selected_row["manual_aphid_count"]))
            confidence = st.slider("Ngưỡng tin cậy", 0.05, 0.90, 0.10, 0.05, key="saved_photo_ai_confidence")
            if st.button("Chạy / phân tích lại ảnh này", type="primary", disabled=not bool(get_roboflow_api_key()), use_container_width=True):
                try:
                    with st.spinner("Đang gửi ảnh đến Roboflow..."):
                        original = Image.open(image_path).convert("RGB")
                        ai_count, ai_conf, annotated, ai_note = run_roboflow_aphid_model(original, confidence)
                        new_annotated_path = save_pil_image(annotated, f"exp_ai_{str(selected_id)[:10]}")
                        old_path = selected_row.get("annotated_image_path")
                        update_experiment_photo(str(selected_id), {
                            "ai_aphid_count": int(ai_count), "ai_confidence": ai_conf,
                            "ai_model": f"Roboflow Universe: {ROBOFLOW_MODEL_ID}",
                            "ai_count_approved": 1,
                            "analysis_status": "AI đã phân tích – dùng AI nếu không có số thủ công",
                            "annotated_image_path": new_annotated_path, "ai_note": ai_note,
                        })
                        if old_path and pd.notna(old_path) and str(old_path) != new_annotated_path:
                            _delete_file_if_unreferenced(str(old_path))
                    st.success(f"Đã cập nhật {ai_count} dự đoán AI vào hồ sơ ảnh. Nếu để trống số thủ công, kết quả AI được dùng trong thống kê.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Không phân tích được ảnh: {type(exc).__name__}: {exc}")
            if not get_roboflow_api_key():
                st.error("Chưa cấu hình ROBOFLOW_API_KEY trong Streamlit Secrets.")
            if pd.notna(selected_row.get("ai_aphid_count")):
                st.metric("Số đối tượng AI đã phát hiện", int(selected_row["ai_aphid_count"]))
                st.caption(f"Độ tin cậy trung bình: {float(selected_row['ai_confidence']):.1%}" if pd.notna(selected_row.get("ai_confidence")) else "Không có độ tin cậy trung bình.")
                if selected_row.get("ai_note") and pd.notna(selected_row.get("ai_note")):
                    st.info(str(selected_row["ai_note"]))
                marked = resolve_saved_path(selected_row.get("annotated_image_path"))
                if marked:
                    st.image(str(marked), caption="Ảnh đã được AI đánh dấu", use_container_width=True)

            st.divider()
            st.markdown("#### Số đếm thủ công (không bắt buộc)")
            ai_manual_current = selected_row.get("manual_aphid_count")
            ai_manual_default = str(int(ai_manual_current)) if pd.notna(ai_manual_current) else ""
            with st.form(f"ai_manual_override_form_{selected_id}"):
                ai_manual_text = st.text_input(
                    "Số rệp đếm thủ công",
                    value=ai_manual_default,
                    placeholder="Để trống để dùng kết quả AI",
                    help="Số thủ công thay thế số AI. Xóa ô và lưu để quay lại dùng số AI.",
                )
                ai_manual_save = st.form_submit_button("Lưu số đếm vào hồ sơ ảnh", type="primary")
            if ai_manual_save:
                try:
                    ai_manual_count = parse_optional_aphid_count(ai_manual_text)
                    update_experiment_photo(str(selected_id), {
                        "manual_aphid_count": ai_manual_count,
                        "ai_count_approved": 1 if pd.notna(selected_row.get("ai_aphid_count")) else 0,
                        "analysis_status": "Đã nhập số đếm thủ công" if ai_manual_count is not None else ("AI được dùng khi không có số thủ công" if pd.notna(selected_row.get("ai_aphid_count")) else "Chưa có số đếm"),
                    })
                    st.success("Đã lưu số đếm vào hồ sơ ảnh. Các trang thống kê sử dụng cùng giá trị này.")
                    st.rerun()
                except ValueError as count_exc:
                    st.error(str(count_exc))
                except Exception as save_exc:
                    st.error(f"Không lưu được số đếm: {save_exc}")

# -----------------------------------------------------------------------------
# PAGE 5 – COMPARISON
# -----------------------------------------------------------------------------
elif page == "Đánh giá mức độ rệp":
    st.subheader("Đánh giá mức độ rệp: xanh – vàng – đỏ")
    st.caption("Đánh giá dựa trên số rệp hiện diện trung bình theo mẫu lá đã được xác nhận. Nhiều ảnh cùng một mã lá được gộp thành một mẫu; không coi mỗi ảnh chụp cùng lá là một lần lặp độc lập.")
    experiments_for_risk = read_experiments()
    if experiments_for_risk.empty:
        st.info("Chưa có thí nghiệm. Hãy tạo thí nghiệm trong mục 'Quản lý thí nghiệm'.")
    else:
        risk_exp_id = st.selectbox(
            "Chọn thí nghiệm", experiments_for_risk["experiment_id"].tolist(),
            format_func=lambda x: f"{experiments_for_risk.loc[experiments_for_risk['experiment_id'] == x, 'experiment_code'].iloc[0]} – {experiments_for_risk.loc[experiments_for_risk['experiment_id'] == x, 'crop'].iloc[0]}",
            key="risk_exp_id",
        )
        risk_exp = experiments_for_risk[experiments_for_risk["experiment_id"] == risk_exp_id].iloc[0]
        risk_groups = read_experiment_groups(risk_exp_id)
        risk_times = read_experiment_timepoints(risk_exp_id)
        risk_photos = read_experiment_photos(risk_exp_id)
        if risk_groups.empty or risk_times.empty:
            st.info("Thí nghiệm chưa có nhóm hoặc mốc theo dõi.")
        else:
            risk_time_id = st.selectbox(
                "Mốc cần đánh giá", risk_times["timepoint_id"].astype(str).tolist(),
                format_func=lambda x: f"{risk_times.loc[risk_times['timepoint_id'].astype(str) == str(x), 'timepoint_code'].iloc[0]} – {risk_times.loc[risk_times['timepoint_id'].astype(str) == str(x), 'timepoint_label'].iloc[0]}",
                key="risk_time_id",
            )
            yellow = risk_exp.get("yellow_threshold_per_leaf")
            red = risk_exp.get("red_threshold_per_leaf")
            if pd.isna(yellow) or pd.isna(red):
                st.warning("Chưa có ngưỡng vàng/đỏ cho thí nghiệm này. Vào Quản lý thí nghiệm → Ngưỡng xanh-vàng-đỏ để nhập ngưỡng có căn cứ cho cây trồng và giai đoạn đang nghiên cứu.")
            if pd.notna(risk_exp.get("threshold_reference")) and str(risk_exp.get("threshold_reference")).strip():
                st.caption(f"Nguồn ngưỡng: {risk_exp['threshold_reference']}")
            risk_table = []
            ordered_times = risk_times.sort_values("sort_order").reset_index(drop=True)
            current_pos = ordered_times.index[ordered_times["timepoint_id"].astype(str) == str(risk_time_id)].tolist()[0]
            previous_time_id = str(ordered_times.iloc[current_pos - 1]["timepoint_id"]) if current_pos > 0 else None
            for group in risk_groups.to_dict("records"):
                current_summary = group_timepoint_summary(risk_photos, str(group["group_id"]), str(risk_time_id))
                planned_reps = int(pd.to_numeric(pd.Series([group.get("planned_replicates")]), errors="coerce").fillna(0).iloc[0])
                status = classify_aphid_pressure(current_summary["mean"], yellow, red)
                if current_summary["mean"] is not None and planned_reps > 0 and current_summary["replicates"] < planned_reps:
                    status = f"Chưa đủ mẫu ({current_summary['replicates']}/{planned_reps} lần lặp)"
                trend = "Chưa có mốc trước"
                if previous_time_id:
                    previous_summary = group_timepoint_summary(risk_photos, str(group["group_id"]), previous_time_id)
                    prev_mean = previous_summary["mean"]
                    curr_mean = current_summary["mean"]
                    if prev_mean is not None and curr_mean is not None:
                        if prev_mean == 0:
                            trend = "Tăng từ 0" if curr_mean > 0 else "Không đổi ở 0"
                        else:
                            change = (curr_mean - prev_mean) / prev_mean * 100
                            trend = f"Tăng {change:.1f}%" if change > 0 else (f"Giảm {abs(change):.1f}%" if change < 0 else "Không đổi")
                    else:
                        trend = "Thiếu số đếm ở mốc trước/hiện tại"
                mean_value = current_summary["mean"]
                risk_table.append({
                    "Mã nhóm": group["group_code"], "Tên nhóm": group["group_name"],
                    "Loại nhóm": group["group_type"],
                    "Rệp TB/lá mẫu": round(mean_value, 2) if mean_value is not None else None,
                    "Số mẫu lá có số đếm": current_summary["n"],
                    "Số lần lặp / dự kiến": f"{current_summary['replicates']} / {planned_reps}",
                    "Trong đó thủ công": current_summary["manual_n"],
                    "AI dùng dự phòng": current_summary["ai_n"],
                    "Xu hướng": trend, "Mức đánh giá": status,
                })
            risk_df = pd.DataFrame(risk_table)
            st.markdown("### Kết quả theo nhóm")
            for result_row in risk_table:
                level_text = str(result_row["Mức đánh giá"])
                if level_text.startswith("Xanh"):
                    level_color, level_icon = "#15803D", "🟢"
                elif level_text.startswith("Vàng"):
                    level_color, level_icon = "#856900", "🟡"
                elif level_text.startswith("Đỏ"):
                    level_color, level_icon = "#B91C1C", "🔴"
                else:
                    level_color, level_icon = "#64748B", "⚪"
                safe_group = html.escape(str(result_row["Mã nhóm"]))
                safe_name = html.escape(str(result_row["Tên nhóm"]))
                safe_status = html.escape(level_text)
                safe_trend = html.escape(str(result_row["Xu hướng"]))
                density_value = result_row["Rệp TB/lá mẫu"]
                density_text = f"{density_value:.2f}" if density_value is not None else "—"
                st.markdown(
                    f"<div style='padding:10px 14px;margin:6px 0;border:1px solid {level_color}55;border-radius:10px;'>"
                    f"<b>{safe_group} · {safe_name}</b> — "
                    f"<span style='color:{level_color};font-weight:800'>{level_icon} {safe_status}</span>"
                    f"<br><span style='color:#64748b'>Mật độ: {density_text} rệp/lá mẫu · Xu hướng: {safe_trend}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            st.dataframe(risk_df, use_container_width=True, hide_index=True)
            st.info("Số thủ công được ưu tiên; nếu để trống thì dùng kết quả AI khi có. Mô hình có thể bỏ sót rệp đen nên cần kiểm tra và nhập số thủ công khi AI nhận diện sai.")
            st.caption("Ngưỡng xanh/vàng/đỏ chỉ có giá trị trong điều kiện lấy mẫu thống nhất (cùng loại lá, góc chụp, đơn vị mẫu và cách đếm). Nếu chưa có hướng dẫn đáng tin cậy, hãy để ngưỡng trống thay vì dùng số tùy ý.")

elif page == "So sánh công thức":
    st.subheader("So sánh công thức theo mức giảm mật độ rệp")
    st.caption("Đánh giá mức giảm số rệp hiện diện; không suy diễn số rệp chết. Số thủ công được ưu tiên; nếu để trống thì dùng kết quả AI đã có.")
    compare_experiments = read_experiments()
    if compare_experiments.empty:
        st.info("Chưa có thí nghiệm để so sánh.")
    else:
        compare_exp_id = st.selectbox(
            "Chọn thí nghiệm", compare_experiments["experiment_id"].tolist(),
            format_func=lambda x: f"{compare_experiments.loc[compare_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {compare_experiments.loc[compare_experiments['experiment_id'] == x, 'crop'].iloc[0]}",
            key="compare_exp_id",
        )
        compare_groups = read_experiment_groups(compare_exp_id)
        compare_times = read_experiment_timepoints(compare_exp_id)
        compare_photos = read_experiment_photos(compare_exp_id)
        if compare_times.empty or compare_groups.empty or compare_photos.empty:
            st.info("Cần có nhóm, mốc thời gian và ảnh đã nhập số đếm thủ công hoặc đã có kết quả AI.")
        else:
            ordered_compare_times = compare_times.sort_values("sort_order").reset_index(drop=True)
            baseline_id = str(ordered_compare_times.iloc[0]["timepoint_id"])
            if len(ordered_compare_times) < 2:
                st.warning("Thí nghiệm cần ít nhất một mốc sau xử lý ngoài T0.")
            else:
                compare_time_id = st.selectbox(
                    "Mốc sau xử lý cần so sánh", ordered_compare_times.iloc[1:]["timepoint_id"].astype(str).tolist(),
                    format_func=lambda x: f"{ordered_compare_times.loc[ordered_compare_times['timepoint_id'].astype(str) == str(x), 'timepoint_code'].iloc[0]} – {ordered_compare_times.loc[ordered_compare_times['timepoint_id'].astype(str) == str(x), 'timepoint_label'].iloc[0]}",
                    key="compare_time_id",
                )
                trend_rows = []
                for group in compare_groups.to_dict("records"):
                    segment = 0
                    for point in ordered_compare_times.to_dict("records"):
                        summary = group_timepoint_summary(compare_photos, group["group_id"], point["timepoint_id"])
                        if summary["n"] == 0:
                            segment += 1
                            continue
                        trend_rows.append({"Nhóm": group["group_code"], "Thời gian": point["time_value"],
                                           "Mốc": point["timepoint_code"], "Rệp TB/lá": summary["mean"],
                                           "Số lá": summary["n"], "Đoạn": segment})
                if trend_rows:
                    st.markdown("#### Mật độ rệp qua các mốc theo dõi")
                    density_line = {
                        "mark": {"type": "line", "point": True},
                        "encoding": {
                            "x": {"field": "Thời gian", "type": "quantitative", "title": f"Thời gian ({ordered_compare_times.iloc[0]['time_unit']})"},
                            "y": {"field": "Rệp TB/lá", "type": "quantitative", "scale": {"zero": True}},
                            "color": {"field": "Nhóm", "type": "nominal"},
                            "detail": {"field": "Đoạn", "type": "nominal"},
                            "tooltip": [{"field": k, "type": t} for k, t in
                                        [("Nhóm", "nominal"), ("Mốc", "nominal"), ("Rệp TB/lá", "quantitative"), ("Số lá", "quantitative")]],
                        },
                    }
                    layers = [density_line]
                    chart_exp = compare_experiments[compare_experiments["experiment_id"] == compare_exp_id].iloc[0]
                    for field, label, color in [
                        ("yellow_threshold_per_leaf", "Ngưỡng vàng", "#856900"),
                        ("red_threshold_per_leaf", "Ngưỡng đỏ", "#B91C1C"),
                    ]:
                        threshold = chart_exp.get(field)
                        if pd.notna(threshold):
                            layers.append({
                                "data": {"values": [{"Ngưỡng": float(threshold), "Mức": label}]},
                                "mark": {"type": "rule", "strokeDash": [5, 4], "color": color},
                                "encoding": {"y": {"field": "Ngưỡng", "type": "quantitative"},
                                             "tooltip": [{"field": "Mức"}, {"field": "Ngưỡng", "type": "quantitative"}]},
                            })
                    st.vega_lite_chart(pd.DataFrame(trend_rows), {"layer": layers}, use_container_width=True)
                controls = compare_groups[compare_groups["group_type"].apply(normalize_group_type) == "Đối chứng"]
                treatments = compare_groups[compare_groups["group_type"].apply(normalize_group_type) == "Xử lý"]
                if controls.empty:
                    st.error("Chưa có nhóm đối chứng không xử lý. Không thể hiệu chỉnh biến động tự nhiên của quần thể rệp.")
                else:
                    if len(controls) > 1:
                        control_id = st.selectbox(
                            "Chọn nhóm đối chứng không xử lý dùng để hiệu chỉnh",
                            controls["group_id"].astype(str).tolist(),
                            format_func=lambda x: f"{controls.loc[controls['group_id'].astype(str) == str(x), 'group_code'].iloc[0]} – {controls.loc[controls['group_id'].astype(str) == str(x), 'group_name'].iloc[0]}",
                            key="compare_control_group_id",
                        )
                        control = controls[controls["group_id"].astype(str) == str(control_id)].iloc[0]
                    else:
                        control = controls.iloc[0]
                        st.caption(f"Nhóm đối chứng dùng để hiệu chỉnh: {control['group_code']} – {control['group_name']}")
                    control_samples_t0 = sample_count_table(compare_photos, str(control["group_id"]), baseline_id)
                    control_samples_now = sample_count_table(compare_photos, str(control["group_id"]), str(compare_time_id))
                    c0 = float(control_samples_t0["count_used"].mean()) if not control_samples_t0.empty else None
                    cn = float(control_samples_now["count_used"].mean()) if not control_samples_now.empty else None
                    control_planned = int(pd.to_numeric(pd.Series([control.get("planned_replicates")]), errors="coerce").fillna(0).iloc[0])
                    control_reps_t0 = int(control_samples_t0["replicate_no"].nunique()) if not control_samples_t0.empty else 0
                    control_reps_now = int(control_samples_now["replicate_no"].nunique()) if not control_samples_now.empty else 0
                    control_coverage_ok = control_reps_t0 >= control_planned and control_reps_now >= control_planned and control_planned > 0

                    rows = []
                    rank_eligible = []
                    for group in treatments.to_dict("records"):
                        t0s = group_timepoint_summary(compare_photos, str(group["group_id"]), baseline_id)
                        tns = group_timepoint_summary(compare_photos, str(group["group_id"]), str(compare_time_id))
                        reduction = henderson_tilton_reduction(t0s["mean"], tns["mean"], c0, cn)
                        raw_reduction = None
                        if t0s["mean"] is not None and t0s["mean"] > 0 and tns["mean"] is not None:
                            raw_reduction = (1 - tns["mean"] / t0s["mean"]) * 100.0
                        planned = int(pd.to_numeric(pd.Series([group.get("planned_replicates")]), errors="coerce").fillna(0).iloc[0])
                        reps_ok = t0s["replicates"] >= planned and tns["replicates"] >= planned and planned > 0
                        row = {
                            "Mã nhóm": group["group_code"],
                            "Công thức": display_text(group.get("formula"), display_text(group.get("group_name"))),
                            "Tỷ lệ/phiên bản": display_text(group.get("ratio"), ""),
                            "Liều/nồng độ đã thử": display_text(group.get("application_rate")),
                            "Cách áp dụng đã thử": display_text(group.get("application_method")),
                            "Lịch áp dụng đã thử": display_text(group.get("application_interval")),
                            "Rệp TB T0/lá mẫu": round(t0s["mean"], 2) if t0s["mean"] is not None else None,
                            "Rệp TB hiện tại/lá mẫu": round(tns["mean"], 2) if tns["mean"] is not None else None,
                            "SD T0 / hiện tại": f"{t0s['sd']:.2f} / {tns['sd']:.2f}" if t0s["sd"] is not None and tns["sd"] is not None else "Chưa đủ mẫu tính SD",
                            "Chênh lệch TB (T0 - hiện tại)": round(t0s["mean"] - tns["mean"], 2) if t0s["mean"] is not None and tns["mean"] is not None else None,
                            "Mẫu lá T0 / hiện tại": f"{t0s['n']} / {tns['n']}",
                            "Lần lặp T0 / hiện tại": f"{t0s['replicates']} / {tns['replicates']}",
                            "Số lần lặp dự kiến": planned,
                            "Đủ lần lặp": "Có" if reps_ok else "Chưa",
                            "Giảm trong nhóm (%)": round(raw_reduction, 2) if raw_reduction is not None else None,
                            "Giảm hiệu chỉnh theo đối chứng (%)": round(reduction, 2) if reduction is not None else None,
                        }
                        rows.append(row)
                        if reps_ok and control_coverage_ok and reduction is not None:
                            rank_eligible.append(row)
                    compare_result = pd.DataFrame(rows)
                    st.markdown("#### Kết quả so sánh")
                    if not compare_result.empty:
                        effect_col = "Giảm hiệu chỉnh theo đối chứng (%)"
                        effects = compare_result.dropna(subset=[effect_col])
                        if not effects.empty:
                            st.markdown("#### Mức giảm mật độ hiệu chỉnh ở mốc đã chọn")
                            st.bar_chart(effects.set_index("Mã nhóm")[[effect_col]])
                            st.caption("Mỗi cột là một nhóm xử lý. Giá trị âm thể hiện diễn biến kém hơn đối chứng. Xem số lần lặp ở bảng bên dưới.")
                        st.dataframe(compare_result, use_container_width=True, hide_index=True)
                    if c0 is not None and cn is not None:
                        st.caption(f"Đối chứng gộp: T0 = {c0:.2f}; mốc đang chọn = {cn:.2f} rệp/lá mẫu. Số lần lặp đối chứng: {control_reps_t0} / {control_reps_now} (dự kiến ít nhất {control_planned}).")
                    else:
                        st.warning("Thiếu số đếm đối chứng ở T0 hoặc mốc hiện tại; chưa thể hiệu chỉnh mức giảm.")
                    if not control_coverage_ok:
                        st.warning("Đối chứng chưa đủ số lần lặp dự kiến ở cả hai mốc. Chưa xếp hạng công thức.")
                    if rank_eligible:
                        best = sorted(rank_eligible, key=lambda r: r["Giảm hiệu chỉnh theo đối chứng (%)"], reverse=True)[0]
                        st.success(f"Ứng viên có mức giảm hiệu chỉnh cao nhất trong dữ liệu hiện có: {best['Mã nhóm']} – {best['Công thức']} ({best['Giảm hiệu chỉnh theo đối chứng (%)']:.1f}%). Đây chưa phải kết luận tối ưu cuối cùng; cần xem độ biến động và kiểm định thống kê.")
                        st.info("Thông tin liều, cách áp dụng và lịch áp dụng trong bảng là quy trình đã được nhập cho nhóm thí nghiệm; AgriAI không tự suy ra hoặc khuyến nghị liều mới.")
                    else:
                        st.info("Chưa đủ dữ liệu để xếp hạng có điều kiện. Cần đủ số lần lặp ở T0, mốc sau xử lý và nhóm đối chứng; các giá trị trung bình mẫu phải cho phép tính công thức.")
                    st.caption("Một mẫu được xác định bằng tổ hợp lần lặp + mã cây + mã lá trong cùng nhóm và mốc. Nhiều ảnh của cùng lá được gộp thành một mẫu; hệ thống ưu tiên số đếm thủ công nếu có. Giá trị hiệu chỉnh > 0 biểu thị giảm tương đối so với đối chứng; < 0 biểu thị diễn biến kém hơn đối chứng.")
# -----------------------------------------------------------------------------
# PAGE 6 – DATA, EXPORT & BACKUP
# -----------------------------------------------------------------------------
elif page == "Dữ liệu & sao lưu":
    st.subheader("Dữ liệu, dọn dữ liệu và sao lưu")
    tab_data, tab_cleanup, tab_backup = st.tabs(["Xuất dữ liệu", "Dọn dữ liệu không cần thiết", "Sao lưu / khôi phục"])

    with tab_data:
        current_experiments = read_experiments()
        current_photos = read_experiment_photos()
        st.markdown("#### Hồ sơ thí nghiệm và ảnh")
        st.metric("Thí nghiệm", len(current_experiments))
        st.metric("Hồ sơ ảnh", len(current_photos))
        if not current_experiments.empty:
            st.dataframe(current_experiments[[c for c in ["experiment_code", "experiment_name", "crop", "aphid_species", "start_date", "status"] if c in current_experiments.columns]], use_container_width=True, hide_index=True)
            st.download_button("Tải danh sách thí nghiệm CSV", current_experiments.to_csv(index=False).encode("utf-8-sig"), "agriai_experiments.csv", "text/csv")
        if not current_photos.empty:
            export_photos = add_count_source_columns(current_photos)
            display = [c for c in ["experiment_code", "group_code", "group_type", "timepoint_code", "timepoint_label", "replicate_no", "plant_code", "leaf_code", "original_filename", "analysis_status", "ai_aphid_count", "ai_count_approved", "manual_aphid_count", "count_used", "count_source_used", "ai_confidence", "ai_note"] if c in export_photos.columns]
            st.dataframe(export_photos[display], use_container_width=True, hide_index=True)
            csv_cols = [c for c in export_photos.columns if c not in {"image_path", "annotated_image_path", "leaf_damage_pct"}]
            st.download_button("Tải danh mục hồ sơ ảnh CSV", export_photos[csv_cols].to_csv(index=False).encode("utf-8-sig"), "agriai_experiment_photos.csv", "text/csv")
        legacy = read_data()
        if not legacy.empty:
            st.markdown("#### Dữ liệu nhập theo cấu trúc cũ (lưu trữ, không dùng cho đánh giá mới)")
            st.caption("Các bản ghi này dùng trường sống/chết nên không được trộn vào chỉ số giảm mật độ rệp hiện diện.")
            st.dataframe(legacy.drop(columns=["record_id"]), use_container_width=True, hide_index=True)
            st.download_button("Tải dữ liệu cũ CSV", legacy.to_csv(index=False).encode("utf-8-sig"), "agriai_legacy_observations.csv", "text/csv")

    with tab_cleanup:
        st.warning("Các thao tác xóa dưới đây không thể hoàn tác. Hãy tạo và tải ZIP sao lưu trước khi xóa dữ liệu nghiên cứu.")
        with db_connect() as conn:
            demo_count = int(conn.execute("SELECT COUNT(*) FROM observations WHERE source = 'demo'").fetchone()[0])
            old_obs_count = int(conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
            old_ai_count = int(conn.execute("SELECT COUNT(*) FROM photo_analyses").fetchone()[0])
            exp_count = int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
            exp_photo_count = int(conn.execute("SELECT COUNT(*) FROM experiment_photos").fetchone()[0])
        counts = st.columns(5)
        counts[0].metric("Thí nghiệm", exp_count)
        counts[1].metric("Ảnh hồ sơ mới", exp_photo_count)
        counts[2].metric("Bản ghi demo cũ", demo_count)
        counts[3].metric("Số liệu cũ", old_obs_count)
        counts[4].metric("Ảnh AI độc lập cũ", old_ai_count)

        st.markdown("#### Xóa toàn bộ thí nghiệm và ảnh theo thí nghiệm")
        st.caption("Thao tác này xóa tất cả thí nghiệm hiện tại, các nhóm, mốc thời gian, hồ sơ ảnh và ảnh đã lưu của hệ thống mới. Không xóa bảng dữ liệu cũ photo_analyses/observations.")
        if exp_count:
            confirm_all_experiments = st.text_input("Nhập XOA-TOAN-BO-THI-NGHIEM để xác nhận", key="confirm_delete_all_experiments")
            if st.button("Xóa toàn bộ thí nghiệm và ảnh", disabled=(confirm_all_experiments != "XOA-TOAN-BO-THI-NGHIEM"), type="secondary"):
                removed_experiments = delete_all_experiments()
                st.success(f"Đã xóa {removed_experiments} thí nghiệm và hồ sơ ảnh liên quan.")
                st.rerun()
        else:
            st.info("Không có thí nghiệm hiện tại để xóa.")

        st.divider()
        st.markdown("#### Xóa dữ liệu minh họa")
        if demo_count:
            confirm_demo = st.checkbox(f"Tôi xác nhận xóa {demo_count} bản ghi có source='demo'.", key="confirm_delete_demo")
            if st.button("Xóa dữ liệu minh họa", disabled=not confirm_demo, key="delete_demo_now"):
                clear_demo_data()
                st.success("Đã xóa các bản ghi minh họa; dữ liệu thí nghiệm mới không bị ảnh hưởng.")
                st.rerun()
        else:
            st.success("Không có bản ghi minh họa trong bảng số liệu cũ.")

        st.divider()
        st.markdown("#### Xóa từng bản ghi số liệu cũ")
        old_observations = read_data()
        if old_observations.empty:
            st.info("Không còn bản ghi số liệu cũ.")
        else:
            old_ids = old_observations["record_id"].astype(str).tolist()
            old_selected = st.selectbox("Chọn bản ghi cũ", old_ids, format_func=lambda rid: (lambda r: f"{r['plant']} · {r['formula']} · {r['time_hours']} giờ · {r['source']}")(old_observations[old_observations["record_id"].astype(str) == rid].iloc[0]), key="delete_old_observation_id")
            confirm_old = st.checkbox("Xác nhận xóa bản ghi số liệu cũ đã chọn", key="confirm_delete_old_observation")
            if st.button("Xóa bản ghi cũ đã chọn", disabled=not confirm_old):
                delete_observation(old_selected)
                st.success("Đã xóa bản ghi cũ.")
                st.rerun()

        st.divider()
        st.markdown("#### Xóa kho ảnh AI độc lập của phiên bản cũ")
        st.caption("Chỉ áp dụng bảng photo_analyses cũ. Không xóa ảnh trong hồ sơ experiment_photos của hệ thống mới.")
        if old_ai_count:
            confirm_old_ai = st.checkbox(f"Tôi hiểu thao tác này sẽ xóa {old_ai_count} bản ghi ảnh AI độc lập cũ.", key="confirm_delete_old_ai")
            if st.button("Xóa toàn bộ ảnh AI độc lập cũ", disabled=not confirm_old_ai, type="secondary"):
                removed = delete_all_legacy_photo_analyses()
                st.success(f"Đã xóa {removed} bản ghi ảnh AI độc lập cũ.")
                st.rerun()
        else:
            st.info("Không có bản ghi ảnh AI độc lập cũ.")

        st.divider()
        st.markdown("#### Xóa toàn bộ dữ liệu nhập theo cấu trúc cũ")
        st.caption("Chỉ dùng khi bạn chắc chắn không cần giữ bảng observations cũ. Chức năng này không xóa thí nghiệm và ảnh ở hệ thống mới.")
        if old_obs_count:
            confirm_all_old = st.text_input("Nhập XOA-DU-LIEU-CU để xác nhận", key="confirm_delete_all_old_obs")
            if st.button("Xóa toàn bộ số liệu cấu trúc cũ", disabled=(confirm_all_old != "XOA-DU-LIEU-CU"), type="secondary"):
                removed = delete_all_legacy_observations()
                st.success(f"Đã xóa {removed} bản ghi số liệu cũ.")
                st.rerun()

    with tab_backup:
        st.markdown("**Tạo bản sao lưu**")
        st.caption("Bản sao lưu gồm cơ sở dữ liệu SQLite, ảnh trong uploads và tệp trong weights. Tải ZIP về thiết bị để giữ bản sao ngoài Streamlit Cloud.")
        st.warning("Lưu trữ cục bộ trên Streamlit Community Cloud không được bảo đảm tồn tại sau khi khởi động lại hoặc triển khai lại. Hãy tải ZIP định kỳ.")
        if st.button("Tạo gói sao lưu ZIP", type="primary"):
            st.session_state["backup_bytes"] = backup_zip_bytes()
        if "backup_bytes" in st.session_state:
            st.download_button("Tải bản sao lưu AgriAI", st.session_state["backup_bytes"], f"AgriAI_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.zip", "application/zip")
        st.divider()
        st.markdown("**Khôi phục từ gói sao lưu ZIP**")
        st.warning("Khôi phục ZIP sẽ thay thế cơ sở dữ liệu, ảnh và thư mục weights hiện tại. Hãy tải một bản sao lưu mới trước khi khôi phục.")
        restore_upload = st.file_uploader("Chọn file AgriAI_backup.zip", type=["zip"], key="restore_zip_upload")
        restore_confirm = st.checkbox("Tôi xác nhận thay dữ liệu hiện tại bằng bản sao lưu đã chọn.", key="restore_confirm")
        if restore_upload is not None:
            st.caption(f"Tệp đã chọn: {restore_upload.name} · {restore_upload.size / (1024 * 1024):.2f} MB")
        if st.button("Khôi phục dữ liệu từ ZIP", type="primary", disabled=(restore_upload is None or not restore_confirm)):
            try:
                result = restore_backup_zip(restore_upload.getvalue())
                init_db()
                st.cache_resource.clear()
                st.session_state.pop("backup_bytes", None)
                st.success(f"Đã khôi phục thành công. Kiểm tra được {result['database_tables']} bảng và {result['restored_files']} tệp trong gói.")
                st.rerun()
            except Exception as exc:
                st.error(f"Không thể khôi phục gói ZIP: {exc}")
