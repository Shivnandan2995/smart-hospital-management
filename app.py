"""
Smart Hospital Management System (Python / Streamlit version)

Features: dashboard, AI risk assessment + admission, patient list,
appointments, and ML model details.
Demo only - the model is trained on synthetic data and is NOT for clinical use.

Run:  streamlit run app.py
"""
import sqlite3
from datetime import datetime, date, time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------ config
TOTAL_BEDS = 20
DB_PATH = "hospital.db"
DOCTORS = [
    "Dr. Rao (Cardiology)",
    "Dr. Smith (General)",
    "Dr. Chen (Endocrinology)",
    "Dr. Patel (Emergency)",
]
FEATURES = ["Age", "Systolic BP", "Glucose", "BMI", "Heart rate", "Smoker", "Prior admits"]

st.set_page_config(page_title="Smart Hospital Management System", page_icon="🏥", layout="wide")


# ------------------------------------------------------------------ database
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS patients (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   name TEXT NOT NULL, age INTEGER, risk REAL,
                   level TEXT, admitted TEXT)"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS appointments (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   patient TEXT NOT NULL, doctor TEXT NOT NULL, slot TEXT NOT NULL)"""
        )


def query(sql, params=()):
    with db() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def execute(sql, params=()):
    with db() as conn:
        conn.execute(sql, params)


# ------------------------------------------------------------------ ML model
def normalise(X):
    """Scale raw features: [age, sbp, glucose, bmi, hr, smoker, prior admits]."""
    X = np.asarray(X, dtype=float)
    return np.column_stack(
        [
            X[:, 0] / 50 - 1,
            (X[:, 1] - 120) / 30,
            (X[:, 2] - 100) / 40,
            (X[:, 3] - 25) / 8,
            (X[:, 4] - 75) / 20,
            X[:, 5],
            (X[:, 6] - 1) / 2,
        ]
    )


def generate_data(n=1500, seed=7):
    """Synthetic patient records with a hidden 'true' risk relationship."""
    rng = np.random.default_rng(seed)
    raw = np.column_stack(
        [
            np.clip(rng.normal(55, 17, n), 18, 95),
            rng.normal(120, 18, n),
            rng.normal(105, 30, n),
            rng.normal(26, 5, n),
            rng.normal(76, 11, n),
            (rng.random(n) < 0.25).astype(int),
            np.maximum(0, np.round(rng.normal(1, 1.2, n))),
        ]
    )
    true_w = np.array([1.1, 0.9, 0.8, 0.5, 0.5, 0.7, 0.9])
    z = normalise(raw) @ true_w - 0.5
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return raw, y


@st.cache_resource
def train_model():
    raw, y = generate_data()
    X = normalise(raw)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    # Very large C ~ no regularisation, matching the original gradient-descent model
    model = LogisticRegression(C=1e6, max_iter=1000).fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te))
    return model, acc, len(X_te)


def predict_risk(model, values):
    return float(model.predict_proba(normalise([values]))[0, 1])


def risk_level(p):
    return "High" if p >= 0.65 else "Medium" if p >= 0.35 else "Low"


TRIAGE = {
    "High": "Priority 1: immediate physician review, ICU/monitored bed.",
    "Medium": "Priority 2: assessment within 1 hour, ward bed.",
    "Low": "Priority 3: routine care, outpatient follow-up.",
}
LEVEL_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}


# ------------------------------------------------------------------ pages
def page_dashboard():
    patients = query("SELECT * FROM patients")
    appts = query("SELECT id FROM appointments")
    n = len(patients)
    counts = {lvl: sum(p["level"] == lvl for p in patients) for lvl in ("High", "Medium", "Low")}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", n)
    c2.metric("High risk", counts["High"])
    c3.metric("Beds free", TOTAL_BEDS - n)
    c4.metric("Appointments", len(appts))

    st.subheader("Bed occupancy")
    beds = ["🟥" if i < n else "🟩" for i in range(TOTAL_BEDS)]
    for i in range(0, TOTAL_BEDS, 10):
        st.write("".join(beds[i : i + 10]))

    st.subheader("Risk distribution")
    for lvl in ("High", "Medium", "Low"):
        st.caption(f"{LEVEL_ICON[lvl]} {lvl} ({counts[lvl]})")
        st.progress(counts[lvl] / n if n else 0.0)


def page_risk(model):
    st.subheader("AI risk assessment & admission")
    with st.form("risk_form"):
        name = st.text_input("Name", placeholder="Patient name")
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age", 0, 120, 55)
        sbp = c2.number_input("Systolic BP", 50, 260, 130)
        glu = c3.number_input("Glucose (mg/dL)", 30, 600, 110)
        bmi = c4.number_input("BMI", 10.0, 70.0, 27.0)
        c5, c6, c7 = st.columns(3)
        hr = c5.number_input("Heart rate", 30, 220, 80)
        pri = c6.number_input("Prior admissions", 0, 30, 1)
        smk = c7.selectbox("Smoker", ["No", "Yes"])
        submitted = st.form_submit_button("Predict risk")

    if submitted:
        values = [age, sbp, glu, bmi, hr, 1 if smk == "Yes" else 0, pri]
        p = predict_risk(model, values)
        st.session_state["last"] = {"name": name.strip(), "age": int(age), "p": p, "level": risk_level(p)}

    last = st.session_state.get("last")
    if last:
        st.markdown(f"### Predicted risk: {last['p'] * 100:.1f}% {LEVEL_ICON[last['level']]} {last['level']}")
        st.progress(min(last["p"], 1.0))
        st.info(TRIAGE[last["level"]])
        if st.button("Admit patient"):
            current = query("SELECT COUNT(*) AS c FROM patients")[0]["c"]
            if current >= TOTAL_BEDS:
                st.error("No beds available")
            else:
                name = last["name"] or f"Patient {current + 1}"
                execute(
                    "INSERT INTO patients (name, age, risk, level, admitted) VALUES (?,?,?,?,?)",
                    (name, last["age"], last["p"], last["level"], datetime.now().strftime("%Y-%m-%d %H:%M")),
                )
                st.session_state.pop("last")
                st.success(f"{name} admitted.")
                st.rerun()


def page_patients():
    st.subheader("Admitted patients")
    patients = query("SELECT * FROM patients ORDER BY id")
    if not patients:
        st.caption("No admitted patients yet. Use Risk & Admit.")
        return
    header = st.columns([3, 1, 1, 1.5, 2.5, 1.5])
    for col, title in zip(header, ["Name", "Age", "Risk", "Level", "Admitted", ""]):
        col.markdown(f"**{title}**")
    for p in patients:
        cols = st.columns([3, 1, 1, 1.5, 2.5, 1.5])
        cols[0].write(p["name"])
        cols[1].write(p["age"])
        cols[2].write(f"{p['risk'] * 100:.0f}%")
        cols[3].write(f"{LEVEL_ICON[p['level']]} {p['level']}")
        cols[4].write(p["admitted"])
        if cols[5].button("Discharge", key=f"dis{p['id']}"):
            execute("DELETE FROM patients WHERE id = ?", (p["id"],))
            st.rerun()


def page_appointments():
    st.subheader("Book appointment")
    with st.form("appt_form", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns(4)
        patient = c1.text_input("Patient")
        doctor = c2.selectbox("Doctor", DOCTORS)
        d = c3.date_input("Date", date.today())
        t = c4.time_input("Time", time(9, 0))
        if st.form_submit_button("Book"):
            if patient.strip():
                slot = datetime.combine(d, t).strftime("%Y-%m-%d %H:%M")
                execute(
                    "INSERT INTO appointments (patient, doctor, slot) VALUES (?,?,?)",
                    (patient.strip(), doctor, slot),
                )
                st.rerun()
            else:
                st.warning("Enter the patient's name.")

    st.subheader("Upcoming")
    appts = query("SELECT * FROM appointments ORDER BY slot")
    if not appts:
        st.caption("No appointments booked.")
        return
    for a in appts:
        cols = st.columns([3, 3, 2.5, 1.5])
        cols[0].write(a["patient"])
        cols[1].write(a["doctor"])
        cols[2].write(a["slot"])
        if cols[3].button("Cancel", key=f"cx{a['id']}"):
            execute("DELETE FROM appointments WHERE id = ?", (a["id"],))
            st.rerun()


def page_model(model, acc, n_test):
    st.subheader("Model details")
    st.caption(
        "Logistic regression (scikit-learn) trained on 1,500 synthetic patient records "
        "with an 80/20 split. Demo only, not for clinical use."
    )
    st.metric("Test accuracy", f"{acc * 100:.1f}%", help=f"Measured on {n_test} held-out records")
    weights = pd.Series(model.coef_[0], index=FEATURES, name="Weight")
    st.bar_chart(weights)
    st.dataframe(weights.round(2).to_frame(), use_container_width=True)


# ------------------------------------------------------------------ main
def main():
    init_db()
    model, acc, n_test = train_model()

    st.title("🏥 Smart Hospital Management System")
    tabs = st.tabs(["Dashboard", "Risk & Admit", "Patients", "Appointments", "ML Model"])
    with tabs[0]:
        page_dashboard()
    with tabs[1]:
        page_risk(model)
    with tabs[2]:
        page_patients()
    with tabs[3]:
        page_appointments()
    with tabs[4]:
        page_model(model, acc, n_test)


main()
