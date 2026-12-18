"""
Streamlit web interface.

Run from the project root (backend must already be running):
    streamlit run frontend/app.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402

API = config.BACKEND_URL
STATUS_UI = {
    "match": ("success", "✅ Match found"),
    "possible_match": ("warning", "⚠️ Possible match - needs manual verification"),
    "no_match": ("error", "❌ No match in the database"),
}

st.set_page_config(page_title="Missing Person AI", page_icon="🔍", layout="wide")


def api_get(path, **params):
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


@st.cache_data(ttl=600, show_spinner=False)
def person_image(person_id: int):
    try:
        r = requests.get(f"{API}/persons/{person_id}/image", timeout=15)
        return r.content if r.ok else None
    except requests.RequestException:
        return None


def show_quality(q: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Quality score", f"{q['score']:.2f}")
    c2.metric("Face size (px)", q["face_size"])
    c3.metric("Sharpness", f"{q['blur']:.0f}")
    c4.metric("Yaw (°)", "-" if q["yaw"] is None else f"{q['yaw']:.0f}")
    for w in q.get("warnings", []):
        st.caption(f"⚠️ {w}")


# ----------------------------------------------------------------- header
st.title("🔍 Missing Person Identification System")
st.caption("Face detection (RetinaFace) → embedding (ArcFace, 512-d) → "
           "cosine-similarity search with quality-aware decision")

health = api_get("/health")
if health is None:
    st.error(f"Backend is not reachable at {API}. Start it with "
             "`uvicorn backend.main:app --reload`.")
    st.stop()

tab_dash, tab_search, tab_register, tab_history, tab_eval = st.tabs(
    ["📊 Dashboard", "🔎 Search", "➕ Register", "🕒 History", "📈 Evaluation"])

# ----------------------------------------------------------------- dashboard
with tab_dash:
    stats = api_get("/dashboard") or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Registered persons", stats.get("total_registered", 0))
    c2.metric("Gallery photos", stats.get("total_photos", 0))
    c3.metric("Total searches", stats.get("total_searches", 0))
    c4.metric("Confirmed matches", stats.get("total_matches", 0))
    c5.metric("Avg. search time", f"{stats.get('avg_latency_ms') or 0:.0f} ms")

    st.subheader("Registered persons")
    q = st.text_input("Filter by name", "")
    persons = (api_get("/persons", q=q, limit=50) or {}).get("persons", [])
    if persons:
        st.dataframe(pd.DataFrame(persons), use_container_width=True, hide_index=True)
    else:
        st.info("No persons registered yet.")

# ----------------------------------------------------------------- search
with tab_search:
    left, right = st.columns([1, 2])
    with left:
        upload = st.file_uploader("Upload a photo of the person",
                                  type=["jpg", "jpeg", "png"], key="search_upload")
        top_k = st.slider("Number of candidates", 1, 10, config.TOP_K)
        if upload:
            st.image(upload, caption="Query image", width=260)
        run = st.button("Search", type="primary", disabled=upload is None)

    with right:
        if run and upload:
            with st.spinner("Detecting face and searching..."):
                r = requests.post(f"{API}/search",
                                  files={"file": (upload.name, upload.getvalue())},
                                  data={"top_k": top_k}, timeout=120)
            if not r.ok:
                st.error(r.json().get("detail", "Request failed"))
            else:
                res = r.json()
                if res["status"] == "error":
                    st.error(res["message"])
                else:
                    kind, text = STATUS_UI[res["status"]]
                    getattr(st, kind)(f"{text}  ·  searched in {res['latency_ms']:.0f} ms")
                    with st.expander("Query face quality", expanded=bool(res["quality"]["warnings"])):
                        show_quality(res["quality"])

                    st.subheader("Top candidates")
                    for rank, m in enumerate(res["matches"], start=1):
                        c_img, c_info = st.columns([1, 3])
                        img = person_image(m["id"])
                        if img:
                            c_img.image(img, width=140)
                        else:
                            c_img.caption("image not available")
                        c_info.markdown(f"**#{rank} {m['name'].replace('_', ' ')}**")
                        c_info.progress(max(0.0, min(1.0, m["score"])),
                                        text=f"Similarity {m['score']:.3f}  ·  {m['photos']} photo(s)")
                        details = api_get(f"/persons/{m['id']}") or {}
                        extra = {k: details.get(k) for k in
                                 ("age", "gender", "last_seen_location", "contact")
                                 if details.get(k)}
                        if extra:
                            c_info.caption(" · ".join(f"{k.replace('_', ' ')}: {v}"
                                                      for k, v in extra.items()))
                        st.divider()

# ----------------------------------------------------------------- register
with tab_register:
    with st.form("register_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        name = c1.text_input("Full name *")
        age = c2.number_input("Age", min_value=0, max_value=120, value=0)
        gender = c1.selectbox("Gender", ["", "Female", "Male", "Other"])
        location = c2.text_input("Last seen location")
        contact = c1.text_input("Contact (family / police station)")
        notes = c2.text_area("Notes", height=80)
        photo = st.file_uploader("Clear frontal photo *", type=["jpg", "jpeg", "png"])
        submitted = st.form_submit_button("Register", type="primary")

    if submitted:
        if not name or not photo:
            st.error("Name and photo are required.")
        else:
            data = {"name": name, "gender": gender or None,
                    "last_seen_location": location or None,
                    "contact": contact or None, "notes": notes or None}
            if age:
                data["age"] = int(age)
            r = requests.post(f"{API}/register",
                              files={"file": (photo.name, photo.getvalue())},
                              data={k: v for k, v in data.items() if v is not None},
                              timeout=120)
            if r.ok:
                res = r.json()
                st.success(f"{res['name']} registered (id {res['id']}).")
                show_quality(res["quality"])
                if res["quality"]["score"] < config.LOW_QUALITY_SCORE:
                    st.warning("Low-quality photo. Adding a clearer photo of the same "
                               "person will improve future matches.")
            else:
                st.error(r.json().get("detail", "Registration failed"))

# ----------------------------------------------------------------- history
with tab_history:
    hist = (api_get("/history") or {}).get("history", [])
    if hist:
        df = pd.DataFrame(hist)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.bar_chart(df["status"].value_counts())
    else:
        st.info("No searches yet.")

# ----------------------------------------------------------------- evaluation
with tab_eval:
    metrics_file = config.RESULTS_DIR / "metrics.json"
    if not metrics_file.exists():
        st.info("Run `python -m scripts.evaluate` to generate evaluation results.")
    else:
        m = json.loads(metrics_file.read_text())
        v, ident = m.get("verification", {}), m.get("identification", {})
        st.subheader("Verification (same person or not?)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{v.get('accuracy', 0) * 100:.2f}%")
        c2.metric("AUC", f"{v.get('auc', 0):.4f}")
        c3.metric("EER", f"{v.get('eer', 0) * 100:.2f}%")
        c4.metric("Best threshold", f"{v.get('best_threshold', 0):.3f}")
        if ident:
            st.subheader("Identification (search in gallery)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Rank-1", f"{ident.get('rank1', 0) * 100:.2f}%")
            c2.metric("Rank-5", f"{ident.get('rank5', 0) * 100:.2f}%")
            c3.metric("Probes", ident.get("num_probes", 0))
        cols = st.columns(2)
        for i, fig in enumerate(["roc_curve.png", "score_distribution.png",
                                 "quality_vs_accuracy.png", "cmc_curve.png"]):
            p = config.RESULTS_DIR / fig
            if p.exists():
                cols[i % 2].image(str(p), use_container_width=True)
