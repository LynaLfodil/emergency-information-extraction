import os, sys
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    from src.priority import PRIORITY_MAP
except Exception:
    PRIORITY_MAP = {
        "requests_or_urgent_needs": "high", "injured_or_dead_people": "high",
        "missing_or_found_people": "high", "displaced_people_and_evacuations": "high",
        "infrastructure_and_utility_damage": "normal", "caution_and_advice": "normal",
        "rescue_volunteering_or_donation_effort": "normal",
        "other_relevant_information": "normal", "sympathy_and_support": "normal",
        "not_humanitarian": "normal",
    }

MODELS = {
    "DistilBERT": "results/distilbert_test_predictions.csv",
    "SVM (TF-IDF)": "results/svm_test_predictions.csv",
}

st.set_page_config(page_title="Crisis Message Dashboard", layout="wide")
st.title("Crisis Message Dashboard")
st.caption("Incoming messages are classified into a humanitarian category and "
           "ranked by priority (high first), then by model confidence.")

@st.cache_data
def load(path):
    d = pd.read_csv(os.path.join(ROOT, path))
    d["priority"] = d["predicted_label"].map(PRIORITY_MAP)
    return d

if "seed" not in st.session_state:
    st.session_state.seed = 0

def new_batch():
    st.session_state.seed += 1

# ---------- Sidebar ----------
st.sidebar.header("Controls")
model = st.sidebar.selectbox("Model", list(MODELS))
n = st.sidebar.slider("Messages in the incoming batch", 20, 500, 50, step=10)
st.sidebar.button("Load a new batch of messages", on_click=new_batch)

df = load(MODELS[model])
events = ["All"] + sorted(df["event"].unique())
event = st.sidebar.selectbox("Event", events)
prio_filter = st.sidebar.radio("Show priority", ["All", "high", "normal"])
min_conf = st.sidebar.slider("Minimum confidence", 0.0, 1.0, 0.0, step=0.05)

# ---------- Incoming batch ----------
pool = df if event == "All" else df[df["event"] == event]
batch = pool.sample(min(n, len(pool)), random_state=st.session_state.seed).copy()

# ---------- Filters and sorting: high first, then confidence ----------
if prio_filter != "All":
    batch = batch[batch["priority"] == prio_filter]
batch = batch[batch["confidence"] >= min_conf]
batch["rank"] = batch["priority"].map({"high": 0, "normal": 1})
batch = batch.sort_values(["rank", "confidence"], ascending=[True, False])
batch["Priority"] = batch["priority"].map({"high": "🔴 HIGH", "normal": "🟢 normal"})

# ---------- Summary ----------
c1, c2, c3 = st.columns(3)
c1.metric("Messages shown", len(batch))
c2.metric("High priority", int((batch["priority"] == "high").sum()))
c3.metric("Normal priority", int((batch["priority"] == "normal").sum()))

# ---------- Table ----------
view = batch[["Priority", "tweet_text", "predicted_label", "confidence", "event"]]
view = view.rename(columns={"tweet_text": "Message",
                            "predicted_label": "Predicted category",
                            "confidence": "Confidence", "event": "Event"})
st.dataframe(
    view, use_container_width=True, hide_index=True, height=600,
    column_config={
        "Confidence": st.column_config.ProgressColumn(
            "Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
        "Message": st.column_config.TextColumn("Message", width="large"),
    },
)
