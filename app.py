import joblib, streamlit as st

model = joblib.load("model_india.joblib")
st.title("Scam SMS Detector")
msg = st.text_area("Paste a message")

if msg.strip():
    p = model.predict_proba([msg])[0][list(model.classes_).index("spam")]
    st.metric("Scam score", f"{p:.0%}")
    if p > 0.5:
        st.error("Likely scam. Don't click links or share OTPs.")
    else:
        st.success("No scam pattern found. Still verify the sender.")
if msg.strip():
    vec = model[:-1].transform([msg]).tocoo()
    names = model[:-1].get_feature_names_out()
    weights = model[-1].coef_[0]
    hits = sorted(((v * weights[i], names[i].split("__")[1])
                   for i, v in zip(vec.col, vec.data)
                   if names[i].startswith("tfidfvectorizer-1__")), reverse=True)
    top = [word for score, word in hits[:5] if score > 0]
    if top:
        st.write("Words pushing toward scam:", ", ".join(top))
    if "http" in msg.lower() or "www." in msg.lower():
        st.warning("Contains a link. Open the company's app or site yourself instead.")