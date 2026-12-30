import joblib
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline,make_union
from sklearn.metrics import classification_report


df = load_dataset("ucirvine/sms_spam",split="train").to_pandas()
df = df.drop_duplicates("sms")
df["label"] = df.label.map({0: "ham", 1: "spam"})

Xtr, Xte, ytr, yte = train_test_split(
    df.sms, df.label, test_size=0.2, stratify=df.label, random_state=42)

words = "free|win|won|prize|cash|urgent|claim"
rule = Xte.str.lower().str.contains(rf"\b(?:{words})\b").map({True: "spam", False: "ham"})
print("BASELINE\n", classification_report(yte, rule))

model = make_pipeline(
    make_union(TfidfVectorizer(ngram_range=(1, 2)),
               TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    LogisticRegression(class_weight="balanced", max_iter=1000))
model.fit(Xtr, ytr)
pred = model.predict(Xte)
print("MODEL\n", classification_report(yte, pred))

for text, true, p in zip(Xte, yte, pred):
    if true != p:
        print(f"true={true} pred={p}: {text}")

joblib.dump(model, "model.joblib")