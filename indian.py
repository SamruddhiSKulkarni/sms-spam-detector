import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def read(path):
    d = pd.read_csv(path).dropna()
    d["label"] = d.label.str.strip().str.lower()
    assert set(d.label) <= {"spam", "ham"}, f"bad labels in {path}"
    return d.drop_duplicates("text")

new_train, test = read("indian_train.csv"), read("indian_test.csv")
new_train = new_train[~new_train.text.isin(test.text)]

df = load_dataset("ucirvine/sms_spam", split="train").to_pandas().drop_duplicates("sms")
df["label"] = df.label.map({0: "ham", 1: "spam"})
Xtr, _, ytr, _ = train_test_split(
    df.sms, df.label, test_size=0.2, stratify=df.label, random_state=42)

old = joblib.load("model.joblib")
new = clone(old).fit(pd.concat([Xtr, new_train.text]),
                     pd.concat([ytr, new_train.label]))

for name, m in [("UCI ONLY", old), ("UCI + INDIAN", new)]:
    print(name)
    print(classification_report(test.label, m.predict(test.text), zero_division=0))

joblib.dump(new, "model_india.joblib")