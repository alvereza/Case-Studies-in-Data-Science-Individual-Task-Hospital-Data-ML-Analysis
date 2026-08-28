import pandas as pd
import re
import html
import unicodedata
from pathlib import Path

df = pd.read_csv("medquad.csv")

digestion_topics = [
    "Gas in the Digestive Tract",
    "Indigestion",
    "Gastroparesis",
    "Viral Gastroenteritis",
    "Celiac Disease"
]

kidney_topics = [
    "Kidney Disease of Diabetes",
    "Kidney Stones in Adults",
    "Polycystic Kidney Disease",
    "High Blood Pressure and Kidney Disease",
    "Pyelonephritis: Kidney Infection"
]

digestion = []

for topic in digestion_topics:
    temp = df[
        (df["source"] == "NIDDK") &
        (df["focus_area"] == topic)
    ].head(4).copy()

    temp["category"] = "digestion"
    digestion.append(temp)

digestion_df = pd.concat(digestion, ignore_index=True)

kidney = []

for topic in kidney_topics:
    temp = df[
        (df["source"] == "NIDDK") &
        (df["focus_area"] == topic)
    ].head(4).copy()

    temp["category"] = "kidney"
    kidney.append(temp)

kidney_df = pd.concat(kidney, ignore_index=True)

corpus = pd.concat([digestion_df, kidney_df], ignore_index=True)

def clean_text(text):
    text = str(text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

corpus["raw_text"] = (
    corpus["question"].fillna("").astype(str)
    + " "
    + corpus["answer"].fillna("").astype(str)
)

corpus["cleaned_text"] = corpus["raw_text"].apply(clean_text)

doc_ids = []

digestion_count = 1
kidney_count = 1

for category in corpus["category"]:
    if category == "digestion":
        doc_ids.append(f"digestion_{digestion_count:02d}")
        digestion_count += 1
    else:
        doc_ids.append(f"kidney_{kidney_count:02d}")
        kidney_count += 1

corpus["doc_id"] = doc_ids

folder = Path("digestion_kidney_corpus")
folder.mkdir(exist_ok=True)

for _, row in corpus.iterrows():
    filename = folder / f"{row['doc_id']}.txt"

    with open(filename, "w", encoding="utf-8") as file:
        file.write(row["cleaned_text"])

corpus[
    [
        "doc_id",
        "category",
        "focus_area",
        "source",
        "question",
        "answer",
        "raw_text",
        "cleaned_text"
    ]
].to_csv("digestion_kidney_40_corpus.csv", index=False)

print("Total documents:", len(corpus))
print()
print(corpus["category"].value_counts())
print()
print(corpus.groupby(["category", "focus_area"]).size())