"""Precompute the word table for the Predict a Party tab

For every word in the cleaned bill titles, share of its uses that come from D vs R sponsors. Building this in app meant
exploding 117k titles into 760k rows on every click which exceeded Streamlit Cloud's memory limit
Just have to run once from repo root
python src/models/build_title_word_shares.py"""


from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

titles = pd.read_csv(ROOT / "data" / "processed" / "clean_full_titleZ.csv",
                     usecols=["clean_title", "sponsor_party"])

words = (titles.assign(word=titles["clean_title"].str.split())
         .explode("word")
         .dropna(subset=["word"])
         .reset_index(drop=True)) # explode repeats index labels


counts = pd.crosstab(words["word"], words["sponsor_party"])[["D", "R"]]
counts = counts.loc[counts.sum(axis=1).nlargest(500).index]     # 500 most-used words
shares = counts.div(counts.sum(axis=1), axis=0)
shares.columns = ["D_Prop", "R_Prop"]
shares.index.name = "Words in Bills"


out = ROOT / "results" / "title_word_party_shares.csv"

shares.to_csv(out)
print(f"Wrote {len(shares):,} rows to {out}")