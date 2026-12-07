import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import re
import pickle
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, auc
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from wordcloud import WordCloud

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so app/clustering.py imports from anywhere
import clustering  # noqa: E402  (the Clustering tab)

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Predicting Which Bills Become Law", layout="wide")

st.markdown(
    '''<div style="background:#13294B; border-radius:10px; padding:22px 28px; margin:0 0 10px 0;">
    <div style="color:#FFFFFF; font-size:2.4rem; font-weight:800; line-height:1.2;">Predicting Which Bills Become Law</div>
    <div style="border-left:4px solid #E6C25A; padding:2px 0 2px 14px; margin-top:12px; color:#FFFFFF;">
    <i style="font-size:1.15rem;">&ldquo;Laws are like sausages. It is better not to see them being made.&rdquo;</i>
    <div style="font-size:0.85rem; color:#E6C25A;">Often attributed to Otto von Bismarck or Mark Twain; earliest known version by John Godfrey Saxe, 1869</div></div></div>''',
    unsafe_allow_html=True)
st.caption("DS 6021 | Predictive Modeling Final Project")

# Paths are built from this file's location, so the app works no matter
# which folder it's launched from (your laptop or Streamlit Cloud).
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"

DATA = ROOT / "data" / "processed"

OUTCOME = {1: "Died", 2: "Passed chamber", 3: "Became law"}
# Navy and gold palette for a white page (matches .streamlit/config.toml)
NAVY = "#13294B"   # main series color
GOLD = "#B8860B"   # accent (darker gold so it reads on white)
GRAY = "#8a8a8a"   # reference lines (base rate, baselines)

# Force sliders gold even if Streamlit was launched from a folder where
# .streamlit/config.toml isn't picked up (otherwise they fall back to red).
st.markdown(
    f"""<style>
    div[data-baseweb="slider"] div[role="slider"] {{ background-color: {GOLD} !important; box-shadow: none !important; }}
    div[data-baseweb="slider"] > div > div:first-child {{ background: linear-gradient(to right, {GOLD} 0%, {GOLD} 100%) !important; }}
    div[data-testid="stSliderThumbValue"], div[data-testid="stSliderTickBarMin"], div[data-testid="stSliderTickBarMax"] {{ color: {GOLD} !important; }}
    /* Dark navy text for captions everywhere (Streamlit's default is pale grey) */
    div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] *,
    div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] * {{
        color: {NAVY} !important; opacity: 1 !important; }}
    div[data-testid="stCaptionContainer"] {{ font-size: 0.95rem; }}
    /* Navy menu bar for the top-level tabs, gold highlight on the current page */
    div[data-baseweb="tab-list"] {{ background: {NAVY}; border-radius: 10px; padding: 0; gap: 0; }}
    button[data-baseweb="tab"] {{ background: transparent; padding: 14px 20px; border-radius: 10px; }}
    button[data-baseweb="tab"] p, button[data-baseweb="tab"] div {{ color: #CFD7E6 !important; font-weight: 600; font-size: 1rem; }}
    button[data-baseweb="tab"]:hover p {{ color: #FFFFFF !important; }}
    button[data-baseweb="tab"][aria-selected="true"] {{ background: #E6C25A; }}
    button[data-baseweb="tab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] div {{ color: {NAVY} !important; font-weight: 800; }}
    div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {{ display: none; }}
    div[data-testid="stExpander"] summary p {{ font-size: 1.1rem !important; }}
    .st-key-gold_list div[data-testid="stExpander"] summary p {{ color: {GOLD} !important; }}
    div[data-testid="stExpanderDetails"] p, div[data-testid="stExpanderDetails"] li {{ font-size: 1.1rem !important; line-height: 1.6; }}
    </style>""", unsafe_allow_html=True)


# Streamlit's chart theme turns every chart's text pale grey. Wrap st.plotly_chart so that
# every chart in the app (including the Clustering tab) gets dark navy labels instead.
_plotly_chart_original = st.plotly_chart


def _navy_plotly_chart(fig, *args, **kwargs):
    ink = "#13294B"
    try:
        fig.update_layout(font=dict(color=ink), legend=dict(font=dict(color=ink)),
                          title_font=dict(color=ink), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fig.update_xaxes(tickfont=dict(color=ink, size=13), title_font=dict(color=ink, size=14),
                         automargin=True, title_standoff=12, linecolor=ink, gridcolor="#E3E7EE",
                         zeroline=False, showline=True)
        fig.update_yaxes(tickfont=dict(color=ink, size=13), title_font=dict(color=ink, size=14),
                         automargin=True, title_standoff=12, linecolor=ink, gridcolor="#E3E7EE",
                         zeroline=False, showline=True)
    except Exception:
        pass   # not a normal figure (or has a special axis type): show it as is
    kwargs["theme"] = None
    return _plotly_chart_original(fig, *args, **kwargs)


st.plotly_chart = _navy_plotly_chart

# Plain-English names for features, used in charts. Anything not listed
# falls back to its column name.
FEATURE_LABELS = {
    "t_designate": "Title names or designates something",
    "title_n_words": "Number of words in the title",
    "commemorative": "Commemorative bill (post office, coin, medal)",
    "n_original_bipartisan": "Number of bipartisan original cosponsors",
    "n_original_cosponsors": "Number of original cosponsors",
    "policy_area": "Policy area (categorical)",
    "is_bipartisan": "Has any bipartisan cosponsors",
    "days_left_in_congress": "Days left in Congress at introduction",
    "type": "Bill type (categorical)",
    "has_short_title": "Has a short title",
    "origin_chamber": "Chamber of origin",
    "chair": "Sponsor chairs a committee",
    "dist_from_median": "Sponsor's distance from chamber median (ideology)",
    "t_approp": "Title mentions appropriations",
    "has_cosponsors": "Has any cosponsors",
    "other_chamber_same_party": "Other chamber controlled by sponsor's party",
    "sponsor_majority": "Sponsor in majority party",
    "t_reauth": "Title mentions reauthorization",
    "subchair": "Sponsor chairs a subcommittee",
    "seniority": "Sponsor seniority",
    "nominate_dim1": "Sponsor ideology (-1 = most liberal, 1 = most conservative)",
    "lagged_les": "Sponsor's past legislative effectiveness",
}


# ---------------------------------------------------------------------------
# Data loading
# @st.cache_data runs each loader once and reuses the result, instead of
# re-reading the CSVs every time someone moves a slider.
# ---------------------------------------------------------------------------
@st.cache_data
def load_predictions():
    return pd.read_csv(RES / "test_predictions.csv")


@st.cache_data
def load_test_metrics():
    return pd.read_csv(RES / "test_metrics.csv", index_col=0)


@st.cache_data
def load_cv_comparison():
    return pd.read_csv(RES / "model_comparison.csv")


@st.cache_data
def load_importance():
    return pd.read_csv(RES / "permutation_importance.csv")


def dark_caption(text, align="left"):
    """Like st.caption but in dark navy so it stays readable on a projector."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)   # **bold** -> <b>bold</b>
    st.markdown(f'<div style="color:{NAVY}; font-size:0.9rem; line-height:1.5; margin:2px 0 10px 0; text-align:{align};">{text}</div>',
                unsafe_allow_html=True)


def style_scores(df, baseline=None):
    """Colour a score table in the app's navy/gold scheme: the best value in
    each column is pale gold with bold navy text (ignoring the always-'died'
    baseline), and the baseline row is blue italic."""
    num = [c for c in df.columns if c != "Model" and pd.api.types.is_numeric_dtype(df[c])]
    ranked = df if baseline is None else df.drop(index=baseline)

    def grey(row):
        return (["color: #1B4585; font-style: italic; font-weight: 700"] * len(row)
                if baseline is not None and row.name == baseline
                else [f"color: #061226; font-weight: 700"] * len(row))

    sty = df.style.format({c: "{:.3f}" for c in num}).apply(grey, axis=1)
    for c in num:
        sty = sty.apply(lambda col, c=c: [
            f"background-color: rgba(184,134,11,0.38); color: #061226; font-weight: 800"
            if (v == ranked[c].max() and i != baseline) else ""
            for i, v in zip(col.index, col)], subset=[c], axis=0)
    # model names (the index) in navy too, so nothing falls back to Streamlit's pale grey
    sty = sty.apply_index(lambda idx: [
        "color: #1B4585; font-style: italic; font-weight: 700" if i == baseline
        else f"color: #061226; font-weight: 700" for i in idx], axis=0)
    sty = sty.set_table_styles([
        {"selector": "th", "props": [("color", "#061226"), ("font-weight", "800"),
                                     ("background-color", "#FFFFFF")]},
        {"selector": "td", "props": [("color", "#061226")]},
    ])
    return sty


@st.cache_data
def load_logit_cv():
    """Cross-validation scores for the two lasso logistic regressions (None if the file is missing)."""
    f = RES / "logit_cv.csv"
    return pd.read_csv(f) if f.exists() else None


@st.cache_data
def load_logit_test():
    """118th-Congress scores for the lasso logistic regression with TF-IDF text analysis (None if missing)."""
    f = RES / "logit_test.csv"
    return pd.read_csv(f, index_col=0) if f.exists() else None


@st.cache_data
def precision_recall_at_k(preds):
    """For every k, the share of the top-k bills (ranked by P(law)) that became
    law, and the share of all laws found in the top k."""
    is_law = (preds.sort_values("p_law", ascending=False)["outcome"] == 3).to_numpy()
    found = np.cumsum(is_law)
    k = np.arange(1, len(is_law) + 1)
    return pd.DataFrame({"k": k, "laws_found": found,
                         "precision": found / k, "recall": found / is_law.sum()})

@st.cache_data
def load_bills():
    return pd.read_csv(DATA / "model_ready_billz.csv")

@st.cache_data
def load_clean_titles():
    # only the columns the Predict a Party tab needs, so we don't explode the 117k titles into 760k rows on every click
    return pd.read_csv(DATA / "clean_full_titleZ.csv", usecols=["sponsor_party", "policy_area"])

@st.cache_data
def load_word_shares():
    return pd.read_csv(RES / "word_props.csv")

@st.cache_data
def load_title_train():
    return pd.read_csv(RES / "title_train.csv")

@st.cache_data
def load_title_test():
    return pd.read_csv(RES / "title_test.csv")


preds = load_predictions()
test_metrics = load_test_metrics()
cv_comp = load_cv_comparison()
importance = load_importance()
bills = load_bills()
pak = precision_recall_at_k(preds)
base_rate = (preds["outcome"] == 3).mean()
n_laws = int((preds["outcome"] == 3).sum())
clean_titles = load_clean_titles()
title_train = load_title_train()
title_test = load_title_test()
text_model = pickle.load(open(RES / 'text_model.sav', 'rb'))
word_props = load_word_shares()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
# A different quote at the top of each tab (the title banner keeps the Bismarck quote).
# Quotes are shuffled once per visit and dealt out in tab order, so neighbouring tabs never repeat.
PAGE_QUOTES = [
    ("Suppose you were an idiot, and suppose you were a member of Congress; but I repeat myself.",
     "Often attributed to Mark Twain"),
    ("No man's life, liberty or property is safe while the legislature is in session.",
     "Gideon J. Tucker, 1866"),
    ("A crowd is a collection of people who have come together to see what each other is doing. A legislature is a crowd that has come together to make laws to stop each other from doing it.",
     "Author unknown"),
    ("A bill is just a long letter to Santa Claus that has to get approved by 535 people who all want different toys.",
     "Author unknown"),
    ("If you think the law is a ass, wait until you see the committee that drafted the amendments.",
     "Author unknown"),
    ("With Congress, every time they pass a law, it's a joke, and every time they make a joke, it's a law.",
     "Often attributed to Will Rogers"),
]


def page_quote(page):
    import random
    order = ["explore", "clustering", "performance", "limitations", "predict", "transparency"]
    if len(st.session_state.get("quote_deal", [])) != len(PAGE_QUOTES):
        deck = list(range(len(PAGE_QUOTES)))
        random.shuffle(deck)
        st.session_state["quote_deal"] = deck
    deck = st.session_state["quote_deal"]
    text, who = PAGE_QUOTES[deck[order.index(page) % len(deck)]]
    st.markdown(
        f'''<div style="border-left:4px solid #B8860B; padding:2px 0 2px 14px; margin:2px 0 14px 0; color:#13294B;">
        <i style="font-size:1.1rem;">&ldquo;{text}&rdquo;</i>
        <div style="font-size:0.85rem;">{who}</div></div>''',
        unsafe_allow_html=True)


tab0, tab2, tab4, tab3, tab6, tab1, tab5 = st.tabs(["Overview", "Explore the Data", "Clustering", "Model Performance", "Limitations", "Predict a Party", "Transparency"])

with tab0:
    st.header("Overview")

    # ---- The big-picture question ----------------------------------------
    _top100 = pak.loc[pak["k"] == 100].iloc[0]
    _all_laws = int((preds["outcome"] == 3).sum())
    _found_laws = int(((preds["outcome"] == 3) & (preds["pred"] == 3)).sum())
    st.markdown(
        f"""<div style="border-left:6px solid {GOLD}; background:#F7F4EA; border-radius:6px; padding:18px 24px; margin:6px 0 18px 0;">
        <div style="color:{GOLD}; font-weight:700; font-size:0.85rem; letter-spacing:0.05em;">THE BIG QUESTION</div>
        <div style="color:{NAVY}; font-size:1.7rem; font-weight:700; line-height:1.3; margin:4px 0 8px 0;">
        Laws shape the structure of our local, national and even global communities. Why is it so hard to predict which bills will become laws?</div>
        <div style="color:{NAVY}; font-size:1.05rem;">
        This dashboard serves to demonstrate what we can predict with the information made publicly available.</div>
        <div style="display:flex; gap:12px; margin:14px 0 6px 0; flex-wrap:wrap;">
          <div style="flex:1; min-width:170px; background:#FFFFFF; border-radius:8px; padding:10px 14px;">
            <div style="color:{NAVY}; font-size:1.8rem; font-weight:800; line-height:1.2;">{len(preds):,}</div>
            <div style="color:{NAVY}; font-size:0.85rem;">bills introduced in the 118th Congress</div></div>
          <div style="flex:1; min-width:170px; background:#FFFFFF; border-radius:8px; padding:10px 14px;">
            <div style="color:{NAVY}; font-size:1.8rem; font-weight:800; line-height:1.2;">{int(round(base_rate * len(preds)))}</div>
            <div style="color:{NAVY}; font-size:0.85rem;">became law ({base_rate:.1%})</div></div>
          <div style="flex:1; min-width:170px; background:#FFFFFF; border-radius:8px; padding:10px 14px;">
            <div style="color:{GOLD}; font-size:1.8rem; font-weight:800; line-height:1.2;">{int(_top100['laws_found'])} of 100</div>
            <div style="color:{NAVY}; font-size:0.85rem;">of our model's top picks became law ({_top100['precision'] / base_rate:.0f}&times; random)</div></div>
        </div>
        <div style="color:{NAVY}; font-size:1.05rem; margin-top:12px;">
        Even so, we could only predict <b>{_found_laws / _all_laws:.0%} of the laws</b> ({_found_laws} of {_all_laws}).</div>
        <div style="color:{NAVY}; font-size:1.05rem; font-weight:700; margin-top:12px;">
        Do you think more information should be available to improve our ability to predict the passage of laws that will impact our lives?
        <div style="text-align:center; margin-top:4px;">Yes? So do we.<br>
        Click on the Transparency tab for actions you can take to make this process more transparent.</div></div>
        </div>""",
        unsafe_allow_html=True)

    # ---- What the model can and can't see --------------------------------
    st.subheader("What our model can and can't see")

    seen_col, unseen_col = st.columns(2)
    seen_col.markdown(
        f"""<div style="background:{NAVY}; color:#FFFFFF; border-radius:12px; padding:20px 24px; height:100%;">
        <div style="font-size:1.25rem; font-weight:700; margin-bottom:2px;">What the model sees</div>
        <div style="color:#E6C25A; font-weight:700; font-size:0.85rem; letter-spacing:0.04em; margin-bottom:10px;">
        STAGE 1 · THE DAY A BILL IS INTRODUCED</div>
        <ul style="margin:0; padding-left:1.2rem; line-height:1.7;">
        <li><b>Sponsor:</b> party, ideology, seniority</li>
        <li><b>Support:</b> cosponsors</li>
        <li><b>The bill:</b> title, policy area</li>
        <li><b>Timing:</b> days left</li></ul></div>""",
        unsafe_allow_html=True)
    unseen_col.markdown(
        f"""<div style="background:#FBF1D0; color:{NAVY}; border:2px dashed {GOLD}; border-radius:12px; padding:20px 24px; height:100%;">
        <div style="font-size:1.25rem; font-weight:700; margin-bottom:2px;">What decides the rest</div>
        <div style="color:{GOLD}; font-weight:700; font-size:0.85rem; letter-spacing:0.04em; margin-bottom:10px;">
        STAGES 2–5 · NOT IN OUR DATA</div>
        <ul style="margin:0; padding-left:1.2rem; line-height:1.7;">
        <li><b>Committee:</b> hearing, markup</li>
        <li><b>Floor:</b> vote scheduled?</li>
        <li><b>Other chamber:</b> takes it up?</li>
        <li><b>President:</b> sign or veto</li></ul></div>""",
        unsafe_allow_html=True)

    st.markdown("Our model only sees stage 1, so everything decided later is invisible to it.")

    # --- Where our data comes from -------------------------------------
    with st.container(border=True):
        st.markdown("#### Where our data comes from")
        st.markdown(
            f'<div style="color:{NAVY}; margin:-6px 0 12px 0;">One row per bill, built by joining three '
            "public sources on each sponsor's member ID.</div>",
            unsafe_allow_html=True)

        SOURCES = [("govinfo.gov", "Bill Status bulk data",
             "The bills themselves: sponsor, original cosponsors, title, policy area, and the full "
             "action history we used to label each outcome."),
            ("Voteview", "DW-NOMINATE scores",
             "Each member's ideology, from their roll-call voting record, matched to the bill's sponsor."),
            ("Center for Effective Lawmaking", "Legislative Effectiveness Scores",
             "Each member's seniority, committee and subcommittee chairs, and how effective they were "
             "in the previous Congress."),
        ]
        for col, (name, product, gives) in zip(st.columns(len(SOURCES)), SOURCES):
            col.markdown(
                f"""<div style="background:#F7F4EA; border-left:5px solid {GOLD}; border-radius:6px;
                padding:12px 16px; height:100%;">
                <div style="color:{NAVY}; font-size:1.1rem; font-weight:800;">{name}</div>
                <div style="color:{GOLD}; font-size:0.8rem; font-weight:700; letter-spacing:0.03em;
                margin-bottom:6px;">{product.upper()}</div>
                <div style="color:{NAVY}; font-size:0.92rem; line-height:1.45;">{gives}</div></div>""",
                unsafe_allow_html=True)

        st.markdown("")
        st.markdown(f'<div style="color:{NAVY}; font-weight:700; margin-bottom:6px;">'
                    "How we got here: our first approach didn't work</div>", unsafe_allow_html=True)

        first, arrow, final = st.columns([10, 1, 10])
        first.markdown(
            f"""<div style="background:#FFFFFF; border:2px dashed #9CA3AF; border-radius:10px;
            padding:14px 18px; height:100%;">
            <div style="color:#6B7280; font-size:0.8rem; font-weight:700; letter-spacing:0.04em;">
            ATTEMPT 1 · ABANDONED</div>
            <div style="color:{NAVY}; font-size:1.1rem; font-weight:800; margin:2px 0 8px 0;">Congress.gov API</div>
            <div style="color:{NAVY}; font-size:0.92rem; line-height:1.45;">We started by requesting bills one
            at a time from the official API, beginning with the 118th Congress's 16,565 bills.
            <ul style="margin:6px 0 0 0; padding-left:1.1rem;">
            <li><b>Too slow to scale:</b> each bill needed its own requests, and rate limits stopped us
            partway through.</li>
            <li><b>Misleading labels:</b> the bill list only gives a bill's latest action, so a House bill
            that passed and then stalled in the Senate looked like it had died.</li>
            <li><b>Leakage risk:</b> several detail fields, like total cosponsor counts, keep growing
            after a bill is introduced.</li></ul></div></div>""",
            unsafe_allow_html=True)
        arrow.markdown(f'<div style="color:{GOLD}; font-size:2.2rem; font-weight:800; text-align:center; '
                       'margin-top:90px;">&rarr;</div>', unsafe_allow_html=True)
        final.markdown(
            f"""<div style="background:{NAVY}; color:#FFFFFF; border-radius:10px; padding:14px 18px; height:100%;">
            <div style="color:#E6C25A; font-size:0.8rem; font-weight:700; letter-spacing:0.04em;">
            WHAT WE USED · GOVINFO.GOV BULK DATA</div>
            <div style="font-size:1.1rem; font-weight:800; margin:2px 0 8px 0;">One XML file per bill</div>
            <div style="font-size:0.92rem; line-height:1.45;">govinfo publishes every bill's complete status
            record as a downloadable file.
            <ul style="margin:6px 0 0 0; padding-left:1.1rem;">
            <li><b>Complete history:</b> every action on the bill, so we could tell exactly how far
            each one got.</li>
            <li><b>Only day-one information:</b> each cosponsor is marked as original or not, so we kept
            just the ones who signed on at introduction.</li>
            <li><b>Room to grow:</b> bulk downloads let us expand from one Congress to ten
            (2005–2024), {len(bills):,} bills in all.</li></ul></div></div>""",
            unsafe_allow_html=True)

    # ---- Methods: the numbers behind the model -----------------------------
    with st.container(border=True):
        st.markdown("#### How we built it")
        _train = bills[bills["congress"] <= 117]
        _test = bills[bills["congress"] == 118]
        _tiles = [
            ("Bills in total", f"{len(bills):,}", "109th–118th Congresses"),
            ("Training bills", f"{len(_train):,}", f"109th–117th · {(_train['outcome'] == 3).mean():.1%} became law"),
            ("Test bills", f"{len(_test):,}", f"118th · {(_test['outcome'] == 3).mean():.1%} became law"),
            ("Features", "50", "all known at introduction"),
        ]
        for col, (label, value, note) in zip(st.columns(len(_tiles)), _tiles):
            col.markdown(
                f"""<div style="background:#F7F4EA; border-left:5px solid {GOLD}; border-radius:6px; padding:12px 16px;">
                <div style="color:{NAVY}; font-size:0.85rem; font-weight:700;">{label}</div>
                <div style="color:{NAVY}; font-size:1.9rem; font-weight:800; line-height:1.2;">{value}</div>
                <div style="color:{NAVY}; font-size:0.8rem;">{note}</div></div>""",
                unsafe_allow_html=True)
        st.markdown("")
        with st.expander("See the methods"):
            st.markdown(
                "- **Three outcomes:** a bill died, passed its chamber, or became law.\n"
                "- **Split:** the models learned from the 109th–117th Congresses and were scored once on the 118th, "
                "which they never saw during training or model selection.\n"
                "- **Features:** 50 facts public on the day a bill is introduced: 12 numbers (such as cosponsors and "
                "days left in the Congress), 4 categories (such as policy area) and 34 yes/no flags.\n"
                "- **Cross-validation:** five folds, with all of a sponsor's bills kept in the same fold.\n"
                "- **Models compared:** random forest, gradient boosting and a lasso logistic regression, with and "
                "without TF-IDF text analysis of the bill titles.")

        # ---- Evidence: the model's biggest surprises -------------------------
    with st.container(border=True):
        st.markdown("#### What did our model get right? What did it get wrong?")
        st.markdown(f'<div style="color:{NAVY}; font-size:1.05rem; font-weight:700; margin:-6px 0 10px 0;">'
                    "Our model's predictions for bills that became law</div>",
                    unsafe_allow_html=True)
        dark_caption("Slide along the model's ranking of every bill. #1 is the bill it thought most likely to "
                   "become law; the last spot is the one it thought least likely.")

        ranked = preds.sort_values("p_law", ascending=False).reset_index(drop=True)
        ranked["rank"] = ranked["p_law"].rank(ascending=False, method="min").astype(int)
        n_bills = len(ranked)
        sure_things = ranked[ranked["outcome"] == 1].nsmallest(5, "rank")   # most likely to become law, but died
        missed_laws = ranked[ranked["outcome"] == 3].nlargest(5, "rank")    # became law, but ranked near the bottom
        law_ranks = ranked.loc[ranked["outcome"] == 3, "rank"]

        st.session_state.setdefault("rank_slider", 1)

        # Plain-language notes for the ten bills the buttons jump to (sources: Congress.gov, CRS, CBO, White House bill-signing releases)
        BILL_NOTES = {
            "118-s-2787": "**What it is:** the 5G SALE Act gives the FCC one-time authority to issue licenses from spectrum auctions held before March 9, 2023, so companies can expand 5G coverage, especially in rural areas. Sponsored by Sen. John Kennedy (R-LA); signed December 20, 2023.",
            "118-hr-1226": "**What it is:** the Wounded Warrior Access Act requires the VA to run a secure online tool where veterans' claimants or their representatives can request claim records (acknowledged within 10 days, filled within 120), and adds plain-language warnings on VA login pages about misconduct by claims agents and attorneys. Signed November 13, 2023 (Public Law 118-21).",
            "118-hr-7377": "**What it is:** the Royalty Resiliency Act changes how oil and gas royalties are paid on wells drilled under joint agreements on federal land. Leaseholders pay on their own proposed share until Interior decides the split, then have three months to correct any underpayment, with interest waived if they paid on time. Sponsored by Rep. Wesley Hunt (R-TX); signed September 2024 (Public Law 118-81).",
            "118-s-612": "**What it is:** reauthorizes the Lake Tahoe Restoration Act, the federal program that supports environmental restoration work around Lake Tahoe. Signed October 1, 2024 (Public Law 118-94).",
            "118-hr-4467": "**What it is:** requires the Department of Homeland Security to report to Congress on its southern border security contracts worth more than $50 million, with recommendations to reduce overlap and cost, and to brief Congress every 180 days on its progress. Became Public Law 118-171.",
            "118-hr-3177": "**What it is:** a bill to name the post office at 1900 West Oakland Park Boulevard in Oakland Park, Florida, after the late Rep. Alcee Hastings (D-FL). It never became law.",
            "118-hr-3574": "**What it is:** a bill to name the post office at 300 Long Beach Boulevard in Long Beach, California, after Rep. Alan Lowenthal (D-CA). It never became law.",
            "118-hr-3575": "**What it is:** a bill to name the post office at 7911 Imperial Highway in Downey, California, after Rep. Lucille Roybal-Allard (D-CA). It never became law.",
            "118-hr-7469": "**What it is:** a bill to name the post office at 28 East Airy Street in Norristown, Pennsylvania, after Charles L. Blockson (1933-2023), the Philadelphia historian whose African American collection is held at Temple University. It never became law.",
            "118-hr-7472": "**What it is:** a bill to name the post office at 835 South 7th Street in Louisville, Kentucky, after Alberta Odell Jones, a Louisville civil rights attorney who was killed in 1965. It never became law.",
        }

        def jump(group):
            examples = sure_things if group == "sure" else missed_laws
            i = st.session_state.get(f"jump_{group}", 0)
            st.session_state["rank_slider"] = int(examples.iloc[i % len(examples)]["rank"])
            st.session_state[f"jump_{group}"] = i + 1

        def jump_random():
            st.session_state["rank_slider"] = int(np.random.randint(1, n_bills + 1))

        dark_caption("**A false alarm** is a bill the model ranked near the very top that never became law. "
                   "**A miss** is a bill that became law even though the model ranked it near the bottom.")
        b1, b2, b3 = st.columns(3)
        b1.button("The model's biggest false alarms", on_click=jump, args=("sure",), width="stretch")
        b2.button("The model's biggest misses", on_click=jump, args=("missed",), width="stretch")
        b3.button("A random bill", on_click=jump_random, width="stretch")

        pos = st.slider("Position in the model's ranking", 1, n_bills, key="rank_slider")
        row = ranked.iloc[pos - 1]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[1, n_bills], y=[0, 0], mode="lines",
                                 line=dict(color="#C9D1DE", width=8), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=law_ranks, y=[0.6] * len(law_ranks), mode="markers",
                                 marker=dict(symbol="line-ns", size=16, line=dict(width=1.2, color=NAVY), opacity=0.45),
                                 name="Became law", hovertemplate="Became law, ranked #%{x:,}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[pos], y=[0], mode="markers",
                                 marker=dict(symbol="diamond", size=20, color=GOLD, line=dict(width=2, color="white")),
                                 name="This bill", hoverinfo="skip"))
        fig.update_layout(height=190, margin=dict(l=10, r=10, t=10, b=60), plot_bgcolor="white",
                          paper_bgcolor="white", font=dict(color=NAVY, size=13),
                          showlegend=True, legend=dict(orientation="h", y=1.18, x=0),
                          xaxis=dict(range=[1, n_bills], showgrid=False, zeroline=False, automargin=True,
                                     tickfont=dict(color=NAVY, size=13), linecolor=NAVY,
                                     title=dict(text="Model's ranking: most likely to become law (left) to least likely (right)",
                                                font=dict(color=NAVY, size=14), standoff=12)),
                          yaxis=dict(visible=False, range=[-0.8, 1.2]))
        st.plotly_chart(fig, width="stretch", theme=None)

        outcome_label = {1: "Died", 2: "Passed its chamber", 3: "Became law"}[int(row["outcome"])]
        party = {"D": "Democrat", "R": "Republican"}.get(row["sponsor_party"], row["sponsor_party"])
        with st.container(border=True):
            st.markdown(f"**{row['title']}**")
            c1, c2, c3 = st.columns(3)
            c1.metric("Model's rank", f"#{pos:,} of {n_bills:,}")
            c2.metric("Model's chance of law", f"{row['p_law']:.1%}")
            c3.metric("What actually happened", outcome_label)
            dark_caption(f"{row['policy_area']} · {row['type'].upper()} · {row['origin_chamber']} · {party} sponsor")
            if row["bill_id"] in BILL_NOTES:
                st.markdown(BILL_NOTES[row["bill_id"]])
            if row["outcome"] == 3 and pos > n_bills / 2:
                st.markdown("**A miss:** this became law, but the model ranked it in the bottom half.")
            elif row["outcome"] == 3 and pos <= n_bills * 0.05:
                st.markdown("**A hit:** this became law and the model ranked it in the top 5%.")
            elif row["outcome"] == 1 and pos <= n_bills * 0.01:
                st.markdown("**A false alarm:** the model ranked it in the top 1%, but it never became law.")


with tab1:
    page_quote("predict")


    def _bar(text, bg, fg, align="left"):
        st.markdown(
            f'<div style="background:{bg}; color:{fg}; border-radius:8px; padding:10px 16px; '
            f'font-size:1.25rem; font-weight:700; margin-bottom:10px; text-align:{align};">{text}</div>',
            unsafe_allow_html=True)

    st.markdown(
        f"""<div style="background:{NAVY}; color:#FFFFFF; border-radius:10px; padding:22px 28px; margin:6px 0 18px 0;">
        <div style="font-size:1.7rem; font-weight:700; color:#FFFFFF;">Can a bill's title reveal its sponsor's party?</div>
        <div style="font-size:1.05rem; margin-top:8px; color:#FFFFFF;">Type a bill title, or just a word, and our text model will
        guess whether a Democrat or a Republican wrote it.</div></div>""",
        unsafe_allow_html=True)

    # Wordcloud

    #create diverging color
    colors = [NAVY, "#f7f7f7", "#B03A2E"]  # Deep Blue -> Off-White -> Deep Red
    custom_div_cmap = LinearSegmentedColormap.from_list("custom_diverging", colors)
    norm = TwoSlopeNorm(vmin=0.4,
                        vcenter = 0.5, 
                        vmax=0.6)
    word_to_color = {
        row["clean_words"]: mcolors.to_hex(custom_div_cmap(norm(row["R_Prop"])))
        for _, row in word_props.iterrows()
    }

    def color_by_weight(word, **kwargs):
        return word_to_color.get(word, "#000000")

    freq_dict = dict(zip(word_props["clean_words"], word_props["Total"]))

    wc = WordCloud(
        width=800,
        height=133,
        background_color="white",
        color_func=color_by_weight,
    ).generate_from_frequencies(freq_dict)

    fig, ax = plt.subplots(figsize=(10, 1.67))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off") 

    st.pyplot(fig)

    #Pie chart

    with st.container(border=True):
        _bar("Try it yourself: enter a bill title or word", NAVY, "#FFFFFF")
        user_title = st.text_input("Enter a bill title or word", label_visibility="collapsed",
                                   placeholder="Type a bill title or a single word")
        predict_clicked = st.button('Predict Party')

    if predict_clicked:

        new_title = [user_title.lower()]
        prediction = text_model.predict(new_title)
        probability = text_model.predict_proba(new_title)[0]

        df = pd.DataFrame({'Sponsor Party': ['Democrat', 'Republican'],
                           'Probability': probability})

        # Create a pie chart
        fig = px.pie(
            df,
            values = 'Probability',
            names = 'Sponsor Party',
            color = 'Sponsor Party',
            title = f"Predicted Sponsor Party: '{user_title}'",
            color_discrete_map = {'Democrat': NAVY,
                                  'Republican': "#B03A2E"},
            category_orders={"Sponsor Party": ["Democrat", "Republican"]}
        )

        st.plotly_chart(fig, use_container_width = True)


    _bar("How the bill title model works", GOLD, NAVY)
    st.markdown(
        '<div style="color:#13294B; font-size:1.05rem; line-height:1.6;">'
        '<p>We wanted to see what other insights our data could offer us, so we took a look at text analysis '
        'with the bill titles. The split between sponsor parties was much more even than the split between '
        'bill outcomes, and we thought it would be interesting to see whether language used in proposed bills '
        'could actually tell us anything about those who proposed them.</p>'
        '<p>There are several ways to analyze text, and we tested bag-of-words and TF-IDF methods. '
        'Bag-of-words analyzes text based on how many times words appear, while TF-IDF analyzes the importance '
        'of a word in a title compared to how many times it shows up in all of the data.</p></div>',
        unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        _bar("How often it was right", NAVY, "#FFFFFF", "center")

        # Confusion Matrix
        y_pred = text_model.predict(title_test['X_test'].fillna(''))
        cm_title = pd.crosstab(title_test["y_test"], y_pred)
        cm_view = st.radio("Show", ["Percentages", "Counts"], horizontal=True, key="cm_title_view")
        if cm_view == "Percentages":
            z, fmt = (cm_title.div(cm_title.sum(axis=1), axis=0) * 100).values, ".0f"
        else:
            z, fmt = cm_title.values, "d"
        fig = px.imshow(z, x=['D', 'R'], y=['D','R'], text_auto=fmt, zmin=0,
                        color_continuous_scale=["#E6C25A", "#F7F4EA", NAVY],
                        labels=dict(x="Predicted", y="Actual", color=""), aspect="auto")
        if cm_view == "Percentages":
            fig.update_traces(texttemplate="%{z:.0f}%", hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z:.1f}%<extra></extra>")
        else:
            fig.update_traces(hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z}<extra></extra>")
        fig.update_layout(title = "Party Predictions" + (" (% of each actual party)" if cm_view == "Percentages" else ""),
                        coloraxis_showscale=False, height=450, margin=dict(t=60, b=60))
        st.plotly_chart(fig, width="stretch")

    with col2:
        _bar("How well it separates the parties", NAVY, "#FFFFFF", "center")
        # blank space the same height as the Show buttons beside it, so both charts start level
        st.markdown('<div style="height:62px;"></div>', unsafe_allow_html=True)
        # AUC graph of logistic and count
        y_probs = text_model.predict_proba(title_test['X_test'].fillna('').to_numpy())[:, 1]
        fpr, tpr, thresholds = roc_curve(title_test['y_test'].to_numpy(), 
                                        y_probs)
        roc_auc = auc(fpr, tpr)

        fig = px.area(
            x=fpr,
            y=tpr,
            title=f"ROC Curve (AUC = {roc_auc:.2f})",
            labels=dict(x="False Positive Rate", y="True Positive Rate"),
            hover_data={"Threshold": thresholds},
            color_discrete_sequence = [NAVY]
        )
        # gold shading = how far the curve sits above the chance line (the model's advantage)
        _curve = fig.data[0]
        _curve.update(fill="none", line=dict(color=NAVY, width=3))
        _chance = go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GOLD, width=3, dash="dash"),
                             fill="tozeroy", fillcolor="rgba(19,41,75,0.55)",
                             hoverinfo="skip", showlegend=False)
        _gain = go.Scatter(x=list(fpr), y=list(tpr), mode="lines", line=dict(width=0), fill="tonexty",
                           fillcolor="rgba(212,175,55,0.45)", hoverinfo="skip", showlegend=False)
        fig.add_trace(_chance)
        fig.add_trace(_gain)
        fig.data = (fig.data[1], fig.data[2], fig.data[0])  # chance line, gold fill, then the curve on top
        # slightly wider than tall (y is 90% of x) to offset the vertical-horizontal illusion; label angle matches the line
        fig.update_yaxes(scaleanchor="x", scaleratio=0.9, constrain="domain", range=[0, 1], dtick=0.2)
        fig.update_xaxes(constrain="domain", range=[0, 1], dtick=0.2)
        fig.add_annotation(x=0.62, y=0.62, xshift=16, yshift=-16, text="Chance (no better than guessing)",
                           showarrow=False, textangle=-42, font=dict(color="#000000", size=13))
        fig.update_layout(title_y = 0.956, height=450, margin=dict(l=10, r=10, t=60, b=60))
        st.plotly_chart(fig, use_container_width=True)


 
    # Bar graph of policy areas
    _bar("Who sponsors bills in each policy area?", GOLD, NAVY)
    count_df = clean_titles.groupby('policy_area')['sponsor_party'].value_counts().reset_index(name = 'count')
   
    fig = px.bar(
        count_df,
        y = "policy_area",
        x='count',
        color = 'sponsor_party',
        barmode = "group",
        color_discrete_sequence = [NAVY, "#B03A2E"],
        title = 'Number of Proposed Bills in Each Policy Area',
        orientation = "h"
    )
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_layout(height=800, 
                      yaxis_title = None,
                      xaxis_title = None, 
                      legend_title_text = 'Sponsor Party')
    st.plotly_chart(fig, use_container_width = True)

    
    # look up words in the table comparing rates

    _bar("Explore words found in bills", GOLD, NAVY)
    st.markdown('<div style="color:#13294B;">Scroll or search to see how often each word appears in Democrat versus Republican bill titles.</div>', unsafe_allow_html=True)
    st.dataframe(word_props[['clean_words', 'D_Prop', 'R_Prop', 'Total']],
                 column_config = {
                    "D_Prop":st.column_config.ProgressColumn("Democrat Proportion", min_value = 0, max_value = 1, color = NAVY),
                    "R_Prop":st.column_config.ProgressColumn("Republican Proportion", min_value = 0, max_value = 1, color = "#B03A2E")})

    
    # Interactive Wordcloud

    _bar("Interactive Word Cloud", GOLD, NAVY)

    st.markdown(
        f'<div style="display:flex; justify-content:space-between; font-weight:700; margin-top:6px;">'
        f'<span style="color:{NAVY};">&#9664; Democrat</span>'
        f'<span style="color:#B03A2E;">Republican &#9654;</span></div>',
        unsafe_allow_html=True)
    lean = st.slider("Slide to choose which words to show",
                     min_value=0, max_value=100, value=50, step=5,
                     format="%d%%", label_visibility="collapsed",
                     help="The percentage of a word's uses that were in Republican bill titles. "
                          "0% = only ever in Democrat titles, 100% = only ever in Republican titles.")
    st.markdown(
        f'<div style="color:{NAVY};">Showing words where about <b>{lean}%</b> of their uses were in '
        f'Republican bill titles (and {100 - lean}% in Democrat titles). Bigger words appear more often.</div>',
        unsafe_allow_html=True)

    def wc_gen(df, center, half_width=0.075):
        sel = df[(df["R_Prop"] - center).abs() <= half_width]
        cmap = LinearSegmentedColormap.from_list("lean", [NAVY, "#BFBFBF", "#B03A2E"])
        norm = mcolors.Normalize(vmin=0, vmax=1)
        weight_dict = dict(zip(sel["clean_words"], sel["R_Prop"]))
        freq_dict = dict(zip(sel["clean_words"], sel["Total"]))
        if not freq_dict:
            return None

        def color_func(word, **kwargs):
            return mcolors.to_hex(cmap(norm(weight_dict.get(word, 0.5))))

        wc = WordCloud(width=800, height=400, background_color="white",
                       color_func=color_func).generate_from_frequencies(freq_dict)
        return wc.to_array()

    wc_array = wc_gen(word_props, lean / 100)
    if wc_array is None:
        st.info("No words fall near that point. Try moving the slider.")
    else:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc_array, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)
    

with tab2:
    page_quote("explore")
    NAVY = "#142B4A"
    GOLD = "#D4AF37"
    SLATE = "#6482A6"
    TEAL = "#327D80"

    def _title_box(text, bg, fg, align="left"):
        """A section title in a coloured bar."""
        st.markdown(
            f'<div style="background:{bg}; color:{fg}; border-radius:8px; padding:10px 16px; '
            f'font-size:1.25rem; font-weight:700; margin-bottom:10px; text-align:{align};">{text}</div>',
            unsafe_allow_html=True)

    def _plot(fig, **kwargs):
        """Show a chart with dark navy labels (Streamlit's own chart theme turns them pale grey)."""
        ink = "#13294B"
        fig.update_layout(font=dict(color=ink, size=13), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                          legend=dict(font=dict(color=ink)), title_font=dict(color=ink))
        fig.update_xaxes(tickfont=dict(color=ink, size=13), title_font=dict(color=ink, size=14),
                         automargin=True, title_standoff=12, linecolor=ink, gridcolor="#E3E7EE",
                         zeroline=False, showline=True)
        fig.update_yaxes(tickfont=dict(color=ink, size=13), title_font=dict(color=ink, size=14),
                         automargin=True, title_standoff=12, linecolor=ink, gridcolor="#E3E7EE",
                         zeroline=False, showline=True)
        st.plotly_chart(fig, theme=None, **kwargs)

    OUTCOME_COLORS = {
        "Died": "#9CA3AF",
        "Passed chamber": SLATE,
        "Became law": GOLD
    }

    st.markdown(
        f"""<div style="background:{NAVY}; border-radius:12px; padding:22px 28px; margin:0 0 14px 0;">
        <div style="color:#E6C25A; font-weight:700; font-size:0.85rem; letter-spacing:0.05em;">EXPLORE THE DATA</div>
        <div style="color:#FFFFFF; font-size:1.7rem; font-weight:700; line-height:1.3;">
        What does 20 years of Congress look like?</div>
        <div style="color:#CFD7E6; font-size:1rem; margin-top:4px;">Use the filters below to change every number and chart on this page.</div></div>""",
        unsafe_allow_html=True)

    # summary card locations
    col1, col2, col3 = st.columns(3)

    st.divider()

    # dropdown filters
    f1, f2, f3 = st.columns(3)

    with f1:
        selected_congress = st.multiselect(
            "Congress",
            sorted(bills["congress"].unique()),
            format_func=lambda x: f"{x} ({1789 + 2*(x-1)}–{1790 + 2*(x-1)})",
            placeholder="All Congresses"
        )

    with f2:
        party_labels = {
            "D": "Democratic",
            "R": "Republican",
            "ID": "Independent",
            "Other": "Other"
        }

        selected_party = st.multiselect(
            "Sponsor Party",
            options=["D", "R", "ID", "Other"],
            format_func=lambda x: party_labels[x],
            placeholder="All Parties"
        )

    with f3:
        selected_chamber = st.multiselect(
            "Chamber",
            sorted(bills["origin_chamber"].dropna().unique()),
            placeholder="All Chambers"
        )

    f4, f5 = st.columns(2)

    with f4:
        selected_policy = st.multiselect(
            "Policy Area",
            sorted(bills["policy_area"].dropna().unique()),
            placeholder="All Policy Areas"
        )

    with f5:
        selected_outcome = st.multiselect(
            "Bill Outcome",
            options=[1, 2, 3],
            format_func=lambda x: OUTCOME[x],
            placeholder="All Outcomes"
        )

    # apply filters
    filtered_bills = bills.copy()

    if selected_congress:
        filtered_bills = filtered_bills[
            filtered_bills["congress"].isin(selected_congress)
        ]

    if selected_party:
        filtered_bills = filtered_bills[
            filtered_bills["sponsor_party"].isin(selected_party)
        ]

    if selected_chamber:
        filtered_bills = filtered_bills[
            filtered_bills["origin_chamber"].isin(selected_chamber)
        ]

    if selected_policy:
        filtered_bills = filtered_bills[
            filtered_bills["policy_area"].isin(selected_policy)
        ]

    # preserve the denominator for law rate calculations
    rate_bills = filtered_bills.copy()

    if selected_outcome:
        filtered_bills = filtered_bills[
            filtered_bills["outcome"].isin(selected_outcome)
        ]

    # summary metrics (coloured tiles)
    _law_rate = f"{(rate_bills['outcome'] == 3).mean():.1%}" if not rate_bills.empty else "N/A"
    for _col, (_label, _value, _bg, _fg, _acc) in zip(
        (col1, col2, col3),
        [("Total Bills", f"{len(rate_bills):,}", NAVY, "#FFFFFF", "#E6C25A"),
         ("Bills Enacted", f"{(rate_bills['outcome'] == 3).sum():,}", "#FBF1D0", NAVY, "#B8860B"),
         ("Law Rate", _law_rate, "#FFFFFF", NAVY, "#B8860B")]):
        _border = f"border:2px solid {NAVY};" if _bg == "#FFFFFF" else ""
        _col.markdown(
            f"""<div style="background:{_bg}; {_border} border-radius:12px; padding:16px 20px;">
            <div style="color:{_acc}; font-size:0.9rem; font-weight:700;">{_label}</div>
            <div style="color:{_fg}; font-size:2.2rem; font-weight:800; line-height:1.2;">{_value}</div></div>""",
            unsafe_allow_html=True)

    st.caption(
        "Summary metrics and law rates use all selected filters except bill outcome."
    )

    # filtered dataset information
    st.caption(
        f"Showing {len(filtered_bills):,} of {len(bills):,} bills"
    )

    st.download_button(
        label="Download Filtered Data",
        data=filtered_bills.to_csv(index=False).encode("utf-8"),
        file_name="filtered_bills.csv",
        mime="text/csv"
    )

    st.divider()

    if filtered_bills.empty:
        st.warning("No bills match the selected filters.")

    chart1, chart2 = st.columns(2)

    # bill outcome chart
    with chart1:
        _title_box("Bill Outcomes", NAVY, "#FFFFFF", align="center")

        outcome_counts = (
            filtered_bills["outcome"]
            .map(OUTCOME)
            .value_counts()
            .reindex(list(OUTCOME.values()), fill_value=0)
            .reset_index()
        )

        outcome_counts.columns = ["Outcome", "Count"]

        fig = px.bar(
            outcome_counts,
            x="Outcome",
            y="Count",
            color="Outcome",
            color_discrete_map=OUTCOME_COLORS,
            text_auto=",.0f",
            category_orders={
                "Outcome": list(OUTCOME.values())
            }
        )

        fig.update_layout(
            showlegend=False,
            height=400,
            xaxis_title=None,
            yaxis_title="Number of Bills"
        )

        fig.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        _plot(fig, width="stretch")

        dark_caption("Distribution of legislative outcomes among selected bills.", align="center")

    # law rates by policy area
    with chart2:
        _title_box("Law Rate by Policy Area", NAVY, "#FFFFFF", align="center")

        policy_rates = (
            rate_bills.assign(law=rate_bills["outcome"] == 3)
            .groupby("policy_area")
            .agg(
                law_rate=("law", "mean"),
                total_bills=("law", "size")
            )
            .reset_index()
        )

        policy_rates = policy_rates[
            policy_rates["total_bills"] >= 50
        ]

        policy_rates = policy_rates.nlargest(10, "law_rate")

        fig = px.bar(
            policy_rates,
            x="law_rate",
            y="policy_area",
            orientation="h",
            color_discrete_sequence=[GOLD],
            text_auto=".1%",
            hover_data={
                "total_bills": ":,",
                "law_rate": ":.1%"
            },
            labels={
                "law_rate": "Law Rate",
                "policy_area": "Policy Area",
                "total_bills": "Total Bills"
            }
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            yaxis_title=None,
            xaxis_tickformat=".1%",
            height=400
        )

        fig.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        fig.update_xaxes(
            range=[0, max(0.05, policy_rates["law_rate"].max() * 1.25)]
        )

        _plot(fig, width="stretch")

        dark_caption("Top 10 policy areas with at least 50 bills.", align="center")

    st.divider()

    # law rate over time
    _title_box("Law Rate Over Time", GOLD, NAVY)

    congress_rates = (
        rate_bills.assign(law=rate_bills["outcome"] == 3)
        .groupby("congress")
        .agg(
            law_rate=("law", "mean"),
            total_bills=("law", "size")
        )
        .reset_index()
        .sort_values("congress")
    )

    fig = px.line(
        congress_rates,
        x="congress",
        y="law_rate",
        markers=True,
        color_discrete_sequence=[GOLD],
        hover_data={
            "total_bills": ":,",
            "law_rate": ":.1%"
        },
        labels={
            "congress": "Congress",
            "law_rate": "Law Rate",
            "total_bills": "Total Bills"
        }
    )

    fig.update_traces(
        text=congress_rates["law_rate"].map(
            lambda x: f"{x:.1%}"
        ),
        textposition="top center",
        mode="lines+markers+text",
        marker_size=8
    )

    fig.add_hline(
        y=(bills["outcome"] == 3).mean(),
        line_dash="dash",
        line_color=SLATE,
        annotation_text="Overall law rate"
    )

    fig.update_layout(
        height=350,
        xaxis_dtick=1,
        yaxis_tickformat=".1%",
        yaxis_rangemode="tozero"
    )

    _plot(fig, width="stretch")

    st.caption(
        "Percentage of introduced bills that became law in each Congress. "
        "The dashed line represents the full dataset law rate."
    )

    st.divider()

    # categorical feature comparison
    _title_box("Law Rate by Sponsor and Bill Characteristics", GOLD, NAVY)

    categorical_features = {
        "Sponsor Party": "sponsor_party",
        "Chamber": "origin_chamber",
        "Majority Party Status": "sponsor_majority",
        "Committee Chair Status": "chair",
        "Power Committee Membership": "power_cmte",
        "Commemorative Bill": "commemorative",
        "Freshman Legislator": "freshman"
    }

    categorical_labels = {
        "sponsor_party": party_labels,
        "sponsor_majority": {
            0: "Minority Party",
            1: "Majority Party"
        },
        "chair": {
            0: "Not Chair",
            1: "Chair"
        },
        "power_cmte": {
            0: "Not a Member",
            1: "Member"
        },
        "commemorative": {
            0: "Non-Commemorative",
            1: "Commemorative"
        },
        "freshman": {
            0: "Non-Freshman",
            1: "Freshman"
        }
    }

    selected_category = st.selectbox(
        "Compare law rates by",
        list(categorical_features.keys())
    )

    category_column = categorical_features[selected_category]

    category_rates = (
        rate_bills.assign(law=rate_bills["outcome"] == 3)
        .groupby(category_column)
        .agg(
            law_rate=("law", "mean"),
            total_bills=("law", "size")
        )
        .reset_index()
    )

    if category_column in categorical_labels:
        category_rates["Category"] = category_rates[
            category_column
        ].map(categorical_labels[category_column])
    else:
        category_rates["Category"] = category_rates[
            category_column
        ].astype(str)

    fig = px.bar(
        category_rates,
        x="Category",
        y="law_rate",
        color="Category",
        color_discrete_sequence=[NAVY, GOLD, "#4B5563", "#B03A2E", "#9CA3AF"],
        text_auto=".1%",
        hover_data={
            "total_bills": ":,",
            "law_rate": ":.1%"
        },
        labels={
            "Category": selected_category,
            "law_rate": "Law Rate",
            "total_bills": "Total Bills"
        }
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )
    fig.update_layout(
        height=350,
        showlegend=False,
        yaxis_tickformat=".1%",
        yaxis_rangemode="tozero",
        xaxis_title=None
    )

    _plot(fig, width="stretch")

    st.caption(
        "Compare legislative success across sponsor and bill characteristics. "
        "Differences show associations, not necessarily causal effects."
    )

    st.divider()

    # numerical features
    numeric_features = {
        "Sponsor Seniority": "seniority",
        "Legislative Effectiveness": "lagged_les",
        "Original Cosponsors": "n_original_cosponsors",
        "Bipartisan Cosponsors": "n_original_bipartisan",
        "Days Left in Congress": "days_left_in_congress",
        "Sponsor Ideology": "nominate_dim1",
        "Ideological Distance from Median": "dist_from_median",
        "Ideological Extremity": "abs_nominate_dim1",
        "Bill Title Length": "title_n_words",
        "State Delegation Size": "delegation_size"
    }

    chart3, chart4 = st.columns(2)

    # interactive scatterplot
    with chart3.container(border=True):
        _title_box("Explore Relationships", NAVY, "#FFFFFF")

        x_col, y_col = st.columns(2)

        with x_col:
            x_axis = st.selectbox(
                "X-axis",
                list(numeric_features.keys())
            )

        with y_col:
            y_axis = st.selectbox(
                "Y-axis",
                list(numeric_features.keys()),
                index=1
            )

        scatter_data = filtered_bills.copy()

        scatter_data["Outcome"] = scatter_data[
            "outcome"
        ].map(OUTCOME)

        if len(scatter_data) > 5000:
            scatter_data = scatter_data.sample(
                5000,
                random_state=6021
            )

        fig = px.scatter(
            scatter_data,
            x=numeric_features[x_axis],
            y=numeric_features[y_axis],
            color="Outcome",
            color_discrete_map=OUTCOME_COLORS,
            category_orders={
                "Outcome": list(OUTCOME.values())
            },
            opacity=0.6,
            labels={
                numeric_features[x_axis]: x_axis,
                numeric_features[y_axis]: y_axis
            }
        )

        fig.update_layout(
            height=400,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.25,
                xanchor="center",
                x=0.5,
                title_text=""
            )
        )

        # fit each axis to the data being shown (with a little padding), so the axes match what is plotted
        for _axis, _name in (("x", numeric_features[x_axis]), ("y", numeric_features[y_axis])):
            _v = scatter_data[_name].dropna()
            if len(_v):
                _pad = (_v.max() - _v.min()) * 0.05 or 0.5
                (fig.update_xaxes if _axis == "x" else fig.update_yaxes)(range=[_v.min() - _pad, _v.max() + _pad])

        _plot(fig, width="stretch")

        st.caption(
            f"Displaying {len(scatter_data):,} bills "
            "(randomly sampled when more than 5,000 are selected)."
        )

    # interactive boxplot
    with chart4.container(border=True):
        _title_box("Compare Features by Outcome", NAVY, "#FFFFFF")

        compare_feature = st.selectbox(
            "Select a feature",
            list(numeric_features.keys())
        )

        box_data = filtered_bills.copy()

        box_data["Outcome"] = box_data[
            "outcome"
        ].map(OUTCOME)

        # Box and whisker without outliers: the box is the middle 50% of bills, the line is the
        # median, and the whiskers reach the 2.5th and 97.5th percentiles (the middle 95%).
        _col = numeric_features[compare_feature]
        def _light(hex_color, alpha=0.35):
            """The same colour, see-through, so the median line shows against the box."""
            h = hex_color.lstrip("#")
            r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
            return f"rgba({r},{g},{b},{alpha})"

        fig = go.Figure()
        _mins = []
        for _o in OUTCOME.values():
            _vals = box_data.loc[box_data["Outcome"] == _o, _col].dropna()
            if _vals.empty:
                continue
            _p = np.percentile(_vals, [2.5, 25, 50, 75, 97.5])
            _mins.append(_p[0])
            fig.add_trace(go.Box(
                x=[_o], lowerfence=[_p[0]], q1=[_p[1]], median=[_p[2]], q3=[_p[3]], upperfence=[_p[4]],
                name=_o, marker_color=OUTCOME_COLORS[_o], line=dict(color=OUTCOME_COLORS[_o], width=2),
                fillcolor=_light(OUTCOME_COLORS[_o]), whiskerwidth=0.6, hoverinfo="skip"))
            # mark the median with a diamond and print its value next to it
            fig.add_trace(go.Scatter(
                x=[_o], y=[_p[2]], mode="markers",
                marker=dict(symbol="diamond", size=12, color="#FFFFFF", line=dict(color="#13294B", width=2)),
                hovertemplate=f"{_o}<br>Median: {_p[2]:,.2f}<br>Middle 50%: {_p[1]:,.2f} to {_p[3]:,.2f}"
                              f"<br>Middle 95%: {_p[0]:,.2f} to {_p[4]:,.2f}<extra></extra>"))
        fig.update_layout(
            showlegend=False,
            height=400,
            xaxis_title=None,
            yaxis_title=compare_feature
        )
        if _mins and min(_mins) >= 0:
            fig.update_yaxes(rangemode="tozero")

        _plot(fig, width="stretch")

        st.caption(
            "Each box covers the middle 50% of bills with that outcome and the line inside is the median (marked with a diamond). "
            "The whiskers reach the 2.5th and 97.5th percentiles, so together they cover the middle 95% "
            "of bills. The most extreme bills are not shown."
        )

    st.divider()

    # correlation heatmap
    with st.container(border=True):
        _title_box("Feature Correlations", GOLD, NAVY)

        corr_data = filtered_bills[
            list(numeric_features.values())
        ]

        corr_data = corr_data.rename(
            columns={
                v: k for k, v in numeric_features.items()
            }
        )

        corr = corr_data.corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale=[
                "#B03A2E",
                "#FFFFFF",
                "#1F4E8C"
            ],
            zmin=-1,
            zmax=1,
            aspect="auto",
            labels={
                "color": "Correlation"
            }
        )

        fig.update_layout(
            height=650,
            xaxis_tickangle=-35
        )

        _plot(fig, width="stretch")

        st.caption(
            "Pearson correlations between numerical predictors. "
            "Blue indicates positive correlation, red indicates negative "
            "correlation, and white indicates little or no linear correlation."
        )

with tab3:
    page_quote("performance")
    # ---- page banner -----------------------------------------------------------
    st.markdown(
        f"""<div style="background:{NAVY}; border-radius:12px; padding:22px 28px; margin:0 0 14px 0;">
        <div style="color:#E6C25A; font-weight:700; font-size:0.85rem; letter-spacing:0.05em;">MODEL PERFORMANCE</div>
        <div style="color:#FFFFFF; font-size:1.7rem; font-weight:700; line-height:1.3;">
        How well does our model actually work?</div></div>""",
        unsafe_allow_html=True)

    def _perf_tile(col, label, value, note, dark, h=185):
        bg, fg, acc = (NAVY, "#FFFFFF", "#E6C25A") if dark else ("#FBF1D0", NAVY, GOLD)
        col.markdown(
            f"""<div style="background:{bg}; border-radius:12px; padding:16px 20px; height:{h}px; box-sizing:border-box;">
            <div style="color:{acc}; font-size:0.9rem; font-weight:700;">{label}</div>
            <div style="color:{fg}; font-size:2.2rem; font-weight:800; line-height:1.2;">{value}</div>
            <div style="color:{fg}; font-size:0.8rem;">{note}</div></div>""",
            unsafe_allow_html=True)

    # ---- 0. Models we compared (shapes with the model names) -------------------
    with st.container(border=True):
        _title_box("The models we compared", NAVY, "#FFFFFF")
        MODEL_SHAPES = [   # (name, one-line description, style)
            ("Always predict 'died'", "Baseline: the bar to beat", "base"),
            ("Random forest", "Many decision trees voting", "navy"),
            ("Gradient boosting", "Trees built one after another", "navy"),
            ("Logistic regression", "Lasso (L1) penalty", "gold"),
            ("Logistic regression + TF-IDF text analysis", "Lasso, plus the words in each bill's title", "gold"),
        ]
        STYLES = {
            "base": f"background:#FFFFFF; color:{NAVY}; border:2px dashed {NAVY};",
            "navy": f"background:{NAVY}; color:#FFFFFF; border:2px solid {NAVY};",
            "gold": f"background:#FBF1D0; color:{NAVY}; border:2px solid {GOLD};",
        }
        for col, (name, desc, style) in zip(st.columns(len(MODEL_SHAPES)), MODEL_SHAPES):
            col.markdown(
                f"""<div style="{STYLES[style]} border-radius:14px; padding:16px 10px; height:120px; text-align:center;
                display:flex; flex-direction:column; justify-content:center;">
                <div style="font-size:1.05rem; font-weight:700; line-height:1.25;">{name}</div>
                <div style="font-size:0.8rem; margin-top:6px; opacity:0.9;">{desc}</div></div>""",
                unsafe_allow_html=True)
        st.markdown("")
        st.write(
            "Our final model is a **random forest** trained on bills from the 109th–117th "
            "Congresses and tested once on the 118th Congress (2023–2024), which it never saw "
            "during training or model selection."
        )

    # ---- 1. Headline numbers ------------------------------------------------
    rf_test = test_metrics.loc[test_metrics.index.str.startswith("RF: 118")].iloc[0]
    rf_cv = cv_comp.set_index("model").loc["rf"]
    top100 = pak.loc[pak["k"] == 100].iloc[0]

    with st.container(border=True):
        _title_box("Random Forest", GOLD, NAVY)
        c1, c2, c3, c4 = st.columns(4)
        _perf_tile(c1, "Macro-F1 (118th)", f"{rf_test['f1_macro']:.3f}",
                   f"{rf_test['f1_macro'] - rf_cv['f1_tuned']:+.3f} vs. cross-validation. "
                   "Average F1 across the three outcomes.", True)
        _perf_tile(c2, "AP for 'became law'", f"{rf_test['ap_law']:.3f}",
                   f"{rf_test['ap_law'] / base_rate:.0f}× random. How well laws are ranked above non-laws.", False)
        _perf_tile(c3, "Laws in its top 100", f"{int(top100['laws_found'])} of 100",
                   f"{top100['precision'] / base_rate:.0f}× random.", True)
        _perf_tile(c4, "Base rate: became law", f"{base_rate:.1%}",
                   f"Only {n_laws:,} of {len(preds):,} bills in the 118th Congress.", False)

    # ---- 2. Model comparison -------------------------------------------------
    cv_table = (cv_comp.assign(model=cv_comp["model"].map(
                    {"rf": "Random forest", "gb": "Gradient boosting"}).fillna(cv_comp["model"]))
                .rename(columns={"model": "Model", "f1_argmax": "Macro-F1",
                                 "f1_tuned": "Macro-F1 (tuned class weights)",
                                 "ap_law": "AP (became law)"})
                [["Model", "Macro-F1", "Macro-F1 (tuned class weights)", "AP (became law)"]])
    logit_cv = load_logit_cv()
    if logit_cv is not None:
        cv_table = pd.concat([cv_table, logit_cv], ignore_index=True)
    cv_table = cv_table.round(3).set_index("Model").rename_axis("Model")

    test_table = (test_metrics.loc[~test_metrics.index.str.contains("CV")]
                  .rename(index={"RF: 118th (test)": "Random forest",
                                 "Always died: 118th (test)": "Always predict 'died'"})
                  .rename(columns={"f1_macro": "Macro-F1", "bal_acc": "Balanced accuracy",
                                   "acc": "Accuracy", "ap_law": "AP (became law)"}))
    logit_test = load_logit_test()
    if logit_test is not None:
        test_table = pd.concat([test_table, logit_test])
    always = "Always predict 'died'"
    test_table = pd.concat([test_table.loc[[always]], test_table.drop(index=always)])
    test_table = test_table.round(3).rename_axis("Model")

    with st.container(border=True):
        _title_box("How the models compared", NAVY, "#FFFFFF")
        view_cmp = st.radio("Show", ["Held-out test (118th Congress)", "Cross-validation (109th–117th Congress)"],
                            horizontal=True, key="cmp_view")
        is_cv = view_cmp.startswith("Cross")
        tbl = cv_table if is_cv else test_table

        # chart: macro-F1 and AP for every model
        names = [str(n).replace(" + ", "<br>+ ").replace("Logistic regression (lasso)", "Logistic regression")
                 for n in tbl.index]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Macro-F1", x=names, y=tbl["Macro-F1"], marker_color=NAVY,
                             text=tbl["Macro-F1"].map("{:.3f}".format), textposition="outside"))
        fig.add_trace(go.Bar(name="AP (became law)", x=names, y=tbl["AP (became law)"], marker_color=GOLD,
                             text=tbl["AP (became law)"].map("{:.3f}".format), textposition="outside"))
        fig.update_layout(barmode="group", height=380, yaxis_title="Score",
                          legend=dict(orientation="h", y=1.15, x=0.5, xanchor="center"),
                          margin=dict(l=20, r=20, t=30, b=20))
        fig.update_yaxes(range=[0, float(max(tbl["Macro-F1"].max(), tbl["AP (became law)"].max())) * 1.2])
        st.plotly_chart(fig, width="stretch", theme=None)

        if is_cv:
            st.table(style_scores(tbl))
            st.caption("Gold = best score in that column.")
        else:
            st.table(style_scores(tbl, baseline=always))
            st.caption("Gold = best score in that column (ignoring the always-'died' baseline, which is shown in blue italics).")

        st.caption(
            "Random forest and gradient boosting finished within cross-validation noise of each other, and "
            "the random forest needed no extra class reweighting. Always predicting 'died' gets higher "
            "accuracy while finding zero laws, which is why we use macro-F1."
        )
        st.caption(
            "The two logistic regression rows are lasso (L1) models with class weights 1/5/5 applied "
            "while fitting, so their two macro-F1 columns match. The second one adds the 1,000 most "
            "common bill-title words (TF-IDF) as extra predictors, which the random forest and gradient "
            "boosting do not have. Both are cross-validated by sponsor on the 109th–117th Congresses; "
            "only the model with TF-IDF text analysis was scored on the 118th."
        )

        # ---- Why the random forest is still the final model ----------------
        _f1 = "Macro-F1 (tuned class weights)"
        _rf_cv = cv_table.loc["Random forest", _f1]
        _lr_cv = cv_table.loc["Logistic regression (lasso)", _f1]
        _tf_cv = cv_table.loc["Logistic regression (lasso) + TF-IDF text analysis", _f1]
        st.markdown(
            f"""<div style="border-left:6px solid {GOLD}; background:#F7F4EA; border-radius:6px;
            padding:14px 20px; margin-top:10px;">
            <div style="color:{NAVY}; font-weight:700; font-size:1.05rem; margin-bottom:6px;">
            Why the random forest is still our final model</div>
            <div style="color:{NAVY}; font-size:0.95rem; line-height:1.55;">
            We chose the random forest on cross-validation, then scored it once on the 118th Congress.
            Afterward, we tested whether the wording of bill titles adds information by giving a logistic
            regression TF-IDF word features. On the same day-one features, the random forest beats the
            logistic regression (macro-F1 {_rf_cv:.3f} vs. {_lr_cv:.3f}). Adding title words lifts the
            logistic regression to {_tf_cv:.3f}, so the gain comes from the title text, which the random
            forest never had.<br><br>
            We kept the random forest because switching models after seeing test results would make our
            test score an optimistic estimate. Adding title text, including to the random forest, is our
            clearest next step.</div></div>""",
            unsafe_allow_html=True)

    # ---- 3. Precision among top-ranked bills (interactive) -------------------
    with st.container(border=True):
        _title_box("If you only read the bills the model ranks highest…", GOLD, NAVY)
        k = st.slider("Number of top-ranked bills to read", min_value=10, max_value=500,
                      value=100, step=10)
        row = pak.loc[pak["k"] == k].iloc[0]

        m1, m2, m3 = st.columns(3)
        _perf_tile(m1, "Became law", f"{int(row['laws_found'])} of {k}", "Laws among the bills you read", True, h=150)
        _perf_tile(m2, "Precision", f"{row['precision']:.0%}", f"{row['precision'] / base_rate:.1f}× random", False, h=150)
        _perf_tile(m3, "Share of all laws found", f"{row['recall']:.0%}",
                   f"Out of all {n_laws} bills that became law in the 118th Congress.", True, h=150)
        st.markdown("")

        curve = pak.loc[pak["k"] <= 500]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=curve["k"], y=curve["precision"], mode="lines", name="Precision",
            line=dict(color=NAVY, width=2),
            hovertemplate="Top %{x} bills<br>%{y:.0%} became law<extra></extra>"))
        fig.add_hline(y=base_rate, line=dict(color=GRAY, dash="dash", width=1),
                      annotation_text=f"Random pick ({base_rate:.1%})", annotation_position="top right")
        fig.add_vline(x=k, line=dict(color=GOLD, width=3))
        fig.update_xaxes(range=[0, 500])
        fig.update_layout(font=dict(color=NAVY), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fig.update_xaxes(gridcolor="#E3E7EE", linecolor=NAVY, automargin=True, title_standoff=14, title_font=dict(color=NAVY, size=14), tickfont=dict(color=NAVY, size=13))
        fig.update_yaxes(gridcolor="#E3E7EE", linecolor=NAVY, automargin=True, title_standoff=14, title_font=dict(color=NAVY, size=14), tickfont=dict(color=NAVY, size=13))
        fig.update_layout(xaxis_title="Top k bills by predicted P(law)",
                          yaxis_title="Share that became law", yaxis_tickformat=".0%",
                          height=340, margin=dict(l=80, r=20, t=10, b=70), showlegend=False)
        st.plotly_chart(fig, width="stretch", theme=None)

    # ---- 4. Confusion matrix -------------------------------------------------
    with st.container(border=True):
        _title_box("Where the model is right and wrong", NAVY, "#FFFFFF")
        cm_left, cm_right = st.columns([3, 2])

        with cm_left:
            view = st.radio("Show", ["Share of each actual outcome", "Bill counts"], horizontal=True)
            cm = (pd.crosstab(preds["outcome"], preds["pred"])
                    .reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0))
            labels = [OUTCOME[c] for c in [1, 2, 3]]
            if view == "Bill counts":
                z, fmt = cm.values, "d"
            else:
                z, fmt = cm.div(cm.sum(axis=1), axis=0).values, ".0%"

            fig = px.imshow(z, x=labels, y=labels, text_auto=fmt, color_continuous_scale=["#FBF1D0", GOLD],
                            labels=dict(x="Predicted", y="Actual", color=""), aspect="auto")
            fig.update_traces(hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z}<extra></extra>")
            fig.update_layout(height=360, margin=dict(l=90, r=20, t=10, b=70),
                              coloraxis_showscale=False, font=dict(color=NAVY),
                              paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
            fig.update_xaxes(automargin=True, title_standoff=14, title_font=dict(color=NAVY, size=14),
                             tickfont=dict(color=NAVY, size=13))
            fig.update_yaxes(automargin=True, title_standoff=14, title_font=dict(color=NAVY, size=14),
                             tickfont=dict(color=NAVY, size=13))
            st.plotly_chart(fig, width="stretch", theme=None)

        with cm_right:
            recall = np.diag(cm.values) / cm.sum(axis=1).values
            law_missed = cm.loc[3, [1, 2]]
            st.markdown(
                f"- **Died:** {recall[0]:.0%} identified correctly.\n"
                f"- **Passed one chamber:** the hardest outcome ({recall[1]:.0%}). At introduction, "
                "these bills look a lot like bills that die.\n"
                f"- **Became law:** {recall[2]:.0%} identified. When the model misses a law, it "
                f"usually predicts the bill will die ({law_missed[1]} bills) rather than pass one "
                f"chamber ({law_missed[2]} bills).\n\n"
                "The model is conservative: when unsure, it predicts the most common outcome."
            )

    # ---- 5. Feature importance -----------------------------------------------
    with st.container(border=True):
        _title_box("What the model relies on", GOLD, NAVY)
        n_feat = st.slider("Number of features", min_value=5, max_value=25, value=12)
        top = importance.head(n_feat).iloc[::-1].copy()   # reversed so the largest bar is on top
        top["label"] = top["feature"].map(FEATURE_LABELS).fillna(top["feature"])

        fig = go.Figure(go.Bar(
            x=top["importance_mean"], y=top["label"], orientation="h",
            marker_color=NAVY,
            error_x=dict(type="data", array=top["importance_std"], color=GRAY, thickness=1),
            customdata=top[["feature", "importance_std"]],
            hovertemplate="%{y}<br>column: %{customdata[0]}<br>"
                          "drop in AP: %{x:.4f} ± %{customdata[1]:.4f}<extra></extra>"))
        fig.update_layout(xaxis_title="Drop in AP (became law) when the feature is shuffled",
                          height=max(320, 28 * n_feat), margin=dict(l=20, r=20, t=10, b=70),
                          font=dict(color=NAVY), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fig.update_xaxes(range=[0, float((top["importance_mean"] + top["importance_std"]).max()) * 1.05],
                         gridcolor="#E3E7EE", linecolor=NAVY, automargin=True, title_standoff=14,
                         title_font=dict(color=NAVY, size=14), tickfont=dict(color=NAVY, size=13))
        fig.update_yaxes(linecolor=NAVY, automargin=True, tickfont=dict(color=NAVY, size=13))
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption(
            "Permutation importance on the 118th Congress: each feature is randomly shuffled and we "
            "measure how much worse the model gets at ranking laws. Bigger drop = more important. "
            "Features that carry the same information (like the two title-naming features) split "
            "their importance, so each looks smaller than the pair really is."
        )

        with st.expander("Which direction do the top features push? (partial dependence)"):
            _pd_file = RES / "partial_dependence.csv"
            if _pd_file.exists():
                _pdd = pd.read_csv(_pd_file)
                _feats = list(dict.fromkeys(_pdd["feature"]))
                fig = make_subplots(rows=1, cols=len(_feats), shared_yaxes=True, horizontal_spacing=0.04,
                                    subplot_titles=[FEATURE_LABELS.get(f, f) for f in _feats])
                _ymin = float(_pdd.loc[_pdd["kind"] == "curve", "y"].min())
                for i, f in enumerate(_feats, start=1):
                    c = _pdd[(_pdd["feature"] == f) & (_pdd["kind"] == "curve")]
                    dec = _pdd[(_pdd["feature"] == f) & (_pdd["kind"] == "decile")]
                    fig.add_trace(go.Scatter(
                        x=c["x"], y=c["y"], mode="lines", line=dict(color=NAVY, width=3),
                        fill="tozeroy", fillcolor="rgba(19,41,75,0.08)",
                        hovertemplate="%{x:,.1f}<br>Average predicted chance: %{y:.1%}<extra></extra>"),
                        row=1, col=i)
                    fig.add_trace(go.Scatter(
                        x=dec["x"], y=[_ymin] * len(dec), mode="markers",
                        marker=dict(symbol="line-ns", size=14, color=GOLD, line=dict(color=GOLD, width=2)),
                        hovertemplate="Typical bills fall here: %{x:,.1f}<extra></extra>"),
                        row=1, col=i)
                    fig.update_xaxes(title_text=FEATURE_LABELS.get(f, f), row=1, col=i)
                fig.update_yaxes(tickformat=".0%", rangemode="tozero")
                fig.update_yaxes(title_text="Average predicted chance of becoming law", row=1, col=1)
                fig.update_layout(showlegend=False, height=380, margin=dict(l=20, r=20, t=50, b=20))
                fig.update_annotations(font=dict(color=NAVY, size=14))
                st.plotly_chart(fig, width="stretch")
            else:
                st.image(str(FIG / "final_partial_dependence.png"), width="stretch")
            st.markdown(
                "Each curve shows the model's average predicted probability of becoming law as one "
                "feature changes, with everything else about each bill held as it was. Read the "
                "**shape**, not the height: the forest's probabilities run higher than the real "
                "1.6% rate because it upweights rare outcomes during training. Tick marks at the "
                "bottom show where most bills fall; the flat right-hand ends rest on very few bills."
            )

with tab4:
    page_quote("clustering")
    clustering.render()


# ---- shared helpers for the two text-only tabs ----------------------------
def drop_list(items):
    """Each item is text, or (title, detail): the detail opens when the title is clicked."""
    for item in items:
        if not item:
            continue
        if isinstance(item, (tuple, list)):
            with st.expander(f"**{item[0]}**"):
                st.markdown(item[1])
        else:
            st.markdown(f"- {item}")


def banner(headline, intro):
    st.markdown(
        f"""<div style="border-left:6px solid {GOLD}; background:#F7F4EA; border-radius:6px; padding:18px 24px; margin:6px 0 18px 0;">
        <div style="color:{NAVY}; font-size:1.6rem; font-weight:700; line-height:1.3;">{headline}</div>
        <div style="color:{NAVY}; font-size:1.05rem; margin-top:8px;">{intro}</div></div>""",
        unsafe_allow_html=True)


def card(title, items, dark):
    bg, fg = (NAVY, "#FFFFFF") if dark else ("#FBF1D0", NAVY)
    border = "" if dark else f"border:2px dashed {GOLD};"
    def _li(i):
        if isinstance(i, (tuple, list)):
            head, detail = i
            return (f'<li><details><summary style="cursor:pointer; font-weight:600;">{head}</summary>'
                    f'<div style="margin:6px 0 4px 0; font-weight:400;">{detail}</div></details></li>')
        return f"<li>{i}</li>"
    lis = "".join(_li(i) for i in items if i)
    return (f'<div style="background:{bg}; color:{fg}; {border} border-radius:12px; padding:20px 24px; height:100%;">'
            f'<div style="font-size:1.25rem; font-weight:700; margin-bottom:8px; color:{fg};">{title}</div>'
            f'<ul style="margin:0; padding-left:1.2rem; line-height:1.7;">{lis}</ul></div>')


# =====================================================================
# LIMITATIONS TAB: specific to OUR model and the information it has.
# Everything to write is in the TEXT block (plain strings; "" hides one).
# =====================================================================
with tab6:
    page_quote("limitations")
    TEXT = {
        "headline": "The constraints and choices behind our model",
        "intro": ("As with any predictive analytics, we made several decisions while building and testing our model "
                  "that affect its performance. Consequently, we could have done a number of things differently "
                  "but correctly that would have resulted in a different model with different predictions."),
        "decisions": [
            ("Variable inclusion, imputation and cleaning", """
**Missing data.** Overall, the amount of missing data was small. Most of the bills missing core sponsor data (such as majority status, ideology, vote share or seniority) were introduced by delegates or were placeholder bills. As a result, we decided to drop bills with missing data from our data set, with one notable exception.

For the lagged LES (Legislative Effectiveness Score) variable, we could not include current LES scores, because LES is computed from a legislator's success with the bills they submit, so the current score would leak information about the outcomes we are trying to predict (including those of the 118th Congress, our test set). As a result, we lagged the LES scores by one Congress. Consequently, we were missing LES scores for any new member of Congress. This missingness accounted for about 11% of the bills in our data set. To compensate, we used a combination of a binary variable (LES present/absent) and the lagged LES scores. For those members the score is set to 0 and the binary variable flags it as absent, so the model can tell a missing score apart from a real score of 0.

*Documented in full for reproducibility: each step below names the script that does it.*

**Bills** (govinfo XML, `parse_bill_status.py`)
- Kept only four bill types that can become law: HR, S, HJRes, SJRes
- Skipped files with broken XML or a missing bill type
- Counted only original cosponsors because total cosponsors grows after introduction
- Used the title as introduced, fell back to the latest title when it was missing, and flagged those bills

**Outcome labels** (`build_labels.py`)
- Used Library of Congress action codes
- Labeled each bill from its full action history: became law (code 36000), passed its own chamber (House 8000 / Senate 17000), otherwise died
- Bills with no recorded actions were labeled died

**Members** (`load_members.py`, `build_les_features.py`)
- Dropped the president from Voteview
- Standardized column names across House and Senate effectiveness scores and kept only the columns both share
- Dropped one House member with no ICPSR ID (couldn't be joined)
- Used only the last Congress's effectiveness score (lagged) because the current score is built from bill outcomes. Freshmen got a 0 and a missing flag

**Joining** (`build_bill_table.py`)
- Fixed member IDs that differ between Voteview and the effectiveness data (like Van Drew, Sinema, Manchin, and Specter after his party switch)
- Removed duplicate rows for members who served in both chambers in the same Congress
- Used left joins with checks that the bill count never changed

**Model-ready table** (`build_model_ready.py`)
- Dropped bills missing core sponsor data (majority status, ideology, vote share, seniority), mostly delegates and placeholder bills
- Corrected majority status for mid-Congress party switchers (Specter, Griffith, Van Drew) by introduction date
- Counted Senate independents who caucus with the majority as majority members
- Grouped independents and Libertarians into "Other"
- Filled missing policy areas with "Unknown"
- Left out every column measured after introduction (law counts, actions) to avoid leakage

**Model preprocessing** (`model_setup.py`)
- Dropped ID-only columns (bill ID, dates, member IDs, state)
- One-hot encoded categories, grouping rare categories (fewer than 20 bills) as "infrequent"
- Standardized numeric features for the logistic regression; the tree models used them unscaled
"""),
            ("Class weighting", """
As a result of such a large class imbalance, we found it necessary to use weighting when training our model. Class weighting does not change the data, but it does alter the loss function. Specifically, the weighting multiplies the error associated with each class by its weight. As a result, we train the model so that errors on low frequency classes are larger mistakes than errors on high frequency classes.

Without the weights, the model mostly trains on the errors for the high frequency classes because their errors are larger in number, which results in errors on the low frequency classes being largely ignored. With the weightings, we make the errors on low frequency classes consequential in the loss function, thereby increasing their influence on model predictions.

We used cross-validation, run on the training Congresses only (never the 118th Congress test set), to pick the best weighting values for our logistic regressions. They ended up being weights of 1 (bill died), 5 (bill passed its own chamber), and 5 (became law). The Random Forest did not use these weights. It used the built-in "balanced" setting, which gives each class a weight based on how rarely it appears.

We would have been justified in choosing not to weight our classes. Weighting can lead to more variability and instability in the model, less generalization, and a shift of the predicted probabilities away from the true probabilities. However, for models with high class imbalances, we argue that the loss function can be biased against low frequency classes and that weighting compensates for this bias.
"""),
            ("Regularization", """
For regularization, we only cross validated lambdas using lasso. We did this strategically. Our model has an extremely high number of redundant features that co-vary, many of which are measuring practically the same underlying construct. We needed regularization that would be highly selective with which features were included in the final model. Specifically, for the logistic regression that included the TF-IDF analysis, we added over 1000 word columns to the model. For efficiency and ease of use, we needed to pare the number of predictors down to a manageable number.

We specifically chose lasso also because of the way that it handles shared variance between predictors. Lasso gives all of the shared variance to the predictor that has the largest influence and then leaves the other predictors that share the variance with only their unique variance. This process leads to most of these predictors being pushed out of the model. It also leads to the kept feature acting as a representative for the other features. The predictor that is kept carries all of the shared variance rather than just a share of it (although lasso still shrinks every coefficient somewhat toward zero).

This "winning predictor" could be reliant on the sample and could vary depending on the sample. However, if the model has several redundant predictors that are functionally equivalent (as in our model), then this process merely reduces complexity as well as random noise.

With ridge, the shared variance is split amongst the predictors. As a result, all of the predictors are kept in the model (keeping predictors is also a function of how ridge applies the penalty proportionally to explanatory power), and none of their coefficients match the actual relative variance that the predictors explain, only a fraction of what they explain. Hence, understanding an individual predictor's explained variance to the model from its influence on the model (coefficient) is nearly impossible (that is, relative to the other predictors). Elastic net does a little bit of both: it can push variables out of the model as in lasso, but it has the same limitation as ridge in that it shares the variance equally among predictors. As a result, we prefer lasso.

We could have correctly used ridge or elastic net, and that change would undoubtedly have affected the model and its predictions. For reproducibility purposes, we felt it important to highlight this decision and provide our rationale.
"""),
        ],
        
        "has_title": "What our model has",
        "has_items": [
            (
                "Sponsor characteristics",
                "We use the sponsor's party, ideology, seniority, majority party status, and committee positions to understand their experience and influence in Congress."
            ),
            (
                "Initial legislative support",
                "We know how many original cosponsors a bill has and whether it has bipartisan support. We only consider support at the time of introduction."
            ),
            (
                "Bill characteristics",
                "We use the bill's policy area, type, chamber of origin, and information from its title."
            ),
            (
                "Historical legislative effectiveness",
                "We use the sponsor's legislative effectiveness score from the previous Congress to capture their past success in advancing legislation."
            ),
            (
                "Legislative timing",
                "We know how many days a bill has left to become law when it is introduced."
            ),
        ],


        "lacks_title": "What our model doesn't have",
        "lacks_items": [("Class Balance", "Our data is heavily biased towards bills that die, since that is reflective of bill passage rates in the real world. A model based on classification has a harder time making accurate decisions when it does not have enough information about one class in relation to the other unless further wrangling is done (weights). Our imbalance is very strong, so even with weights the model likely is unable to make as accurate classifications as it could with more balanced data."),
                        ("Explicit Interaction Effects", "We do not include explicit interaction effects in our model because of the vast amount of predictors we already had, and the random forest set up finds complex feature interactions that gets combined across trees. The interactions are not explicit once the random forest combines it's findings across trees."),
                        ("Variable Interpretability", "Due to the nature of a random forests, we lose some interpretability in our model. Unlike a single tree, a random forest includes many trees which each include different samples and different features. Variables are easier to follow and interpet in linear (less complex) models.")],
        "effects_title": "How that limits our predictions",
        "effects_items": [("Limited predictive ability", "We were only able to correctly detect 36% of the laws. When our model predicts that a bill will become law, it is right about 33% of the time (97 of the 292 bills it flagged), not 100%. We are not wrong just every now and again, but often. On a brighter note, the model rarely flags a bill that goes on to die: it wrongly flagged only about 1% of the bills that did not become law."), ("No ability to update predictions after introduction", "If anything about the bill changes after it is introduced, our model will not update its prediction."), ("Closed doors, small window", "We only have the information that is available at the time a bill is introduced. Other information is not accessible in bulk, only by looking at one specific bill at a time, which is not feasible for 10,000+ bills.\n\nAdditionally, we do not know what deals members of Congress make or what conversations they have with one another. These doors are closed. All we have is this small window."), ("A changing Congress", "Different Congresses have different mixes of older and newer members, Republicans and Democrats, and other specific proportions. We did not include the overall make-up of each Congress."), ("External events", "COVID, recession, war, and other external events all influence which bills pass, and we did not include any of them in the model."), ("Titles, not the full bill", "We did not include information from the full bills themselves, including a full text analysis. These features might provide more predictive power above and beyond the features our model used.")],
        "caution_title": "How to read our results",
        "caution_items": [("Limited predictive ability", "We were only able to correctly detect 36% of the laws. When our model predicts that a bill will become law, it is right about 33% of the time (97 of the 292 bills it flagged), not 100%. We are not wrong just every now and again, but often. On a brighter note, the model rarely flags a bill that goes on to die: it wrongly flagged only about 1% of the bills that did not become law."), ("Causation versus association", "We cannot assume that our predictors cause (increase or decrease) any outcome. We can only say that certain outcomes tend to co-occur with certain predictors more than others. In other words, the predictors are related to the outcomes. For example, in our data, bills from majority-party sponsors became law more often (3.7% versus 2.1%), but that does not mean that majority status is what makes a bill pass."), ("Overgeneralization: Time matters", "The further in time a Congress is from the data the model was trained on, the less well the model will reflect that Congress. Our model was trained on the 109th–117th Congresses and tested on the 118th, so we cannot say how well it would do on a much later or earlier Congress."), ("Probabilities are not true chances", "Because we weighted laws more heavily so the model would pay attention to them (by a factor of 5 in our logistic regressions, and with the built-in \"balanced\" setting in the Random Forest), the predicted probabilities are inflated, roughly 5 times too high in the middle of the range, in line with the weights we used. On average, our model predicts about a 10% chance of becoming law, when only 1.6% of bills actually do. For example, bills given a 20–30% chance became law about 4–5% of the time. The probabilities are best used to rank bills against each other, not to be read as true chances.")],
    }
    st.header("Limitations")
    banner(TEXT["headline"], TEXT["intro"])
    st.subheader("Decisions we made")
    drop_list(TEXT["decisions"])
    st.markdown("")
    st.subheader("What our model can and can't see")
    l_col, r_col = st.columns(2)
    l_col.markdown(card(TEXT["has_title"], TEXT["has_items"], dark=True), unsafe_allow_html=True)
    r_col.markdown(card(TEXT["lacks_title"], TEXT["lacks_items"], dark=False), unsafe_allow_html=True)
    st.markdown("")
    e_col, c_col = st.columns(2)
    for col, (t, it), (bg, fg) in zip((e_col, c_col),
                                      ((TEXT["effects_title"], TEXT["effects_items"]),
                                       (TEXT["caution_title"], TEXT["caution_items"])),
                                      ((NAVY, "#FFFFFF"), (GOLD, NAVY))):
        with col:
            st.markdown(
                f'<div style="background:{bg}; color:{fg}; border-radius:8px; padding:10px 16px; '
                f'font-size:1.25rem; font-weight:700; margin-bottom:10px;">{t}</div>',
                unsafe_allow_html=True)
            with st.container(key="gold_list" if bg == GOLD else "navy_list"):
                drop_list(it)


# =====================================================================
# TRANSPARENCY TAB: only for the public, pointing people to who they can
# ask for information they can't currently get.
# =====================================================================
with tab5:
    page_quote("transparency")
    TEXT = {
        "headline": "How can we increase the transparency of bill passage to those that it affects?",
        "intro": "We have information about a bill at its introduction. The later record of what happens to it is only partly public, and the reasons behind it, such as negotiations and deals, are not. The committee is where the paper trail goes cold.",
        "ask_title": "Information that should be available but is not, or is withheld from the public",
        "ask_items": [("Committee meeting minutes", "Committees keep records of their meetings and markups, but they are transferred to the National Archives and are generally closed to the public for 30 years (House) or 20 years (Senate). Some stay closed for 50 years, such as House executive sessions."), ("Why a bill never got a hearing or a vote", "In the House, the committee chair sets the agenda and has primary authority over scheduling hearings and markups. A committee's calendar lists every bill referred to it and the actions taken on it, but we found nothing that requires a chair to record or explain a decision not to take a bill up. The Senate works similarly: the chair has primary decision-making authority over which bills are marked up, and members can only request a meeting, with the chair still presiding. The record shows that a bill stalled, but not who decided it or why."), ("Party conference minutes", "The Senate's Democratic and Republican conferences have kept minutes of their meetings since 1903 and 1911, and the Senate Historical Office has published editions of the older minutes. We could not confirm whether recent minutes are available to the public.")],
        "who_title": "Who to ask",
        "who_items": [
            ("The committee the bill was referred to",
             "The committee that holds the bill is the office that made the decisions on it. Its staff can tell you what the committee's records show, "
             "such as whether a hearing or markup was held and where its calendar lists the bill. The chair sets the agenda, so the chair's office is where a question about why a bill was never scheduled belongs."),
            ("The bill's sponsor",
             "The sponsor's office can tell you what happened to the bill from their side, including whether they asked for a hearing and what they were told."),
            ("Your own representative and senators",
             "Members of Congress answer to their constituents. Their offices can ask a committee for information on your behalf, "
             "and a public request from a constituent is harder to ignore than one from an outsider."),
            ("The National Archives, for older committee records",
             "Once committee records are transferred to the National Archives, access requests go there. They are generally closed for 30 years (House) or 20 years (Senate), but you can ask what is available and when it opens."),
        ],
        "how_title": "How to ask",
        "how_items": [
            ("Check the bill's actions on Congress.gov",
             "Open the bill's page on Congress.gov and look at its Actions to see whether a committee report was issued. "
             "Not every bill gets a report. Reports accompany a measure when a committee sends it to the full chamber, "
             "and most bills never leave committee, so most have no report. That is where the paper trail goes cold."),
            ("Read the committee report, if there is one",
             "When a committee approves a bill and sends it to the full chamber, it often issues a report explaining the bill's purpose, "
             "its amendments, the reasons for approval and a section-by-section analysis. You can search for committee reports on Congress.gov or GovInfo."),
            ("If the two chambers went to conference, find the conference report",
             "If the House and Senate pass different versions of a bill, they sometimes go to conference to negotiate a compromise, and conference reports are printed in the Congressional Record. "
             "Conference committees are rare: the chambers usually settle their differences by passing amendments back and forth."),
            ("See who lobbied on a bill",
             "Lobbying firms and organizations file quarterly reports that list the issues they lobbied on, including bill numbers where practicable, and which chambers or agencies they contacted. "
             "The reports can be searched on LDA.gov. They show who lobbied on what, not what was said."),
            ("Read the floor debate, if the bill reached the floor",
             "The Congressional Record publishes the debates held on the floor of the House and Senate, so you can see who spoke for and against a bill. "
             "Only bills that reach the floor have a debate, and most bills never do."),
        ],
        "links": [   # (label, url): add only links you have checked
            ("About Committee Reports of the U.S. Congress (Congress.gov)", "https://www.congress.gov/help/committee-reports"),
            ("How to Find Committee and Conference Reports (Senate.gov)", "https://www.senate.gov/committees/how_to_committee_conference_reports.htm"),
            ("Debates of Congress: the Congressional Record (Library of Congress guide)", "https://guides.loc.gov/legislative-history/debates-of-congress"),
            ("House Committee Chairs: Considerations (Congressional Research Service)", "https://www.everycrsreport.com/files/20121025_RL34679_f6843ee75c3640dcc586ea0640526f52c25cd643.html"),
            ("LDA.gov: search lobbying disclosure reports", "https://lda.gov/system/public/"),
            ("The Committee Markup Process in the Senate (Congressional Research Service)", "https://www.everycrsreport.com/reports/R48298.html"),
            ("Party Conference Minutes (Senate.gov)", "https://www.senate.gov/about/parties-leadership/party-conference-minutes.htm"),
            ("Rules of Access to the Records of Congress (National Archives)", "https://www.archives.gov/legislative/research/rules-of-access.html"),
        ],
    }
    st.header("Transparency")
    banner(TEXT["headline"], TEXT["intro"])
    a_col, w_col = st.columns(2)
    a_col.markdown(card(TEXT["ask_title"], TEXT["ask_items"], dark=True), unsafe_allow_html=True)
    w_col.markdown(card(TEXT["who_title"], TEXT["who_items"], dark=False), unsafe_allow_html=True)
    st.markdown("")
    st.subheader(TEXT["how_title"])
    drop_list(TEXT["how_items"])
    if TEXT["links"]:
        st.subheader("Where to look")
        for label, url in TEXT["links"]:
            st.markdown(f"- [{label}]({url})")
