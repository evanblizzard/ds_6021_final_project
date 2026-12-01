from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import re

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Congressional Bill Outcome Predictor", layout="wide")

st.title("Congressional Bill Outcome Predictor")
st.caption("DS 6021 | Predictive Modeling Final Project")

# Paths are built from this file's location, so the app works no matter
# which folder it's launched from (your laptop or Streamlit Cloud).
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"

OUTCOME = {1: "Died", 2: "Passed chamber", 3: "Became law"}
BLUE = "#257de0"   # single series color
GRAY = "#8a8a8a"   # reference lines (base rate, baselines)

# Plain-English names for features, used in charts. Anything not listed
# falls back to its column name.
FEATURE_LABELS = {
    "t_designate": "Title names or designates something",
    "title_n_words": "Words in title",
    "commemorative": "Commemorative bill (post office, coin, medal)",
    "n_original_bipartisan": "Bipartisan original cosponsors",
    "n_original_cosponsors": "Original cosponsors",
    "policy_area": "Policy area",
    "is_bipartisan": "Has any bipartisan cosponsor",
    "days_left_in_congress": "Days left in Congress at introduction",
    "type": "Bill type",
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
    "nominate_dim1": "Sponsor ideology (DW-NOMINATE)",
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


@st.cache_data
def precision_recall_at_k(preds):
    """For every k, the share of the top-k bills (ranked by P(law)) that became
    law, and the share of all laws found in the top k."""
    is_law = (preds.sort_values("p_law", ascending=False)["outcome"] == 3).to_numpy()
    found = np.cumsum(is_law)
    k = np.arange(1, len(is_law) + 1)
    return pd.DataFrame({"k": k, "laws_found": found,
                         "precision": found / k, "recall": found / is_law.sum()})


preds = load_predictions()
test_metrics = load_test_metrics()
cv_comp = load_cv_comparison()
importance = load_importance()
pak = precision_recall_at_k(preds)

base_rate = (preds["outcome"] == 3).mean()
n_laws = int((preds["outcome"] == 3).sum())


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab0, tab1, tab2, tab3 = st.tabs(["Overview", "Predict a Bill", "Explore the Data", "Model Performance"])

with tab0:
    st.header("Overview")

    # ---- What the model can and can't see --------------------------------
    st.subheader("What our model can and can't see")

    # Each stage: (name, is it in our data?, what happens there)
    STAGES = [
        ("1. Introduction", True,
         ["Sponsor: party, majority status, ideology, seniority, past effectiveness",
          "Support: cosponsors and bipartisan cosponsors",
          "The bill: title, policy area, type, chamber",
          "Timing: days left in the Congress"]),
        ("2. Committee", False,
         ["Is it referred, given a hearing, marked up?"]),
        ("3. Floor", False,
         ["Does leadership schedule a vote?",
          "Is it folded into a larger package?"]),
        ("4. Other chamber", False,
         ["Does the other chamber take it up and pass it?"]),
        ("5. President", False,
         ["Signed or vetoed?"]),
    ]

    cols = st.columns([1.6, 1, 1, 1, 1])   # first box wider: it holds the most text
    for col, (stage, seen, items) in zip(cols, STAGES):
        with col.container(border=True, height=380):
            st.markdown(f"**{stage}**")
            if seen:
                st.success("In our data", icon=":material/check_circle:")
            else:
                st.caption(":material/visibility_off: Not in our data")
            st.markdown("\n".join(f"- {item}" for item in items))

    st.markdown(
        "Our model only sees the first stage: the public record on the day a bill is introduced. "
        "Everything after that is decided in later steps that aren't part of that record. "
        "That's why some outcomes are easy to predict and others aren't."
    )

        # ---- Evidence: the model's biggest surprises -------------------------
    st.markdown("#### What that looks like in the 118th Congress")

    # Rank every bill by P(law): #1 = the model's most likely law
    ranked = preds.assign(rank=preds["p_law"].rank(ascending=False, method="min").astype(int))
    n_bills = len(ranked)

    def short(title, n=90):
        """Naming bills have very long titles; show just the name being given."""
        named = re.search(r'"([^"]+)"', title)
        if title.lower().startswith("to designate") and named:
            return f'Naming the "{named.group(1)}"'
        return title if len(title) <= n else title[:n].rstrip() + "…"

    surprise_laws = ranked[ranked["outcome"] == 3].nsmallest(5, "p_law")
    sure_things = ranked[ranked["outcome"] == 1].nlargest(5, "p_law")

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Laws the model didn't see coming**")
        st.caption("Became law, but the model ranked them among the least likely bills")
        for _, b in surprise_laws.iterrows():
            st.markdown(f"- {short(b['title'])}  \n"
                        f"  <small>{b['policy_area']} · ranked #{b['rank']:,} of {n_bills:,}</small>",
                        unsafe_allow_html=True)

    with right.container(border=True):
        st.markdown("**Sure things that died**")
        st.caption("Ranked among the most likely to become law, but never did")
        for _, b in sure_things.iterrows():
            st.markdown(f"- {short(b['title'])}  \n"
                        f"  <small>{b['policy_area']} · ranked #{b['rank']:,} of {n_bills:,}</small>",
                        unsafe_allow_html=True)

    st.caption(
        "The easiest bills to predict are ceremonial, like post office namings, which usually pass. "
        "The surprises are substantive policy bills whose fate was decided after introduction."
    )
with tab1:
    st.header("Predict a Bill")
    st.text_area("Enter a bill title")

with tab2:
    st.header("Explore the Data")

with tab3:
    st.header("Model Performance")
    st.write(
        "Our final model is a **random forest** trained on bills from the 109th–117th "
        "Congresses and tested once on the 118th Congress (2023–2024), which it never saw "
        "during training or model selection."
    )

    # ---- 1. Headline numbers ------------------------------------------------
    rf_test = test_metrics.loc[test_metrics.index.str.startswith("RF: 118")].iloc[0]
    rf_cv = cv_comp.set_index("model").loc["rf"]
    top100 = pak.loc[pak["k"] == 100].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Macro-F1 (118th)", f"{rf_test['f1_macro']:.3f}",
              delta=f"{rf_test['f1_macro'] - rf_cv['f1_tuned']:+.3f} vs. CV", delta_color="off",
              help="Average F1 across the three outcomes, so rare outcomes count as much as common ones.")
    c2.metric("AP for 'became law'", f"{rf_test['ap_law']:.3f}",
              delta=f"{rf_test['ap_law'] / base_rate:.0f}× random", delta_color="off",
              help="How well the model ranks bills that became law above those that didn't. "
                   "A random ranking scores the base rate.")
    c3.metric("Laws in its top 100", f"{int(top100['laws_found'])} of 100",
              delta=f"{top100['precision'] / base_rate:.0f}× random", delta_color="off",
              help="Of the 100 bills the model ranked most likely to become law, how many did.")
    c4.metric("Base rate: became law", f"{base_rate:.1%}",
              help=f"Only {n_laws:,} of {len(preds):,} bills in the 118th Congress became law.")

    st.divider()

    # ---- 2. Model comparison -------------------------------------------------
    st.subheader("How the models compared")
    left, right = st.columns(2)

    with left:
        st.markdown("**Cross-validation (109th–117th Congress)**")
        cv_table = (cv_comp.assign(model=cv_comp["model"].map(
                        {"rf": "Random forest", "gb": "Gradient boosting"}).fillna(cv_comp["model"]))
                    .rename(columns={"model": "Model", "f1_argmax": "Macro-F1",
                                     "f1_tuned": "Macro-F1 (tuned class weights)",
                                     "ap_law": "AP (became law)"})
                    [["Model", "Macro-F1", "Macro-F1 (tuned class weights)", "AP (became law)"]])
        st.dataframe(cv_table.round(3), hide_index=True, width="stretch")

    with right:
        st.markdown("**Held-out test (118th Congress)**")
        test_table = (test_metrics.loc[~test_metrics.index.str.contains("CV")]
                      .rename(index={"RF: 118th (test)": "Random forest",
                                     "Always died: 118th (test)": "Always predict 'died'"})
                      .rename(columns={"f1_macro": "Macro-F1", "bal_acc": "Balanced accuracy",
                                       "acc": "Accuracy", "ap_law": "AP (became law)"}))
        st.dataframe(test_table.round(3), width="stretch")

    st.caption(
        "Why random forest: it and gradient boosting finished within cross-validation noise of "
        "each other, and the random forest needed no extra class reweighting because its "
        "balanced class weights already handled the imbalance. Note that always predicting "
        "'died' gets higher accuracy while finding zero laws, which is why we use macro-F1."
    )

    st.divider()

    # ---- 3. Precision among top-ranked bills (interactive) -------------------
    st.subheader("If you only read the bills the model ranks highest…")
    k = st.slider("Number of top-ranked bills to read", min_value=10, max_value=2000,
                  value=100, step=10)
    row = pak.loc[pak["k"] == k].iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Became law", f"{int(row['laws_found'])} of {k}")
    m2.metric("Precision", f"{row['precision']:.0%}",
              delta=f"{row['precision'] / base_rate:.1f}× random", delta_color="off")
    m3.metric("Share of all laws found", f"{row['recall']:.0%}",
              help=f"Out of all {n_laws} bills that became law in the 118th Congress.")

    curve = pak.loc[pak["k"] <= 2000]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve["k"], y=curve["precision"], mode="lines", name="Precision",
        line=dict(color=BLUE, width=2),
        hovertemplate="Top %{x} bills<br>%{y:.0%} became law<extra></extra>"))
    fig.add_hline(y=base_rate, line=dict(color=GRAY, dash="dash", width=1),
                  annotation_text=f"Random pick ({base_rate:.1%})", annotation_position="top right")
    fig.add_vline(x=k, line=dict(color=GRAY, width=1))
    fig.update_layout(xaxis_title="Top k bills by predicted P(law)",
                      yaxis_title="Share that became law", yaxis_tickformat=".0%",
                      height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    st.plotly_chart(fig, width="stretch")

    st.divider()

    # ---- 4. Confusion matrix -------------------------------------------------
    st.subheader("Where the model is right and wrong")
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

        fig = px.imshow(z, x=labels, y=labels, text_auto=fmt, color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual", color=""), aspect="auto")
        fig.update_traces(hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z}<extra></extra>")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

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

    st.divider()

    # ---- 5. Feature importance -----------------------------------------------
    st.subheader("What the model relies on")
    n_feat = st.slider("Features to show", min_value=5, max_value=25, value=12)
    top = importance.head(n_feat).iloc[::-1].copy()   # reversed so the largest bar is on top
    top["label"] = top["feature"].map(FEATURE_LABELS).fillna(top["feature"])

    fig = go.Figure(go.Bar(
        x=top["importance_mean"], y=top["label"], orientation="h",
        marker_color=BLUE,
        error_x=dict(type="data", array=top["importance_std"], color=GRAY, thickness=1),
        customdata=top[["feature", "importance_std"]],
        hovertemplate="%{y}<br>column: %{customdata[0]}<br>"
                      "drop in AP: %{x:.4f} ± %{customdata[1]:.4f}<extra></extra>"))
    fig.update_layout(xaxis_title="Drop in AP (became law) when the feature is shuffled",
                      height=max(320, 28 * n_feat), margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Permutation importance on the 118th Congress: each feature is randomly shuffled and we "
        "measure how much worse the model gets at ranking laws. Bigger drop = more important. "
        "Features that carry the same information (like the two title-naming features) split "
        "their importance, so each looks smaller than the pair really is."
    )

    with st.expander("Which direction do the top features push? (partial dependence)"):
        st.image(str(FIG / "final_partial_dependence.png"), width="stretch")
        st.markdown(
            "Each curve shows the model's average predicted probability of becoming law as one "
            "feature changes, with everything else about each bill held as it was. Read the "
            "**shape**, not the height: the forest's probabilities run higher than the real "
            "1.6% rate because it upweights rare outcomes during training. Tick marks at the "
            "bottom show where most bills fall; the flat right-hand ends rest on very few bills."
        )
