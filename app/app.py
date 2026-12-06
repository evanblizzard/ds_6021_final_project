import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import re
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, auc

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so app/clustering.py imports from anywhere
import clustering  # noqa: E402  (the Clustering tab)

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

DATA = ROOT / "data" / "processed"

OUTCOME = {1: "Died", 2: "Passed chamber", 3: "Became law"}
# Navy and gold palette for a white page (matches .streamlit/config.toml)
NAVY = "#13294B"   # main series color
GOLD = "#B8860B"   # accent (darker gold so it reads on white)
GRAY = "#8a8a8a"   # reference lines (base rate, baselines)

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
    return pd.read_csv(DATA / "clean_full_titleZ.csv")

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


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab0, tab1, tab2, tab4, tab3 = st.tabs(["Overview", "Predict a Party", "Explore the Data", "Clustering", "Model Performance"])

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

    st.header("Predict a Party")
    st.write("Predict the sponsor's political party based on a bill's title.")
    
    user_title = st.text_input("Enter a bill title or word")

    if st.button('Predict Party'):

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
                                  'Republican': 'rosybrown'},
            category_orders={"Sponsor Party": ["Democrat", "Republican"]}
        )

        st.plotly_chart(fig, use_container_width = True)


    st.subheader('More About the Bill Title Model')
    st.write('''

    We wanted to see what other insights our data could offer us,
    so we took a look at text analysis with the bill titles. The split between 
    sponsor parties was much more even than the split between bill outcomes, and 
    we thought it would be interesting to see whether language used in proposed bills 
    could actually tell us anything about those who proposed them. 

    There are several ways to analyze text, and we tested bag-of-words and TF-IDF methods. 
    Bag-of-words analyzes text based on how many times words appear, while TF-IDF analyzes 
    the importance of a word in a title compared to how many times it shows up in all of the data. 

    ''')

    col1, col2 = st.columns(2)
    with col1:

        # Confusion Matrix
        y_pred = text_model.predict(title_test['X_test'].fillna(''))
        cm_title = pd.crosstab(title_test["y_test"], y_pred)
        z, fmt = cm_title.values, "d" 
        fig = px.imshow(z, x=['D', 'R'], y=['D','R'], text_auto=fmt, 
                        color_continuous_scale=["#EEF1F6", NAVY],
                        labels=dict(x="Predicted", y="Actual", color=""), aspect="auto")
        fig.update_traces(hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z}<extra></extra>")
        fig.update_layout(title = "Party Predictions",
                        coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    with col2:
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
        fig.update_layout(title_y = 0.956)
        st.plotly_chart(fig, use_container_width=True)


 
    # Bar graph of policy areas
    count_df = clean_titles.groupby('policy_area')['sponsor_party'].value_counts().reset_index(name = 'count')
   
    fig = px.bar(
        count_df,
        y = "policy_area",
        x='count',
        color = 'sponsor_party',
        barmode = "group",
        color_discrete_sequence = [NAVY, 'rosybrown'],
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

    clean_titles['clean_words'] = clean_titles['clean_title'].str.split()
    long_df = clean_titles.explode(column = 'clean_words')
    word_counts = long_df.groupby('clean_words')['sponsor_party'].value_counts().reset_index(name = 'count')
    split_df = word_counts.pivot(index='clean_words', columns='sponsor_party', values='count')
    split_df = split_df.fillna(0) 

    split_df['D_Prop'] = split_df['D'] /(split_df['D'] + split_df['R'])
    split_df['R_Prop'] = split_df['R'] /(split_df['D'] + split_df['R'])

    word_props = split_df[['D_Prop', 'R_Prop']]
    word_props.index.name = "Words in Bills"

    st.subheader("Explore Words Found in Bills")
    st.dataframe(word_props,
                 column_config = {
                    "D_Prop":st.column_config.ProgressColumn("Democrat Proportion", min_value = 0, max_value = 1, color = NAVY),
                    "R_Prop":st.column_config.ProgressColumn("Republican Proportion", min_value = 0, max_value = 1, color = '#BC8F8F')})


with tab2:
    NAVY = "#142B4A"
    GOLD = "#D4AF37"
    SLATE = "#6482A6"
    TEAL = "#327D80"

    OUTCOME_COLORS = {
        "Died": "#9CA3AF",
        "Passed chamber": SLATE,
        "Became law": GOLD
    }

    st.header("Explore the Data")
    st.write("Explore legislative patterns, sponsor characteristics, and bill outcomes.")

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

    # summary metrics
    col1.metric(
        "Total Bills",
        f"{len(rate_bills):,}",
        border=True
    )

    col2.metric(
        "Bills Enacted",
        f"{(rate_bills['outcome'] == 3).sum():,}",
        border=True
    )

    col3.metric(
        "Law Rate",
        f"{(rate_bills['outcome'] == 3).mean():.1%}"
        if not rate_bills.empty else "N/A",
        border=True
    )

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
        st.subheader("Bill Outcomes")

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

        st.plotly_chart(fig, width="stretch")

        st.caption("Distribution of legislative outcomes among selected bills.")

    # law rates by policy area
    with chart2:
        st.subheader("Law Rate by Policy Area")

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

        st.plotly_chart(fig, width="stretch")

        st.caption("Top 10 policy areas with at least 50 bills.")

    st.divider()

    # law rate over time
    st.subheader("Law Rate Over Time")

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

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Percentage of introduced bills that became law in each Congress. "
        "The dashed line represents the full dataset law rate."
    )

    st.divider()

    # categorical feature comparison
    st.subheader("Law Rate by Sponsor and Bill Characteristics")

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
        color_discrete_sequence=[GOLD],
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
        yaxis_tickformat=".1%",
        yaxis_rangemode="tozero",
        xaxis_title=None
    )

    st.plotly_chart(fig, width="stretch")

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
    with chart3:
        st.subheader("Explore Relationships")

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

        st.plotly_chart(fig, width="stretch")

        st.caption(
            f"Displaying {len(scatter_data):,} bills "
            "(randomly sampled when more than 5,000 are selected)."
        )

    # interactive boxplot
    with chart4:
        st.subheader("Compare Features by Outcome")

        compare_feature = st.selectbox(
            "Select a feature",
            list(numeric_features.keys())
        )

        box_data = filtered_bills.copy()

        box_data["Outcome"] = box_data[
            "outcome"
        ].map(OUTCOME)

        fig = px.box(
            box_data,
            x="Outcome",
            y=numeric_features[compare_feature],
            color="Outcome",
            color_discrete_map=OUTCOME_COLORS,
            category_orders={
                "Outcome": list(OUTCOME.values())
            },
            labels={
                numeric_features[compare_feature]: compare_feature
            },
            points=False
        )

        fig.update_layout(
            showlegend=False,
            height=400,
            xaxis_title=None
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "Compare the distribution of numerical features across bill outcomes."
        )

    st.divider()

    # correlation heatmap
    st.subheader("Feature Correlations")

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
            NAVY,
            "#FFFFFF",
            GOLD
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

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Pearson correlations between numerical predictors. "
        "Gold indicates positive correlation, navy indicates negative "
        "correlation, and white indicates little or no linear correlation."
    )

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
        line=dict(color=NAVY, width=2),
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

        fig = px.imshow(z, x=labels, y=labels, text_auto=fmt, color_continuous_scale=["#EEF1F6", NAVY],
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
        marker_color=NAVY,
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

with tab4:
    clustering.render()
