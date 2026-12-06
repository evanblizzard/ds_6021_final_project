"""The Clustering tab: PCA and k-means on the 12 numeric predictors.

The numbers come from CSVs in results/ made by
src/models/build_clustering_results.py, which reproduces
Notebooks/PCAandKmean.ipynb. app.py calls render() inside the tab.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RES = Path(__file__).resolve().parents[1] / "results"

# Navy and gold palette (matches .streamlit/config.toml and app.py)
NAVY = "#13294B"    # main series color
GOLD = "#B8860B"    # accent / highlight (darker gold so it reads on white)
GRAY = "#8a8a8a"    # reference lines
FONT_COLOR = "#0B1F3A"   # dark navy for all chart text (axis labels, titles, annotations)
LIGHT_BLUE = "#9DB7DD"   # dropped components in the eigenvalue chart
DOT_BLUE = "#3C78C3"   # the "other bills" dots in the scatter
MUTED = "#C9CFDA"   # background points and dropped components
# Diverging scale for "above / below average": blue <- neutral gray -> gold
DIVERGING = [[0.0, "#2F5D9E"], [0.5, "#EFEFEF"], [1.0, "#C99700"]]

FEATURES = {
    "n_original_cosponsors": "Original cosponsors",
    "n_original_bipartisan": "Bipartisan original cosponsors",
    "nominate_dim1": "Ideology (liberal → conservative)",
    "abs_nominate_dim1": "Ideological extremity",
    "dist_from_median": "Distance from chamber median",
    "nominate_dim2": "Ideology, 2nd dimension",
    "seniority": "Seniority",
    "lagged_les": "Past legislative effectiveness",
    "vote_share": "Sponsor's vote share",
    "delegation_size": "State delegation size",
    "days_left_in_congress": "Days left in Congress",
    "title_n_words": "Words in title",
}

# Cluster names, read off the profiles. Clusters are numbered by law rate
# (1 = highest). If you rerun the build script, check these still fit.
CLUSTERS = {
    5: {
        1: ("Broad early support", "Many original cosponsors, including from the other party."),
        2: ("Veteran, effective sponsors", "Long-serving members with strong past legislative records."),
        3: ("Conservative Republicans", "All Republican sponsors, far from the chamber median."),
        4: ("Junior members, late bills", "New members with little track record, introduced later in the Congress."),
        5: ("Safe-seat Democrats, big states", "Liberal sponsors with high vote shares from large delegations."),
    },
    2: {
        1: ("Democrats and moderates", "Mostly Democratic sponsors, closer to the chamber median."),
        2: ("Republicans", "Almost entirely Republican sponsors, further from the median."),
    },
}

COMPONENTS = {
    "PC1": "Ideological extremity",
    "PC2": "Senior, secure sponsor",
    "PC3": "Early cosponsor support",
    "PC4": "Effective sponsor",
    "PC5": "Title length",
}

TIGHT = dict(l=10, r=10, t=30, b=10)


def _title(text):
    """A bold title centered over the chart below it."""
    st.markdown(
        f"<div style='text-align:center; font-weight:700; font-size:1.1rem; background:{NAVY}; "
        f"color:#FFFFFF; border-radius:8px; padding:8px 14px; margin-bottom:0.5rem'>{text}</div>",
        unsafe_allow_html=True)


def _caption(text):
    """Small dark navy caption (st.caption is gray and the page theme can't override it)."""
    st.markdown(f"<div style='color:{FONT_COLOR}; font-size:0.875rem; line-height:1.5'>\n\n{text}\n\n</div>",
                unsafe_allow_html=True)


def _show(fig, container=st):
    """Draw a chart on a white background with dark navy text.

    theme=None stops Streamlit from restyling the chart with its own gray text.
    """
    fig.update_layout(template="plotly_white", font=dict(color=FONT_COLOR, size=13),
                      legend=dict(font=dict(color=FONT_COLOR)))
    fig.update_xaxes(tickfont=dict(color=FONT_COLOR), title_font=dict(color=FONT_COLOR))
    fig.update_yaxes(tickfont=dict(color=FONT_COLOR), title_font=dict(color=FONT_COLOR))
    container.plotly_chart(fig, width="stretch", theme=None)


@st.cache_data
def load():
    return {name: pd.read_csv(RES / f"clustering_{name}.csv")
            for name in ["pca_variance", "pca_loadings", "k_selection",
                         "profiles", "points", "cv_comparison"]}


def render():
    # Dark navy text everywhere on this page (captions, metric deltas and labels
    # are gray by default and hard to read on white).
    st.markdown(
        "<style>"
        "[data-testid='stCaptionContainer'], [data-testid='stCaptionContainer'] *,"
        "[data-testid='stMetricLabel'], [data-testid='stMetricLabel'] *,"
        "[data-testid='stMetricDelta'], [data-testid='stMetricDelta'] *"
        "{color: #0B1F3A !important;}"
        "[data-testid='stHeading'] h1 {text-align:center; color:#0B1F3A !important; "
        "background:#B8860B; color:#0B1F3A !important; border-radius:10px; padding:0.6rem 1rem !important;}"
        "</style>",
        unsafe_allow_html=True,
    )

    d = load()
    profiles = d["profiles"]
    p5 = profiles[profiles["k"] == 5]
    base_rate = (p5["law_rate"] * p5["size"]).sum() / p5["size"].sum()
    var = d["pca_variance"]
    kept = var[var["eigenvalue"] > 1]

    link = ("color:#0B1F3A; font-weight:600; text-decoration:none; "
            "border-bottom:2px solid #B8860B; padding-bottom:1px")
    st.markdown(
        "<div style='text-align:center; margin-bottom:0.5rem'>Jump to: "
        f"<a href='#kmeans' style='{link}'>K-means</a> &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"<a href='#pca' style='{link}'>PCA</a> &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"<a href='#model' style='{link}'>Model comparison with clusters/components</a> &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"<a href='#compare' style='{link}'>K-means + PCA</a></div>",
        unsafe_allow_html=True)

    st.markdown(
        f"<div style='background:{NAVY}; border-radius:12px; padding:22px 28px; margin:0 0 14px 0;'>"
        "<div style='color:#E6C25A; font-weight:700; font-size:0.85rem; letter-spacing:0.05em;'>CLUSTERING</div>"
        "<div style='color:#FFFFFF; font-size:1.7rem; font-weight:700; line-height:1.3;'>"
        "Do bills fall into natural groups?</div></div>",
        unsafe_allow_html=True)
    st.write(
        "Before modeling, we asked whether the **12 numeric predictors** (sponsor ideology, "
        "seniority, cosponsor counts and so on) fall into natural groups. We used two "
        "unsupervised methods on the 109th–117th Congress training bills: **k-means** to group "
        "similar bills, and **PCA** to compress the 12 predictors into a few underlying themes."
    )

    top = p5.loc[p5["cluster"] == 1].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Bill clusters", "5",
              help="We also looked at 2 clusters, which mostly splits bills by the sponsor's party.")
    c2.metric("Law rate in best cluster", f"{top['law_rate']:.2%}",
              delta=f"{top['law_rate'] / base_rate:.2f}× the {base_rate:.2%} average", delta_color="off",
              help="The 'broad early support' cluster: bills with many original cosponsors.")
    c3.metric("Principal components kept", f"{len(kept)} of 12",
              delta=f"{kept['variance_ratio'].sum():.2%} of the variance", delta_color="off",
              help="Kaiser's rule: keep a component only if it explains more than one "
                   "predictor's worth of variance (eigenvalue above 1).")

    st.divider()
    _clusters(d, base_rate)
    st.divider()
    _components(d)
    st.divider()
    _model_comparison(d)
    st.divider()
    _combined(d)


# ---------------------------------------------------------------------------
# K-means clusters
# ---------------------------------------------------------------------------
def _clusters(d, base_rate):
    st.title("K-means clustering", anchor="kmeans")
    st.subheader("What kinds of bills are there?")
    k = st.radio("Number of clusters", [5, 2], horizontal=True,
                 format_func=lambda k: f"{k} clusters", key="cluster_k")
    prof = d["profiles"].query("k == @k").sort_values("cluster")
    names = [CLUSTERS[k][c][0] for c in prof["cluster"]]

    left, right = st.columns([3, 2])
    with left:
        _title("How each cluster differs from the average bill")
        z = prof[[f"z_{f}" for f in FEATURES]].T.to_numpy()
        raw = prof[list(FEATURES)].T.to_numpy()
        fig = go.Figure(go.Heatmap(
            z=z, x=names, y=list(FEATURES.values()), customdata=raw,
            colorscale=DIVERGING, zmin=-2, zmax=2, xgap=2, ygap=2,
            texttemplate="%{z:.2f}", showscale=False,
            hovertemplate="%{x}<br>%{y}<br>%{z:.2f} SD from average"
                          "<br>cluster mean: %{customdata:.2f}<extra></extra>"))
        fig.update_layout(font_color=FONT_COLOR, height=460, margin=TIGHT, yaxis_autorange="reversed",
                          xaxis_side="top")
        _show(fig)
        _caption("Numbers are standard deviations from the average bill. Gold = above average, "
                   "blue = below. Skewed counts were log-transformed first.")

    with right:
        _title("Share that became law")
        fig = go.Figure(go.Bar(
            x=prof["law_rate"], y=names, orientation="h", marker_color=NAVY,
            customdata=prof[["size", "advanced_rate"]],
            hovertemplate="%{y}<br>%{x:.2%} became law<br>%{customdata[1]:.2%} passed at least "
                          "one chamber<br>%{customdata[0]:,} bills<extra></extra>"))
        fig.add_vline(x=base_rate, line=dict(color=GRAY, dash="dash", width=1),
                      annotation_text=f"All bills ({base_rate:.2%})",
                      annotation_position="top right")
        fig.update_layout(font_color=FONT_COLOR, height=300, margin=TIGHT, xaxis_tickformat=".0%",
                          yaxis_autorange="reversed")
        _show(fig)

        _title("The clusters: groups of similar bills")

        st.markdown("\n".join(
            f"- **{CLUSTERS[k][c][0]}** ({n:,} bills): {CLUSTERS[k][c][1]}"
            for c, n in zip(prof["cluster"], prof["size"])))

    if k == 5:
        st.info("Only one cluster stands out: bills that start with **broad cosponsor support** "
                f"became law at {prof.iloc[0]['law_rate']:.2%}, about "
                f"{prof.iloc[0]['law_rate'] / base_rate:.2f}× the average. The other four clusters "
                "mostly describe *who* the sponsor is, and their law rates sit close together.")
    else:
        st.info("With two clusters, k-means mostly splits bills by the sponsor's party, and both "
                "groups become law at about the same rate.")

    with st.expander("How we chose the number of clusters"):
        sel = d["k_selection"]
        a, b = st.columns(2)
        for col, metric, title in [(a, "silhouette", "Silhouette (higher = cleaner clusters)"),
                                   (b, "davies_bouldin", "Davies–Bouldin (lower = better separated)")]:
            fig = go.Figure(go.Scatter(
                x=sel["k"], y=sel[metric], mode="lines+markers",
                line=dict(color=NAVY, width=2), marker=dict(size=8),
                hovertemplate="k = %{x}<br>%{y:.2f}<extra></extra>"))
            for kk in (2, 5):
                fig.add_vline(x=kk, line=dict(color=GRAY, width=1, dash="dot"))
            fig.update_layout(font_color=FONT_COLOR, title=dict(text=title, font_size=14, x=0.5, xanchor="center"), height=260, margin=TIGHT,
                              xaxis_title="Number of clusters (k)", xaxis_dtick=1)
            _show(fig, col)
        st.markdown(
            "Silhouette is highest at k = 2, while Davies–Bouldin is lowest at k = 5. Neither is "
            "decisive, since the scores barely change across k. Two clusters gives the cleanest split, but it "
            "mostly separates Republicans from everyone else and hides smaller groups. Five "
            "clusters separates distinct kinds of bills and matches the five principal components "
            "kept below, so we profiled both. All scores are low, which means the clusters overlap "
            "a lot: they are useful summaries rather than sharply separated groups."
        )


def _cluster_map(d, k):
    _title("Clusters on the first two components")
    pts = d["points"]
    names = {c: v[0] for c, v in CLUSTERS[k].items()}
    options = list(names.values()) + ["Bills that became law"]
    pick = st.selectbox("Highlight", options, key=f"cluster_highlight_{k}")
    on = (pts["outcome"] == 3) if pick == options[-1] \
        else pts[f"cluster_k{k}"].map(names).eq(pick)

    fig = go.Figure()
    for mask, color, size, opacity, name in [(~on, DOT_BLUE, 5, 0.5, "Other bills"),
                                             (on, GOLD, 6, 0.8, pick)]:
        sub = pts[mask]
        fig.add_trace(go.Scattergl(
            x=sub["pc1"], y=sub["pc2"], mode="markers", name=name,
            marker=dict(color=color, size=size, opacity=opacity),
            hovertemplate=f"{name}<br>PC1 %{{x:.2f}}, PC2 %{{y:.2f}}<extra></extra>"))
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color=FONT_COLOR, height=420, margin=TIGHT,
                      xaxis_title=f"PC1: {COMPONENTS['PC1']}",
                      yaxis_title=f"PC2: {COMPONENTS['PC2']}",
                      legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"))
    _show(fig)
    _caption(f"A random sample of {len(pts):,} training bills, placed by their first two "
               "principal components (explained in the PCA section). The clusters overlap heavily here "
               "because they were formed using all 12 predictors, not just these two directions.")


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------
def _components(d):
    st.title("Principal Component Analysis (PCA)", anchor="pca")
    st.subheader("Underlying themes in the numeric predictors")
    st.write("PCA combines predictors that move together into a smaller set of **components**. "
             "Five components each explain more than one predictor's worth of variance, so we kept those.")

    var = d["pca_variance"]
    left, right = st.columns([2, 3])
    with left:
        _title("Variance explained by each component")
        keep = var["eigenvalue"] > 1
        fig = go.Figure(go.Bar(
            x=var["component"], y=var["eigenvalue"],
            marker_color=[NAVY if k else LIGHT_BLUE for k in keep],
            customdata=var[["variance_ratio", "cumulative"]],
            hovertemplate="PC%{x}<br>eigenvalue %{y:.2f}<br>%{customdata[0]:.2%} of variance"
                          "<br>%{customdata[1]:.2%} cumulative<extra></extra>"))
        fig.add_hline(y=1, line=dict(color=GOLD, dash="dash", width=2),
                      annotation_text="Kaiser cutoff (1 predictor's worth)",
                      annotation_position="top right",
                      annotation_font=dict(color=FONT_COLOR, size=12))
        fig.update_layout(font_color=FONT_COLOR, height=380, margin=TIGHT, xaxis_title="Component",
                          yaxis_title="Eigenvalue", xaxis_dtick=1)
        _show(fig)

    with right:
        _title("What each kept component measures")
        load = d["pca_loadings"].set_index("feature").loc[list(FEATURES)]
        cols = [f"{c}<br>{COMPONENTS[c]}" for c in load.columns]
        fig = go.Figure(go.Heatmap(
            z=load.to_numpy(), x=cols, y=list(FEATURES.values()),
            colorscale=DIVERGING, zmin=-1, zmax=1, xgap=2, ygap=2,
            texttemplate="%{z:.2f}", showscale=False,
            hovertemplate="%{y}<br>correlation with %{x}: %{z:.2f}<extra></extra>"))
        fig.update_layout(font_color=FONT_COLOR, height=460, margin=TIGHT, yaxis_autorange="reversed", xaxis_side="top")
        _show(fig)
        _caption("Each cell is the correlation between a predictor and a component. "
                   "Strong gold or blue cells show which predictors define that component.")


# ---------------------------------------------------------------------------
# Did it help the model?
# ---------------------------------------------------------------------------
def _model_comparison(d):
    st.title("Model comparison with clusters and components", anchor="model")
    st.subheader("Did clusters or components improve the model?")
    cv = d["cv_comparison"].sort_values("f1_macro_mean")
    baseline = cv.loc[cv["role"] == "baseline"].iloc[0]

    fig = go.Figure(go.Scatter(
        x=cv["f1_macro_mean"], y=cv["model"], mode="markers",
        marker=dict(size=12, color=[GOLD if r == "baseline" else NAVY for r in cv["role"]],
                    line=dict(color=NAVY, width=1.5)),
        error_x=dict(type="data", array=cv["f1_macro_std"], color=NAVY, thickness=1.5),
        customdata=cv[["f1_macro_std", "bal_acc_mean", "ap_law_mean"]],
        hovertemplate="%{y}<br>macro-F1 %{x:.4f} ± %{customdata[0]:.4f}"
                      "<br>balanced accuracy %{customdata[1]:.4f}"
                      "<br>AP (became law) %{customdata[2]:.4f}<extra></extra>"))
    fig.add_vline(x=baseline["f1_macro_mean"], line=dict(color=GOLD, dash="dash", width=2))
    fig.update_layout(font_color=FONT_COLOR, height=340, margin=TIGHT, xaxis_title="Cross-validated macro-F1 (± 1 SD)")
    pad = 0.02   # extra room on each side of the error bars
    fig.update_xaxes(range=[(cv["f1_macro_mean"] - cv["f1_macro_std"]).min() - pad,
                            (cv["f1_macro_mean"] + cv["f1_macro_std"]).max() + pad],
                     tickformat=".2f")
    _show(fig)
    _caption("Logistic regression, 5-fold cross-validation grouped by sponsor. Each model uses the "
               "same categorical and yes/no predictors and handles the 12 numeric predictors differently. "
               "Gold = the 12 numeric predictors as-is; navy = the other versions.")

    st.markdown(
        "**No.** Every version scores within about one standard deviation of the baseline. "
        "Adding cluster distances barely changes anything, and replacing all 12 predictors with "
        "5 components or 5 cluster distances costs very little. So the components and clusters "
        "capture almost all of what the numeric predictors contribute, but nothing beyond it.\n\n"
        "What they *do* show is which predictors matter. The cluster with the highest law rate "
        "and the strongest component both come from **early cosponsor support**, which matches "
        "the random forest, which ranks both cosponsor counts among its most important "
        "features in *Model Performance*."
    )

    with st.expander("Full cross-validation table"):
        table = (cv.sort_values("f1_macro_mean", ascending=False)
                   .rename(columns={"model": "Numeric predictors", "f1_macro_mean": "Macro-F1",
                                    "f1_macro_std": "± SD", "bal_acc_mean": "Balanced accuracy",
                                    "ap_law_mean": "AP (became law)"})
                 [["Numeric predictors", "Macro-F1", "± SD", "Balanced accuracy", "AP (became law)"]])
        st.dataframe(table.round(4), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# K-means and PCA together
# ---------------------------------------------------------------------------
CLUSTER_COLORS = {1: "#3C78C3", 2: "#B8860B", 3: "#C0392B", 4: "#2E8B57", 5: "#7D3C98"}


def _all_clusters_map(d, k):
    _title("All clusters on the first two components")
    pts = d["points"]
    names = {c: v[0] for c, v in CLUSTERS[k].items()}
    fig = go.Figure()
    for c in sorted(names):
        sub = pts[pts[f"cluster_k{k}"] == c]
        fig.add_trace(go.Scattergl(
            x=sub["pc1"], y=sub["pc2"], mode="markers", name=names[c],
            marker=dict(color=CLUSTER_COLORS[c], size=5, opacity=0.55),
            hovertemplate=f"{names[c]}<br>PC1 %{{x:.2f}}, PC2 %{{y:.2f}}<extra></extra>"))
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", font_color=FONT_COLOR,
                      height=460, margin=TIGHT,
                      xaxis_title=f"PC1: {COMPONENTS['PC1']}",
                      yaxis_title=f"PC2: {COMPONENTS['PC2']}",
                      legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"))
    _show(fig)
    _caption("Each dot is a bill, colored by its K-means cluster. Clusters that sit in different "
               "places are separated mostly along these two components; overlapping clusters differ "
               "in ways PC1 and PC2 do not capture.")


def _combined(d):
    st.title("Compare K-means clusters and PCA components", anchor="compare")
    st.subheader("How do the clusters and components overlap?")
    st.markdown("Now that you have seen both, explore them together: each dot is a bill, placed by its "
                "first two principal components. Pick the number of clusters, then highlight a cluster "
                "(or the bills that became law) to see where it sits on the components.")
    k = st.radio("Number of clusters", [5, 2], horizontal=True, key="combined_k")
    _all_clusters_map(d, k)
    st.markdown("To look at one cluster on its own, highlight it below.")
    _cluster_map(d, k)

    pts = d["points"]
    names = {c: v[0] for c, v in CLUSTERS[k].items()}
    with st.expander("Average position of each cluster on PC1 and PC2"):
        grouped = pts.assign(Cluster=pts[f"cluster_k{k}"].map(names)).groupby("Cluster")
        table = (grouped[["pc1", "pc2"]].mean()
                 .rename(columns={"pc1": "Mean PC1", "pc2": "Mean PC2"})
                 .join(grouped.size().rename("Bills (sample)")).reset_index())
        st.dataframe(table.round(2), hide_index=True, width="stretch")
        _caption("Clusters whose averages are far apart are separated mostly along these two "
                   "components. Clusters with similar averages differ in ways PC1 and PC2 do not capture.")
