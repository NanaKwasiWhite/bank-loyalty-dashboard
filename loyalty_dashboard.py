import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bank loyalty dashboard", layout="wide")

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e7e6e2"
TOWARDS_LOYAL, TOWARDS_NOT = "#eb6834", "#2a78d6"


@st.cache_resource
def load():
    saved = joblib.load("loyalty_model.joblib")
    data = pd.read_csv("dashboard_data.csv")
    dummies = pd.get_dummies(data[["D_1_GENDER", "D_2_FAMILY", "D_3_EDUCATION", "D_4_EMPLOYMENT", "D_6_INCOME"]]
                             .astype(str), drop_first=True).astype(int)
    items = [i for items in saved["constructs"].values() for i in items]
    X = pd.concat([data[items + ["A_1_AGE"]], dummies], axis=1)[saved["features"]]
    explainer = shap.TreeExplainer(saved["model"])
    return saved, data, X, explainer


def shap_rows(explainer, rows):
    values = explainer.shap_values(rows)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return pd.DataFrame(values, index=rows.index, columns=rows.columns)


def tidy(ax):
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


saved, data, X, explainer = load()
model, names, constructs, groups = saved["model"], saved["names"], saved["constructs"], saved["groups"]
test_ids = saved["test_index"]
X_test = X.loc[test_ids]
p_test = pd.Series(model.predict_proba(X_test)[:, 1], index=test_ids)
y_test = data.loc[test_ids, "loyal"]

st.title("Bank customer loyalty dashboard")
st.caption(f"Model: {saved['name']}, trained on 540 survey respondents and tested on 135 held-out respondents. "
           "A customer counts as loyal when their average loyalty answer is 5.0 or more on the 1–7 scale. "
           "Loyalty here is stated in a survey, not observed switching.")

tab1, tab2, tab3, tab4 = st.tabs(["Model performance", "What drives loyalty", "At-risk customers", "Customer explorer"])

with tab1:
    t = saved["test_table"].set_index("model")
    best = t.loc[saved["name"]]
    tn = int(((p_test < 0.5) & (y_test == 0)).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy on test customers", f"{best['accuracy']:.1%}")
    c2.metric("Non-loyal customers found", f"{tn / (y_test == 0).sum():.1%}")
    c3.metric("ROC-AUC", best["ROC-AUC (95% CI)"].split(" ")[0])
    c4.metric("MCC", best["MCC (95% CI)"].split(" ")[0])
    st.subheader("All models on the 135 test customers")
    st.dataframe(saved["test_table"], hide_index=True, use_container_width=True)
    st.subheader("Nested cross-validation over all 675 customers, mean (SD) of ten held-out folds")
    st.dataframe(saved["nested"], use_container_width=True)

with tab2:
    st.subheader("Share of the model's reasoning taken by each perception")
    share = saved["share"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([names[g] for g in share.index], share.values, color=TOWARDS_LOYAL, height=0.6)
    for yv, v in enumerate(share.values):
        ax.text(v + 0.5, yv, f"{v:.1f}%", va="center", fontsize=11, color=INK)
    ax.set_xlabel("Share of the mean absolute SHAP contribution (%)", color=MUTED)
    tidy(ax)
    st.pyplot(fig)
    st.info("Service quality, satisfaction, trust and performance overlap strongly, so read their shares together: "
            "the model may credit any one of them with information they share. The shares show what the model "
            "relies on, not what causes loyalty.")

with tab3:
    st.subheader("Customers the model flags as at risk")
    cut = st.slider("Flag a customer when the predicted probability of loyalty is below", 0.30, 0.80, 0.50, 0.05)
    flagged = p_test[p_test < cut].sort_values()
    found = int((y_test.loc[flagged.index] == 0).sum())
    non_loyal = int((y_test == 0).sum())
    a, b, c, d = st.columns(4)
    a.metric("Customers flagged", len(flagged))
    b.metric("Non-loyal customers found", f"{found} of {non_loyal}", f"{found / non_loyal:.0%} recall", delta_color="off")
    c.metric("Flags that are correct", f"{found / max(len(flagged), 1):.0%}")
    d.metric("Loyal customers flagged by mistake", len(flagged) - found)
    sv = shap_rows(explainer, X_test.loc[flagged.index])
    by_group = pd.DataFrame({names[g]: sv[cols].sum(axis=1) for g, cols in groups.items()})
    table = pd.DataFrame({"survey row": flagged.index, "probability of loyalty": flagged.round(2).values,
                          "strongest pull towards not loyal": by_group.idxmin(axis=1).values,
                          "survey answer": np.where(y_test.loc[flagged.index] == 1, "loyal", "not loyal")})
    st.dataframe(table, hide_index=True, use_container_width=True, height=280)
    st.markdown("**Illustrative campaign scenario** (assumed values, not estimates from the data)")
    s1, s2, s3 = st.columns(3)
    s_pct = s1.number_input("Share of truly at-risk customers kept by the offer (%)", 0.0, 100.0, 5.0, 1.0)
    value = s2.number_input("Value of keeping one customer (€)", 0.0, 10000.0, 500.0, 50.0)
    cost = s3.number_input("Cost of one contact (€)", 0.0, 1000.0, 10.0, 1.0)
    net = s_pct / 100 * value * found - cost * len(flagged)
    st.write(f"Net benefit for these {len(flagged)} contacts: **€{net:,.0f}**. The campaign breaks even when "
             f"sV/c exceeds {len(flagged) / max(found, 1):.2f}; the scenario gives {s_pct / 100 * value / max(cost, 1e-9):.2f}.")

with tab4:
    left, right = st.columns([1, 2])
    with left:
        cid = st.selectbox("Test customer (survey row number)", test_ids)
        row = X.loc[[cid]].copy()
        st.markdown("**What if one perception were different?**")
        target = st.selectbox("Perception to change", list(constructs), format_func=lambda g: names[g])
        lift = st.slider("Change in every answer of that perception (scale points)", -2, 2, 0)
        changed = row.copy()
        changed[constructs[target]] = (changed[constructs[target]] + lift).clip(1, 7)
        st.caption("The change shows how the model responds, not what an intervention would achieve.")
    p_now = model.predict_proba(row)[0, 1]
    p_new = model.predict_proba(changed)[0, 1]
    actual = "loyal" if data.loc[cid, "loyal"] == 1 else "not loyal"
    with right:
        a, b, c = st.columns(3)
        a.metric("Predicted probability of being loyal", f"{p_now:.0%}")
        b.metric("After the change", f"{p_new:.0%}", f"{round(p_new * 100) - round(p_now * 100):+d} points")
        c.metric("Survey answer", actual)
        sv = shap_rows(explainer, row).iloc[0]
        by_group = pd.Series({names[g]: sv[cols].sum() for g, cols in groups.items()}).sort_values()
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(by_group.index, by_group.values,
                color=[TOWARDS_LOYAL if v > 0 else TOWARDS_NOT for v in by_group.values], height=0.6)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlabel("Contribution to this customer's prediction (SHAP)  ←  not loyal | loyal  →", color=MUTED)
        tidy(ax)
        st.pyplot(fig)
        scores = pd.DataFrame({"this customer": [data.loc[cid, constructs[g]].mean() for g in constructs],
                               "all customers": [data[constructs[g]].mean().mean() for g in constructs]},
                              index=[names[g] for g in constructs]).round(2)
        st.dataframe(scores.T, use_container_width=True)
