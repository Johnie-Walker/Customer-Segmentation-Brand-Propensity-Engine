"""
Predict each prescriber's propensity to switch to the target brand.

Population: model-eligible prescribers (enough scripts in both windows).
Label:      target-brand share gain >= SWITCH_UPLIFT_PP from months 1-9 to 10-12.
Features:   the same 12 features (unscaled - trees are scale-invariant).

Models:
    Logistic regression  baseline (scaled pipeline)
    Decision Tree        pruned with max_depth / min_samples_leaf / ccp_alpha so it
                         stays readable in a consulting deck
    XGBoost              accuracy model, explained with SHAP

Outputs:
    data/processed/propensity_scores.parquet   score + decile for every prescriber
    models/                                    fitted models
    outputs/tables/   model_comparison.csv, decile_lift.csv, shap_importance.csv,
                      decision_tree_rules.txt
    outputs/figures/  06-12
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, FIGURES, MODELS, SEED, TABLES  # noqa: E402
from features import FEATURES  # noqa: E402
import plot_style as ps  # noqa: E402

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
PRETTY = {
    "rx_volume_log": "Rx volume (log)", "brand_share": "Brand share", "generic_share": "Generic share",
    "premium_class_share": "Premium-class share", "new_rx_share": "New-Rx share",
    "patients_log": "Patients (log)", "product_breadth": "Product breadth",
    "specialist_flag": "Specialist", "active_months": "Active months",
    "volume_trend": "Volume trend", "brand_share_trend": "Brand-share trend",
    "avg_days_supply": "Avg days supply",
}


# --------------------------------------------------------------------------- models
def fit_tree(X, y):
    # Candidate ccp_alpha values from the pruning path of a fully grown tree.
    path = DecisionTreeClassifier(random_state=SEED).cost_complexity_pruning_path(X, y)
    alphas = np.unique(np.quantile(path.ccp_alphas, [0.0, 0.5, 0.8, 0.9, 0.95, 0.98]))
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        {"max_depth": [3, 4], "min_samples_leaf": [25, 50, 100], "ccp_alpha": alphas},
        scoring="roc_auc", cv=CV, n_jobs=-1, refit=one_se_simplest,
    ).fit(X, y)
    return grid


def one_se_simplest(cv_results):
    """1-SE rule: the simplest tree whose CV AUC is within one standard error of the best.

    Simplest = most pruning (largest ccp_alpha), then shallowest, then largest leaves.
    """
    r = pd.DataFrame(cv_results)
    best = r["mean_test_score"].idxmax()
    se = r.loc[best, "std_test_score"] / np.sqrt(CV.get_n_splits())
    ok = r[r["mean_test_score"] >= r.loc[best, "mean_test_score"] - se]
    ok = ok.sort_values(["param_ccp_alpha", "param_max_depth", "param_min_samples_leaf"],
                        ascending=[False, True, False])
    return int(ok.index[0])


def fit_xgb(X, y):
    grid = GridSearchCV(
        XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      reg_lambda=1.0, eval_metric="logloss", random_state=SEED, n_jobs=-1),
        {"max_depth": [2, 3, 4], "min_child_weight": [1, 5, 10], "n_estimators": [200, 400]},
        scoring="roc_auc", cv=CV, n_jobs=1,
    ).fit(X, y)
    return grid


def fit_logit(X, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    return model.fit(X, y)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def evaluate(name, y, p, threshold):
    pred = (p >= threshold).astype(int)
    return dict(model=name, roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                threshold=threshold, precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                top_decile_lift=decile_table(y, p)["lift"].iloc[0])


def decile_table(y, p):
    df = pd.DataFrame({"y": np.asarray(y), "p": p})
    # Decile 1 = highest predicted propensity. Rank first to break ties.
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    t = df.groupby("decile", observed=True).agg(prescribers=("y", "size"), switchers=("y", "sum"),
                                                mean_score=("p", "mean"))
    t["switch_rate"] = t["switchers"] / t["prescribers"]
    t["lift"] = t["switch_rate"] / df["y"].mean()
    t["cum_share_of_switchers"] = t["switchers"].cumsum() / t["switchers"].sum()
    return t


# --------------------------------------------------------------------------- figures
def plot_tree_fig(tree):
    fig, ax = ps.plt.subplots(figsize=(16, 7))
    nodes = plot_tree(tree, feature_names=[PRETTY[f] for f in FEATURES],
                      class_names=["No switch", "Switch"], filled=False, impurity=False,
                      proportion=True, rounded=True, precision=2, fontsize=8, ax=ax)
    # Recolour boxes: switch-leaning nodes orange, others blue (light fills, dark text).
    # plot_tree returns node annotations in node-id (pre-order) order, plus the
    # "True"/"False" edge labels under the root, which have no box - skip those.
    boxes = [a for a in nodes if a.get_bbox_patch() is not None]
    for artist, val in zip(boxes, tree.tree_.value):
        share = val[0][1] / val[0].sum()
        artist.get_bbox_patch().set(facecolor="#fde3d5" if share >= 0.5 else "#dbeafd",
                                    edgecolor=ps.NEUTRAL)
    ax.set_title(f"Pruned decision tree (depth {tree.get_depth()}, {tree.get_n_leaves()} leaves) "
                 "- class-weighted, so 'value' shows balanced proportions")
    ps.save(fig, FIGURES / "06_decision_tree.png")


def plot_roc_pr(y, preds):
    fig, axes = ps.plt.subplots(1, 2, figsize=(11, 4.4))
    base = np.mean(y)
    for i, (name, p) in enumerate(preds.items()):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=ps.SERIES[i], label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, color=ps.SERIES[i], label=f"{name} (AP {average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], color=ps.NEUTRAL, linestyle="--", linewidth=1, label="Random")
    axes[1].axhline(base, color=ps.NEUTRAL, linestyle="--", linewidth=1, label=f"Base rate ({base:.0%})")
    axes[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision",
                ylim=(0, 1.02))
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=9)
    fig.tight_layout()
    ps.save(fig, FIGURES / "07_roc_pr_curves.png")


def plot_confusion(y, p, threshold):
    cm = confusion_matrix(y, (p >= threshold).astype(int))
    fig, ax = ps.plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap=ps.matplotlib.colors.LinearSegmentedColormap.from_list("b", ps.SEQ_BLUE[:5]))
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else ps.TEXT, fontsize=10)
    ax.set_xticks([0, 1], ["No switch", "Switch"])
    ax.set_yticks([0, 1], ["No switch", "Switch"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    ax.set_title(f"XGBoost confusion matrix\n(test set, threshold {threshold:.2f})")
    fig.tight_layout()
    ps.save(fig, FIGURES / "08_confusion_matrix.png")


def plot_lift(dec):
    fig, axes = ps.plt.subplots(1, 2, figsize=(11, 4))
    x = dec.index.astype(int)
    bars = axes[0].bar(x, dec["lift"], color=ps.SERIES[0], width=0.7, edgecolor=ps.SURFACE, linewidth=2)
    axes[0].axhline(1, color=ps.NEUTRAL, linestyle="--", linewidth=1)
    axes[0].annotate("random = 1.0", (10.4, 1), xytext=(0, 4), textcoords="offset points",
                     ha="right", color=ps.TEXT_2, fontsize=9)
    for b, v in zip(bars[:3], dec["lift"].iloc[:3]):
        axes[0].annotate(f"{v:.1f}x", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                         textcoords="offset points", ha="center", color=ps.TEXT, fontsize=9)
    axes[0].set(title="Decile lift (XGBoost, test set)", xlabel="Propensity decile (1 = highest)",
                ylabel="Switch rate / overall rate", xticks=list(x))

    cum = np.r_[0, dec["cum_share_of_switchers"].to_numpy()]
    axes[1].plot(np.arange(0, 11) * 10, cum * 100, color=ps.SERIES[0], marker="o", label="Model")
    axes[1].plot([0, 100], [0, 100], color=ps.NEUTRAL, linestyle="--", linewidth=1, label="Random")
    axes[1].annotate(f"top 30% of calls reach {cum[3]:.0%} of switchers", (30, cum[3] * 100),
                     xytext=(10, -22), textcoords="offset points", color=ps.TEXT, fontsize=9)
    axes[1].set(title="Cumulative gains", xlabel="% of prescribers called (ranked by score)",
                ylabel="% of switchers reached")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    ps.save(fig, FIGURES / "09_decile_lift.png")


def shap_outputs(xgb, X_test, scores_test, y_test):
    explainer = shap.TreeExplainer(xgb)
    Xp = X_test.rename(columns=PRETTY)
    sv = explainer(Xp)

    ps.plt.figure()
    np.random.seed(SEED)  # summary_plot shuffles point order with the global RNG
    shap.summary_plot(sv.values, Xp, show=False, plot_size=(9, 5.5))
    ps.plt.title("SHAP summary: what drives switching propensity (XGBoost, test set)", loc="left")
    ps.save(ps.plt.gcf(), FIGURES / "10_shap_summary.png")

    imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv.values).mean(axis=0)})
    # Direction: correlation between feature value and its SHAP value.
    imp["direction"] = [np.sign(np.corrcoef(X_test[f], sv.values[:, i])[0, 1]) if X_test[f].std() > 0 else 0
                        for i, f in enumerate(FEATURES)]
    imp["direction"] = imp["direction"].map({1.0: "higher -> more likely", -1.0: "higher -> less likely",
                                             0: "n/a"})
    imp = imp.sort_values("mean_abs_shap", ascending=False)

    # Force plot for one physician: the highest-scoring actual switcher in the test set.
    pos = np.where(y_test.to_numpy() == 1)[0]
    i = pos[np.argmax(scores_test[pos])]
    with ps.plt.rc_context({"axes.grid": False}):
        shap.force_plot(explainer.expected_value, sv.values[i], Xp.iloc[i].round(2),
                        matplotlib=True, show=False, figsize=(16, 3.5), text_rotation=15)
        fig = ps.plt.gcf()
        fig.text(0.02, 1.32, f"SHAP force plot - prescriber {X_test.index[i]} "
                 f"(predicted propensity {scores_test[i]:.2f}; axis is log-odds)",
                 ha="left", fontsize=13, fontweight="bold", transform=fig.transFigure)
        ps.save(fig, FIGURES / "11_shap_force_one_physician.png")

        ps.plt.figure()
        shap.plots.waterfall(sv[i], max_display=10, show=False)
        ps.plt.title(f"Why prescriber {X_test.index[i]} scores {scores_test[i]:.2f} (log-odds)", loc="left")
        ps.save(ps.plt.gcf(), FIGURES / "12_shap_waterfall_one_physician.png")
    return imp, X_test.index[i]


# --------------------------------------------------------------------------- main
def main():
    ps.apply()
    f = pd.read_parquet(DATA_PROCESSED / "prescriber_features.parquet").set_index("prescriber_id")
    elig = f[f["model_eligible"]]
    X, y = elig[FEATURES], elig["switched"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"eligible {len(X):,} | train {len(X_tr):,} | test {len(X_te):,} | switch rate {y.mean():.1%}")

    tree_grid = fit_tree(X_tr, y_tr)
    tree = tree_grid.best_estimator_
    cvr = pd.DataFrame(tree_grid.cv_results_)
    print(f"tree (1-SE rule) params {tree_grid.best_params_} | CV AUC "
          f"{cvr.loc[tree_grid.best_index_, 'mean_test_score']:.3f} (best in grid "
          f"{cvr['mean_test_score'].max():.3f}) | depth {tree.get_depth()} leaves {tree.get_n_leaves()}")

    xgb_grid = fit_xgb(X_tr, y_tr)
    xgb = xgb_grid.best_estimator_
    print(f"xgb best params {xgb_grid.best_params_} | CV AUC {xgb_grid.best_score_:.3f}")

    logit = fit_logit(X_tr, y_tr)

    # Thresholds chosen on out-of-fold training predictions (max F1), never on the test set.
    models = {"Logistic regression": logit, "Decision tree (pruned)": tree, "XGBoost": xgb}
    rows, test_preds = [], {}
    for name, m in models.items():
        oof = cross_val_predict(m, X_tr, y_tr, cv=CV, method="predict_proba")[:, 1]
        thr = best_f1_threshold(y_tr, oof)
        p = m.predict_proba(X_te)[:, 1]
        test_preds[name] = p
        rows.append(evaluate(name, y_te, p, thr))
    comp = pd.DataFrame(rows).set_index("model")
    comp.round(3).to_csv(TABLES / "model_comparison.csv")

    p_xgb = test_preds["XGBoost"]
    dec = decile_table(y_te, p_xgb)
    dec.round(3).to_csv(TABLES / "decile_lift.csv")

    (TABLES / "decision_tree_rules.txt").write_text(
        export_text(tree, feature_names=FEATURES, show_weights=True, decimals=3))

    plot_tree_fig(tree)
    plot_roc_pr(y_te.to_numpy(), test_preds)
    plot_confusion(y_te, p_xgb, comp.loc["XGBoost", "threshold"])
    plot_lift(dec)
    imp, force_id = shap_outputs(xgb, X_te, p_xgb, y_te)
    imp.round(4).to_csv(TABLES / "shap_importance.csv", index=False)

    # Final scoring model: same hyper-parameters, refit on all eligible prescribers,
    # then score everyone (non-eligible prescribers get a score too, flagged as such).
    final = XGBClassifier(**xgb.get_params()).fit(X, y)
    scores = pd.DataFrame(index=f.index)
    scores["propensity"] = final.predict_proba(f[FEATURES])[:, 1]
    scores["propensity_decile"] = pd.qcut(scores["propensity"].rank(method="first", ascending=False),
                                          10, labels=range(1, 11)).astype(int)
    scores["model_eligible"] = f["model_eligible"]
    scores.reset_index().to_parquet(DATA_PROCESSED / "propensity_scores.parquet", index=False)

    joblib.dump(tree, MODELS / "decision_tree.joblib")
    joblib.dump(logit, MODELS / "logistic_regression.joblib")
    final.save_model(MODELS / "xgboost_final.json")

    pd.set_option("display.width", 200)
    print("\nModel comparison (test set):\n" + comp.round(3).to_string())
    print("\nDecile lift (XGBoost, test set):\n" + dec.round(3).to_string())
    print("\nSHAP importance:\n" + imp.round(4).to_string(index=False))
    print(f"\nforce plot prescriber: {force_id}")
    print("\nDecision tree rules:\n" + export_text(tree, feature_names=FEATURES, decimals=3))


if __name__ == "__main__":
    main()
