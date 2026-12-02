"""
Segment prescribers into behavioural tiers.

1. Choose k: elbow (inertia) + silhouette for k = 2..8, Ward dendrogram on a sample.
2. Fit K-Means (k-means++, many seeds) at k = N_CLUSTERS on standardised features.
3. Cross-check with AgglomerativeClustering (Ward) - agreement via Adjusted Rand Index.
4. Profile and name the segments in adoption-curve language.

Outputs:
    data/processed/segments.parquet
    outputs/tables/cluster_selection.csv, segment_profiles.csv
    outputs/figures/02_elbow_silhouette.png, 03_dendrogram.png,
                    04_segments_pca.png, 05_segment_profile_heatmap.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, DATA_RAW, FIGURES, N_CLUSTERS, SEED, TABLES  # noqa: E402
from features import FEATURES  # noqa: E402
import plot_style as ps  # noqa: E402

K_RANGE = range(2, 9)
DENDRO_SAMPLE = 2000

# Columns shown in profiles (raw units, easier to read than z-scores).
PROFILE_COLS = [
    "rx_volume", "brand_share", "generic_share", "premium_class_share", "new_rx_share",
    "unique_patients", "product_breadth", "specialist_flag", "active_months",
    "volume_trend", "brand_share_trend", "avg_days_supply",
]


def select_k(X):
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED).fit(X)
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_)))
        print(f"  k={k}: inertia {km.inertia_:,.0f}  silhouette {rows[-1]['silhouette']:.3f}")
    return pd.DataFrame(rows)


def plot_elbow_silhouette(sel):
    fig, axes = ps.plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, title in [(axes[0], "inertia", "Elbow: within-cluster sum of squares"),
                           (axes[1], "silhouette", "Silhouette score (higher = better separated)")]:
        ax.plot(sel["k"], sel[col], color=ps.SERIES[0], marker="o", markersize=7)
        chosen = sel.loc[sel["k"] == N_CLUSTERS, col].iloc[0]
        ax.scatter([N_CLUSTERS], [chosen], s=110, color=ps.SERIES[1], zorder=3,
                   edgecolor=ps.SURFACE, linewidth=2)
        ax.annotate(f"k = {N_CLUSTERS}", (N_CLUSTERS, chosen), xytext=(8, 8),
                    textcoords="offset points", color=ps.TEXT)
        ax.set_title(title)
        ax.set_xlabel("Number of clusters (k)")
        ax.set_xticks(list(K_RANGE))
    axes[0].set_ylabel("Inertia")
    axes[1].set_ylabel("Silhouette")
    fig.tight_layout()
    ps.save(fig, FIGURES / "02_elbow_silhouette.png")


def plot_dendrogram(X):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(DENDRO_SAMPLE, len(X)), replace=False)
    Z = linkage(X[idx], method="ward")
    fig, ax = ps.plt.subplots(figsize=(10, 4))
    dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, no_labels=True,
               color_threshold=Z[-(N_CLUSTERS - 1), 2],
               above_threshold_color=ps.NEUTRAL, link_color_func=None)
    # Cut height that yields N_CLUSTERS clusters: between the (k-1)th and kth last merge.
    cut = (Z[-(N_CLUSTERS - 1), 2] + Z[-N_CLUSTERS, 2]) / 2
    ax.axhline(cut, color=ps.TEXT_2, linestyle="--", linewidth=1)
    ax.annotate(f"cut -> {N_CLUSTERS} clusters", (ax.get_xlim()[1], cut), xytext=(-5, 5),
                textcoords="offset points", ha="right", color=ps.TEXT_2)
    ax.set_title(f"Ward dendrogram (random sample of {len(idx):,} prescribers, last 30 merges)")
    ax.set_ylabel("Merge distance (Ward)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    ps.save(fig, FIGURES / "03_dendrogram.png")
    # Merge-distance gaps: a big jump just above the cut supports the chosen k.
    last = Z[-8:, 2][::-1]
    return pd.DataFrame({"clusters_after_merge": range(1, 9), "merge_distance": last})


def name_segments(profile):
    """Assign adoption-curve names from the cluster centres (robust to label order)."""
    names = {}
    remaining = list(profile.index)
    low = profile.loc[remaining, "rx_volume"].idxmin()
    names[low] = "Low-volume occasional"
    remaining.remove(low)
    price = profile.loc[remaining, "generic_share"].idxmax()
    names[price] = "Price / generic-sensitive"
    remaining.remove(price)
    early = (profile.loc[remaining, "premium_class_share"].rank()
             + profile.loc[remaining, "new_rx_share"].rank()).idxmax()
    names[early] = "Early adopters"
    remaining.remove(early)
    for r in remaining:
        names[r] = "Mainstream high-volume"
    return names


SEGMENT_ORDER = ["Early adopters", "Mainstream high-volume", "Price / generic-sensitive",
                 "Low-volume occasional"]


def plot_pca(X, seg_names):
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    P = pca.transform(X)
    fig, ax = ps.plt.subplots(figsize=(7.5, 5.5))
    for i, name in enumerate(SEGMENT_ORDER):
        m = seg_names == name
        ax.scatter(P[m, 0], P[m, 1], s=10, alpha=0.55, color=ps.SERIES[i], marker=ps.MARKERS[i],
                   linewidths=0, label=f"{name} ({m.sum():,})")
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} of variance)")
    ax.set_title("Prescriber segments projected on the first two principal components")
    ax.legend(loc="best", markerscale=2.2)
    fig.tight_layout()
    ps.save(fig, FIGURES / "04_segments_pca.png")
    return P


def plot_profile_heatmap(f, seg_col="segment_name"):
    means = f.groupby(seg_col)[PROFILE_COLS].mean().loc[SEGMENT_ORDER]
    z = (means - f[PROFILE_COLS].mean()) / f[PROFILE_COLS].std()
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#1757ac", "#6aabf1", "#efefef", "#f29a9a", "#c42f30"])
    fig, ax = ps.plt.subplots(figsize=(11, 3.4))
    im = ax.imshow(z.values, cmap=cmap, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(PROFILE_COLS)), [c.replace("_", " ") for c in PROFILE_COLS],
                  rotation=35, ha="right")
    ax.set_yticks(range(len(SEGMENT_ORDER)), SEGMENT_ORDER)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for j in range(z.shape[1]):
        # One number format per column so values in a column are comparable.
        fmt = "{:.0f}" if means.iloc[:, j].abs().max() >= 10 else "{:.2f}"
        for i in range(z.shape[0]):
            v = means.iloc[i, j]
            txt = fmt.format(v)
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if abs(z.iloc[i, j]) > 1.1 else ps.TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("z-score vs all prescribers", color=ps.TEXT_2)
    cb.outline.set_visible(False)
    ax.set_title("Segment profiles (cell = segment mean in raw units, colour = z-score)")
    fig.tight_layout()
    ps.save(fig, FIGURES / "05_segment_profile_heatmap.png")


def main():
    ps.apply()
    f = pd.read_parquet(DATA_PROCESSED / "prescriber_features.parquet")
    X_df = pd.read_parquet(DATA_PROCESSED / "X_scaled.parquet").loc[f["prescriber_id"]]
    X = X_df[FEATURES].to_numpy()

    print("Selecting k:")
    sel = select_k(X)
    # Rounded: multithreaded BLAS changes the last digits between runs.
    sel.round(4).to_csv(TABLES / "cluster_selection.csv", index=False)
    plot_elbow_silhouette(sel)
    merges = plot_dendrogram(X)
    merges.round(2).to_csv(TABLES / "dendrogram_merge_distances.csv", index=False)
    print("Ward merge distances (top of tree):\n" + merges.round(1).to_string(index=False))

    km = KMeans(n_clusters=N_CLUSTERS, init="k-means++", n_init=50, random_state=SEED).fit(X)
    agg = AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage="ward").fit(X)
    ari_methods = adjusted_rand_score(km.labels_, agg.labels_)
    sil_agg = silhouette_score(X, agg.labels_)

    f["cluster_id"] = km.labels_
    f["cluster_agglo"] = agg.labels_
    profile = f.groupby("cluster_id")[PROFILE_COLS].mean()
    names = name_segments(profile)
    f["segment_name"] = f["cluster_id"].map(names)

    P = plot_pca(X, f["segment_name"].to_numpy())
    f["pc1"], f["pc2"] = P[:, 0], P[:, 1]
    plot_profile_heatmap(f)

    # Segment profile table (raw units) + size + switch rate + value.
    prof = f.groupby("segment_name").agg(
        prescribers=("prescriber_id", "size"),
        **{c: (c, "mean") for c in PROFILE_COLS},
        net_sales_gbp_per_prescriber=("obs_net_sales_gbp", "mean"),
        switch_rate=("switched", "mean"),
    ).loc[SEGMENT_ORDER]
    prof.insert(1, "share_of_prescribers", prof["prescribers"] / prof["prescribers"].sum())
    prof.round(3).to_csv(TABLES / "segment_profiles.csv")

    f[["prescriber_id", "cluster_id", "segment_name", "cluster_agglo", "pc1", "pc2"]].to_parquet(
        DATA_PROCESSED / "segments.parquet", index=False)

    print(f"\nK-Means k={N_CLUSTERS}: silhouette {silhouette_score(X, km.labels_):.3f} | "
          f"Agglomerative (Ward) silhouette {sil_agg:.3f}")
    print(f"Agreement K-Means vs Agglomerative (ARI): {ari_methods:.3f}")

    gt_path = DATA_RAW / "_ground_truth.parquet"
    if gt_path.exists():  # synthetic data only: did we recover the planted archetypes?
        gt = pd.read_parquet(gt_path).set_index("prescriber_id").loc[f["prescriber_id"]]
        print(f"Recovery of planted archetypes (ARI): {adjusted_rand_score(gt['archetype'], km.labels_):.3f}")
        print(pd.crosstab(f["segment_name"].to_numpy(), gt["archetype"].to_numpy(),
                          rownames=["segment"], colnames=["planted"]))

    pd.set_option("display.width", 200)
    print("\nSegment profiles:\n" + prof.round(2).T.to_string())


if __name__ == "__main__":
    main()
