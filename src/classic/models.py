"""Classificadores da Frente B, sempre num ``Pipeline`` com ``StandardScaler`` (CLAUDE.md, seção 3)."""
from __future__ import annotations

#: Combinações testadas na validação, por classificador.
DEFAULT_GRIDS: dict[str, list[dict]] = {
    "linearsvc": [{"C": C} for C in (0.01, 0.1, 1.0)],
    # RBF só depois do PCA, porque são 27 mil amostras de treino.
    "rbfsvc": [{"C": C, "n_pca": n} for n in (100, 200) for C in (3.0, 10.0)],
    "knn": [{"k": k, "metric": m} for m in ("euclidean", "cosine") for k in (1, 11, 31)],
}
MODELS = tuple(DEFAULT_GRIDS)


def build_model(name: str, params: dict, *, n_samples: int, n_features: int, seed: int, max_iter: int = 2000):
    """Monta o ``Pipeline``. ``n_samples`` e ``n_features`` limitam o PCA e o k em bases pequenas."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    if name == "linearsvc":
        return make_pipeline(StandardScaler(),
                             LinearSVC(C=params["C"], dual=False, max_iter=max_iter, random_state=seed))
    if name == "rbfsvc":
        n = min(params["n_pca"], n_features, n_samples - 1)
        return make_pipeline(StandardScaler(), PCA(n_components=n, random_state=seed),
                             SVC(C=params["C"], kernel="rbf", gamma="scale", cache_size=1000))
    if name == "knn":
        return make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=min(params["k"], n_samples), metric=params["metric"],
                                                  weights="distance", n_jobs=-1))
    raise ValueError(f"classificador desconhecido {name!r}; use um de {MODELS}")
