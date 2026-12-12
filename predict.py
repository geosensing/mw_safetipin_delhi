"""Predict whether Muse recorded a female pedestrian in a selected photo."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from revisits import DEFAULT, enrich

SOURCE = Path("../mw_crowdphotos/outputs/coded_photo_place_metadata.csv")
MODELS = {
    "base": [],
    "people": ["people"],
    "men": ["men"],
    "both": ["people", "men"],
    "extended": ["people", "men", "sidewalk", "lamp"],
}


def prepare_data():
    raw = pd.read_csv(SOURCE).query("city_ascii == 'New Delhi'")
    photos = pd.DataFrame(enrich(DEFAULT))
    places = pq.read_table(
        DEFAULT / "places365.parquet",
        columns=["uuid", "place"],
        filters=[("uuid", "in", raw.uuid.tolist())],
    ).to_pandas()
    counts = [
        "women_count",
        "men_count",
        "men_twowheeler",
        "women_twowheeler",
        "unclear_count",
        "person_count",
        "rider_count",
    ]
    data = (
        raw[["uuid", *counts]]
        .merge(photos, validate="1:1")
        .merge(places, validate="1:1")
    )
    if len(data) != len(raw) or data[counts].isna().any().any():
        raise ValueError("Incomplete photo linkage or counts")
    data["market"] = data.place.eq("market")
    data["road_visible"] = data.Road > 0
    data["sidewalk"] = data.Sidewalk > 0
    data["lamp"] = data["Street-Light"] > 0
    # Preserve geographic exclusions without publishing camera coordinates.
    splits = {}
    for label, subset in samples(data):
        for i, (train, test) in enumerate(spatial_folds(subset)):
            role = np.full(len(data), "skip")
            role[subset.index[train]] = "fit"
            role[subset.index[test]] = "test"
            splits[f"{label}_split_{i}"] = role
    fields = [
        "year",
        "women_count",
        "men_count",
        "person_count",
        "rider_count",
        "road_visible",
        "sidewalk",
        "lamp",
        "market",
    ]
    data[fields].join(pd.DataFrame(splits)).to_csv("pilot.csv", index=False)


def load_data():
    data = pd.read_csv("pilot.csv")
    data["men"] = np.log1p(data.men_count)
    data["people"] = np.log1p(data.person_count + data.rider_count)
    data["seen"] = (data.women_count > 0).astype(int)
    return data


def samples(data):
    yield "all", data
    yield "exclude_cluster", data[data.year != 2017]
    yield "road_visible", data[data.road_visible]


def folds(data, label):
    roles = data.filter(regex=f"^{label}_split_")
    if not roles.eq("test").sum(axis=1).eq(1).all():
        raise ValueError("Each frame needs one test split")
    for column in roles:
        test = np.flatnonzero(roles[column] == "test")
        if len(test):
            yield np.flatnonzero(roles[column] == "fit"), test


def spatial_folds(data):
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(
        data.lon.to_numpy(), data.lat.to_numpy()
    )
    xy = np.column_stack([x, y])
    cells = np.unique(np.floor(xy / 300), axis=0, return_inverse=True)[1].ravel()
    roads = [set(re.findall(r"\d+", str(s))) for s in data.osmid]
    for cell in np.unique(cells):
        test = np.flatnonzero(cells == cell)
        held = set().union(*(roads[i] for i in test))
        far = cdist(xy, xy[test]).min(axis=1) > 100
        train = np.flatnonzero(far & [not held.intersection(r) for r in roads])
        yield train, test


def evaluate(data, label):
    y = data.seen.to_numpy()
    splits = list(folds(data, label))
    for name, fields in MODELS.items():
        x = data[fields].to_numpy(dtype=float)
        pred = np.full(len(y), np.nan)
        for train, test in splits:
            if fields:
                fit = LogisticRegression().fit(x[train], y[train])
                pred[test] = fit.predict_proba(x[test])[:, 1]
            else:
                pred[test] = y[train].mean()
        result = dict(
            sample=label,
            photos=len(y),
            positive=y.sum(),
            cells=len(splits),
            model=name,
            brier=brier_score_loss(y, pred),
            auc=roc_auc_score(y, pred),
        )
        if fields:
            fit = LogisticRegression().fit(x, y)
            result.update(
                intercept=fit.intercept_[0], **dict(zip(fields, fit.coef_[0]))
            )
        yield result


if __name__ == "__main__":
    d = load_data()
    print("market", d.market.sum())
    results = []
    for label, frame in samples(d):
        print(
            label,
            frame.groupby(
                pd.cut(frame.men_count, [-1, 0, 1, 2, 5, np.inf]), observed=True
            ).seen.agg(["sum", "size", "mean"]),
        )
        results.extend(evaluate(frame, label))
    pd.DataFrame(results).to_csv("prediction.csv", index=False, float_format="%.6f")
