
import biathlonresults
import pandas as pd
import numpy as np

from datetime import datetime, timezone
from xgboost import XGBRanker



FEATURES = [
    "season",
    "ort",
    "monat_sin",
    "monat_cos",
    "cat",
    "disciplinne",
    "athlete",
    "nat",
]

CATEGORICAL_FEATURES = [
    "ort",
    "cat",
    "disciplinne",
    "athlete",
    "nat",
]


def current_season_start():
    """Determine the current biathlon season's starting year."""
    now = datetime.now(timezone.utc)

    if now.month >= 7:
        return now.year-7, now.year

    return now.year-8, now.year - 1


def prepare_features(data):
    data = data.copy()

    data["Datum"] = pd.to_datetime(
        data["zeitpunkt"], utc=True, errors="coerce"
    )

    data["monat_sin"] = np.sin(
        2 * np.pi * data["Datum"].dt.month / 12
    )

    data["monat_cos"] = np.cos(
        2 * np.pi * data["Datum"].dt.month / 12
    )

    data["season"] = pd.to_numeric(
        data["season"], errors="coerce"
    )

    return data


def download_historical_data(progress=None):
    """Download all available completed World Cup races."""

    recent_data = []

    start_year, end_year = current_season_start()
    season_begin = end_year
    season_end = end_year + 1

    seasons = list(range(end_year, start_year - 1, -1))

    for season_start in seasons:

        season_id = (
            f"{season_start % 100:02d}"
            f"{(season_start + 1) % 100:02d}"
        )

        if progress:
            progress(
                f"Downloading season {season_id}..."
            )

        events = biathlonresults.events(
            season_id,
            level=biathlonresults.consts.LevelType.BMW_IBU_WC
        )

        for event in events:

            venue = event["ShortDescription"]

            races = biathlonresults.competitions(
                event["EventId"]
            )

            for race in races:

                start_time = race.get("StartTime")

                if not start_time:
                    continue

                date = datetime.fromisoformat(
                    start_time.replace("Z", "+00:00")
                )

                if date >= datetime.now(timezone.utc):
                    continue

                race_results = biathlonresults.results(
                    race_id=race["RaceId"]
                )

                for result in race_results.get("Results", []):

                    rank = pd.to_numeric(
                        result.get("Rank"),
                        errors="coerce"
                    )

                    if pd.isna(rank):
                        continue

                    athlete = result.get("ShortName")
                    nat = result.get("Nat")

                    if not athlete or not nat:
                        continue

                    recent_data.append({
                        "season": event.get(
                            "SeasonId", season_id
                        ),
                        "ort": venue,
                        "cat": race.get("catId"),
                        "disciplinne": race.get("DisciplineId"),
                        "zeitpunkt": start_time,
                        "rank": rank,
                        "athlete": athlete,
                        "nat": nat,
                    })

    if not recent_data:
        raise ValueError(
            "No historical race results were downloaded."
        )

    return pd.DataFrame(recent_data)


def train_model(progress=None):
    """Download fresh data and train a new XGBRanker."""

    if progress:
        progress("Downloading historical results...")

    df = download_historical_data(progress)

    if progress:
        progress("Preparing training data...")

    df = prepare_features(df)

    df["rank"] = pd.to_numeric(
        df["rank"], errors="coerce"
    )

    group_columns = [
        "season",
        "ort",
        "Datum",
        "cat",
        "disciplinne",
    ]

    df["Relevance"] = (
        df.groupby(group_columns)["rank"]
        .transform("max") + 1 - df["rank"]
    )

    df["Group"] = (
        df[group_columns]
        .astype(str)
        .agg("_".join, axis=1)
    )

    df = df.loc[
        np.isfinite(df["Relevance"])
    ].copy()

    if df.empty:
        raise ValueError("No valid training observations.")

    df = df.sort_values("Group").copy()

    X_train = df[FEATURES].copy()
    y_train = df["Relevance"].copy()

    for col in CATEGORICAL_FEATURES:
        X_train[col] = X_train[col].astype("category")

    group_sizes = (
        df.groupby("Group", sort=False)
        .size()
        .tolist()
    )

    assert len(X_train) == sum(group_sizes)

    if progress:
        progress(
            f"Training model on {len(df):,} athlete results..."
        )

    model = XGBRanker(
        objective="rank:pairwise",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        enable_categorical=True,
        tree_method="hist",
        random_state=42,
    )

    model.fit(
        X_train,
        y_train,
        group=group_sizes,
        verbose=False,
    )

    if progress:
        progress("Model successfully trained!")

    return model, X_train, len(df)


def predict_race(race, event, progress=None):
    """Train a fresh model and predict a selected race."""

    model, X_train, training_rows = train_model(progress)

    if progress:
        progress("Downloading race start list...")

    race_results = biathlonresults.results(
        race_id=race["RaceId"]
    )

    participants = race_results.get("Results", [])

    if not participants:
        raise ValueError(
            "No start list is available yet for this race. "
            "Please try again once the official start list "
            "has been published."
        )

    start_time = race["StartTime"]

    new_event = pd.DataFrame([
        {
            "season": event.get("SeasonId"),
            "ort": event["ShortDescription"],
            "cat": race["catId"],
            "disciplinne": race["DisciplineId"],
            "athlete": result.get("ShortName"),
            "nat": result.get("Nat"),
            "zeitpunkt": start_time,
        }
        for result in participants
        if result.get("ShortName") and result.get("Nat")
    ])

    if new_event.empty:
        raise ValueError("No valid athletes in the start list.")

    new_event = prepare_features(new_event)

    X_new = new_event[FEATURES].copy()

    # Match the categories used during model training.
    for col in CATEGORICAL_FEATURES:
        X_new[col] = pd.Categorical(
            X_new[col],
            categories=X_train[col].cat.categories
        )

    if progress:
        progress("Calculating predicted rankings...")

    new_event["Score"] = model.predict(X_new)

    new_event["Predicted_Rank"] = (
        new_event["Score"]
        .rank(ascending=False, method="first")
        .astype(int)
    )

    results = new_event.sort_values(
        "Predicted_Rank"
    )

    return results, training_rows
