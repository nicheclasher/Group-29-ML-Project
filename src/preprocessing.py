import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (StandardScaler,MinMaxScaler,OneHotEncoder,FunctionTransformer)
from sklearn.base import BaseEstimator, TransformerMixin

NUM_COLS = [
    "LeadTime", "ArrivalDateYear",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled"
]

CAT_COLS = [
    "ArrivalDateMonth", "Meal", "Country",
    "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "CustomerType"
]
class IQRCapper(BaseEstimator, TransformerMixin):

    def __init__(self, indices=(0,), factor=1.5):
        self.indices = indices
        self.factor = factor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        q1 = np.percentile(X[:, self.indices], 25, axis=0)
        q3 = np.percentile(X[:, self.indices], 75, axis=0)

        iqr = q3 - q1

        self.lower_ = np.maximum(0, q1 - self.factor * iqr)
        self.upper_ = q3 + self.factor * iqr

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()

        X[:, self.indices] = np.clip(
            X[:, self.indices],
            self.lower_,
            self.upper_
        )

        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

# Create booking-time engineered features
def add_booking_features(X):
    X = X.copy()
    total_nights = (
        X["StaysInWeekendNights"] + X["StaysInWeekNights"]
    )
    guests = X["Adults"] + X["Children"].fillna(0) + X["Babies"]

    X["guest_nights"] = guests * total_nights

    X["weekend_share"] = (
        X["StaysInWeekendNights"]
        / total_nights.replace(0, np.nan)
    )

    month_numbers = {
        month: i for i, month in enumerate([
            "January", "February", "March", "April",
            "May", "June", "July", "August",
            "September", "October", "November", "December"
        ], start=1)
    }

    arrival = pd.to_datetime({
        "year": X["ArrivalDateYear"],
        "month": X["ArrivalDateMonth"].map(month_numbers),
        "day": X["ArrivalDateDayOfMonth"]
    }, errors="coerce")

    dow = arrival.dt.dayofweek

    X["arrival_dow_sin"] = np.sin(2 * np.pi * dow / 7)
    X["arrival_dow_cos"] = np.cos(2 * np.pi * dow / 7)

    X["lead_prev_cancel"] = (
        X["LeadTime"] * (X["PreviousCancellations"] > 0)
    )

    return X

# Build a configurable preprocessing pipeline
def build_preprocessor(
    feature_set="original",
    num_strategy="median",
    scaler="standard",
    rare_frequency=None,
    missing_indicator=False,
    cap_outliers=False
):

    numerical = NUM_COLS.copy()
    categorical = CAT_COLS.copy()
    feature_step = "passthrough"

    if feature_set in ["engineered", "reduced"]:

        feature_step = FunctionTransformer(
            add_booking_features, validate=False
        )

        numerical += [
            "guest_nights", "weekend_share",
            "arrival_dow_sin", "arrival_dow_cos",
            "lead_prev_cancel"
        ]

    if feature_set == "reduced":

        numerical = [
            c for c in numerical
            if c not in ["ArrivalDateYear", "ArrivalDateDayOfMonth"]
        ]

        categorical.remove("ArrivalDateMonth")

    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "none": "passthrough"
    }

    num_steps = [
        ("imputer", SimpleImputer(
            strategy=num_strategy,
            add_indicator=missing_indicator,
            keep_empty_features=True
        ))
    ]

    if cap_outliers:
        indices = tuple(numerical.index(c) for c in [
            "LeadTime", "StaysInWeekNights"
        ])

        num_steps.append(("capper", IQRCapper(indices=indices)))

    num_steps.append(("scaler", scalers[scaler]))

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=rare_frequency
        ))
    ])

    columns = ColumnTransformer([
        ("num", Pipeline(num_steps), numerical),
        ("cat", cat_pipeline, categorical)
    ], remainder="drop")

    return Pipeline([
        ("features", feature_step),
        ("columns", columns)
    ])


# Combine preprocessing and a machine learning model

def build_model_pipeline(estimator, **options):

    return Pipeline([
        ("preprocessor", build_preprocessor(**options)),
        ("model", estimator)
    ])

# Create booking-time engineered features
def add_booking_features(X):
    X = X.copy()
    total_nights = (
        X["StaysInWeekendNights"] + X["StaysInWeekNights"]
    )
    guests = X["Adults"] + X["Children"].fillna(0) + X["Babies"]

    X["guest_nights"] = guests * total_nights

    X["weekend_share"] = (
        X["StaysInWeekendNights"]
        / total_nights.replace(0, np.nan)
    )

    month_numbers = {
        month: i for i, month in enumerate([
            "January", "February", "March", "April",
            "May", "June", "July", "August",
            "September", "October", "November", "December"
        ], start=1)
    }

    arrival = pd.to_datetime({
        "year": X["ArrivalDateYear"],
        "month": X["ArrivalDateMonth"].map(month_numbers),
        "day": X["ArrivalDateDayOfMonth"]
    }, errors="coerce")

    dow = arrival.dt.dt.day_of_week

    X["arrival_dow_sin"] = np.sin(2 * np.pi * dow / 7)
    X["arrival_dow_cos"] = np.cos(2 * np.pi * dow / 7)

    X["lead_prev_cancel"] = (
        X["LeadTime"] * (X["PreviousCancellations"] > 0)
    )

    return X

# Create booking-time engineered features
def add_booking_features(X):
    X = X.copy()
    total_nights = (
        X["StaysInWeekendNights"] + X["StaysInWeekNights"]
    )
    guests = X["Adults"] + X["Children"].fillna(0) + X["Babies"]

    X["guest_nights"] = guests * total_nights

    X["weekend_share"] = (
        X["StaysInWeekendNights"]
        / total_nights.replace(0, np.nan)
    )

    month_numbers = {
        month: i for i, month in enumerate([
            "January", "February", "March", "April",
            "May", "June", "July", "August",
            "September", "October", "November", "December"
        ], start=1)
    }

    arrival = pd.to_datetime({
        "year": X["ArrivalDateYear"],
        "month": X["ArrivalDateMonth"].map(month_numbers),
        "day": X["ArrivalDateDayOfMonth"]
    }, errors="coerce")

    dow = arrival.dt.dayofweek

    X["arrival_dow_sin"] = np.sin(2 * np.pi * dow / 7)
    X["arrival_dow_cos"] = np.cos(2 * np.pi * dow / 7)

    X["lead_prev_cancel"] = (
        X["LeadTime"] * (X["PreviousCancellations"] > 0)
    )

    return X
