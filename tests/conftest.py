import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from preprocessor import _dist_center, _dist_center_names, _parse_property_type, _parse_property_type_names

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from catboost import CatBoostRegressor

import api
from fastapi.testclient import TestClient

# Фикстура с небольшим куском данных
@pytest.fixture(scope="session")
def sample_df():
    rng = np.random.default_rng(42)
    n = 20
    return pd.DataFrame({
        "latitude": rng.uniform(51.45, 51.55, n),
        "longitude": rng.uniform(-0.20, -0.05, n),
        "accommodates": rng.integers(1, 6, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0, np.nan], n),
        "bedrooms": rng.choice([1.0, 2.0, np.nan], n),
        "beds": rng.choice([1.0, 2.0, 3.0, np.nan], n),
        "minimum_nights": rng.choice([1.0, 2.0, 3.0, np.nan], n),
        "neighbourhood_cleansed": rng.choice(
            ["Westminster", "Camden", "Hackney", "Croydon"], n),
        "property_type": rng.choice(
            ["Entire rental unit", "Private room in home",
             "Entire condo", "Shared room in home"], n),
        "room_type": rng.choice(
            ["Entire home/apt", "Private room", "Shared room", "Hotel room"], n),
        "price": rng.uniform(50, 400, n),
    })


@pytest.fixture(scope="session")
def sample_csv_bytes(sample_df):
    return sample_df.to_csv(index=False).encode("utf-8")


# Фикстура с пайплайном
@pytest.fixture(scope="session")
def trained_pipeline(sample_df):
    preprocessor = ColumnTransformer(
        transformers=[
            ('num_impute', SimpleImputer(strategy='median'),
                ['accommodates', 'bathrooms', 'bedrooms', 'beds']),
            ('min_nights', Pipeline([
                ('impute', SimpleImputer(strategy='median')),
                ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
            ]), ['minimum_nights']),
            ('room_type', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), ['room_type']),
            ('dist', FunctionTransformer(_dist_center, feature_names_out=_dist_center_names), ['latitude', 'longitude']),
            ('prop_flags', FunctionTransformer(_parse_property_type, feature_names_out=_parse_property_type_names), ['property_type']),
            ('cat_keep', 'passthrough', ['neighbourhood_cleansed']),
            ('num_keep', 'passthrough', ['latitude', 'longitude']),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    )

    X = sample_df.drop(columns=['price'])
    y = np.log1p(sample_df['price'])

    preprocessor.fit(X, y)
    feature_names = list(preprocessor.get_feature_names_out(X.columns))
    cat_indices = [i for i, name in enumerate(feature_names) if name == 'neighbourhood_cleansed']

    pipeline = Pipeline([
        ('prep', preprocessor),
        ('model', CatBoostRegressor(
            iterations=10,
            depth=2,
            learning_rate=0.1,
            loss_function='RMSE',
            random_seed=42,
            cat_features=cat_indices,
            verbose=0,
        )),
    ])
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, trained_pipeline):
    path = tmp_path_factory.mktemp("model_tests") / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(trained_pipeline, f)
    return path


@pytest.fixture
def client(monkeypatch, model_path):
    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    with TestClient(api.app) as c:
        yield c