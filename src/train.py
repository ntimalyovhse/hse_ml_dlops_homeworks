import os
import sys
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor

from preprocessor import (
    _dist_center, _dist_center_names,
    _parse_property_type, _parse_property_type_names,
)

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "https://storage.yandexcloud.net")
S3_REGION = os.environ.get("S3_REGION", "ru-central1")
S3_BUCKET = os.environ["S3_BUCKET"]
S3_KEY = os.environ["S3_KEY"]
AWS_KEY_ID = os.environ["AWS_ACCESS_KEY_ID"]
AWS_SECRET = os.environ["AWS_SECRET_ACCESS_KEY"]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/models/model.pkl"))
RANDOM_STATE = 42


def read_s3_csv():
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=AWS_KEY_ID,
        aws_secret_access_key=AWS_SECRET,
        region_name=S3_REGION,
    )
    obj = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
    return pd.read_csv(obj["Body"])

def build_preprocessor():
    return ColumnTransformer(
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

def main():
    print(f"Reading s3://{S3_BUCKET}/{S3_KEY}")
    df = read_s3_csv()
    print("Shape:", df.shape)

    df = df.drop(columns=['snapshot_date', 'listing_id'])
    X = df.drop(columns=['price'])
    y_log = np.log1p(df['price'])

    X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=RANDOM_STATE)

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train, y_train)

    feature_names = list(preprocessor.get_feature_names_out(X_train.columns))
    cat_indices = [i for i, n in enumerate(feature_names) if n == 'neighbourhood_cleansed']
    print("Features:", feature_names)
    print("cat_indices:", cat_indices)

    pipeline = Pipeline([
        ('prep', preprocessor),
        ('model', CatBoostRegressor(
            iterations=2000,
            learning_rate=0.03,
            depth=6,
            loss_function='RMSE',
            random_seed=RANDOM_STATE,
            cat_features=cat_indices,
            early_stopping_rounds=100,
            verbose=200,
        )),
    ])
    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    mae  = mean_absolute_error(np.expm1(y_test.values), np.expm1(pred))
    rmse = np.sqrt(mean_squared_error(np.expm1(y_test.values), np.expm1(pred)))
    print(f"TEST MAE = {mae:.4f}")
    print(f"TEST RMSE = {rmse:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)