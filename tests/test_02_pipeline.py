import numpy as np
import pandas as pd

# Проверяем, как пайплайн обрабатывает одну строку
def test_pipeline_predicts_single_row(trained_pipeline):
    row = pd.DataFrame([{
        "latitude": 51.51, 
        "longitude": -0.13,
        "accommodates": 2, 
        "bathrooms": 1.0, 
        "bedrooms": 1.0, 
        "beds": 1.0,
        "minimum_nights": 1.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }])
    pred = trained_pipeline.predict(row)
    assert len(pred) == 1
    assert np.isfinite(pred[0])

# NaN's не ломают пайплайн
def test_pipeline_handles_nans(trained_pipeline):
    row = pd.DataFrame([{
        "latitude": 51.51, 
        "longitude": -0.13,
        "accommodates": 2, 
        "bathrooms": np.nan, 
        "bedrooms": np.nan,
        "beds": np.nan, 
        "minimum_nights": np.nan,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }])
    pred = trained_pipeline.predict(row)
    assert np.isfinite(pred[0])

# Проверка, что полный прогон возвращает нудное число строк
def test_pipeline_output_shape_full(trained_pipeline, sample_df):
    X = sample_df.drop(columns=["price"])
    pred = trained_pipeline.predict(X)
    assert pred.shape == (len(X),)