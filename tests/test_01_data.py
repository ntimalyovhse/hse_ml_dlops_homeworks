import pandas as pd

# После препроцессинга корректно убрались NaN'ы
def test_preprocess_removes_nans(trained_pipeline, sample_df):
    X = sample_df.drop(columns=["price"])
    prep = trained_pipeline.named_steps["prep"]
    X_transformed = prep.transform(X)

    assert not pd.isna(X_transformed).any()
    assert X_transformed.shape[0] == len(X)

# Нет дублей или строки не удалились ошибочно
def test_preprocess_preserves_rows(trained_pipeline, sample_df):
    X = sample_df.drop(columns=["price"])
    prep = trained_pipeline.named_steps["prep"]
    X_transformed = prep.transform(X)

    assert X_transformed.shape[0] == len(sample_df)

# Всё нормально логарифмируется
# Значения на основе данных, log(180) это примерно 5.2, тут с запасом
def test_minimum_nights_is_log_transformed(trained_pipeline, sample_df):
    X = sample_df.drop(columns=["price"])
    prep = trained_pipeline.named_steps["prep"]
    X_transformed = prep.transform(X)

    feature_names = list(prep.get_feature_names_out(X.columns))
    idx = feature_names.index("minimum_nights")
    col = X_transformed[:, idx]

    assert (col >= 0).all()
    assert (col < 6).all()