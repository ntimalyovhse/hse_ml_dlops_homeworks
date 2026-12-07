import pickle
import numpy as np

# Совпадения предсказаний загруженного и нового пайплайнов
def test_save_load_match(trained_pipeline, model_path, sample_df):
    with open(model_path, "rb") as f:
        loaded = pickle.load(f)

    X = sample_df.drop(columns=["price"])
    np.testing.assert_allclose(
        loaded.predict(X),
        trained_pipeline.predict(X),
        rtol=0, atol=1e-9,
    )

# Сохраняется не пустой файл (тут не знаю, как ещё проверить)
def test_saved_file_is_not_empty(model_path):
    assert model_path.is_file()
    assert model_path.stat().st_size > 0