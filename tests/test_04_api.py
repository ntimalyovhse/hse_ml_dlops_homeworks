VALID_PAYLOAD = {
    "latitude": 51.51,
    "longitude": -0.13,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 1.0,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}

# Проверка health'а
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

# Базовый предикт работает
def test_predict_ok(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200

    body = response.json()
    assert body["price"] > 0
    assert isinstance(body["price"], float)
    assert "version_of_model" in body

# Если в некоторых полях None - не падаем
def test_predict_with_nulls(client):
    payload = {
        **VALID_PAYLOAD, 
        "bathrooms": None, 
        "bedrooms": None,
        "beds": None,
        "minimum_nights": None
    }
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["price"] > 0

# Возвращаем нужный код, если нет обязательного поля
def test_predict_missing_required_field(client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "latitude"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

# Возвращаем нужный код, если передали лищнее поле
def test_predict_extra_field(client):
    payload = {**VALID_PAYLOAD, "price": 100.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

# Возвращаем нужный код, если какое-то поле имеет не тот тип
def test_predict_wrong_type(client):
    payload = {**VALID_PAYLOAD, "latitude": "not-a-number"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422