# Репозиторий для домашних заданий по ML/DLOps
## Задача
Задача состоит в разработке индивидуального ML-проекта: чтение данных из S3, обучение и сохранение sklearn-Pipeline, создание обёртки в виде Docker-контейнеров, объединённых Docker Compose и общим volume.  
Далее планируется добавление регистрации экспериментов, тестов, их автоматизация с помощью github actions и разработка интерфейса на streamlit/fastapi

## Данные
Работа производится с данными AirBnb об аренде квартир, комнат и пр. Решается задача регрессии - предсказания стоимости помещения по его характеристикам.  
Данные представляют из себя одну таблицу (CSV-файл на S3 хранилище) с 13 столбцами и 5724 строками.  
Содержится информация о местоположении (широта и долгота), количестве гостей, ванных комнат, спален и кроватей, типе комнаты и здания, районе, минимальном арендуемом числе ночей и стоимости. 

## Настройки для получения данных
Данные расположены в бакете S3-хранилища. Функция их получения появится в репозитории позднее.  
Функция предусматривает обработку ошибок и обращение к локальной копии файла как механизм fallback (если таковая имеется)

## Запуск

### Требования
- Docker Desktop (Windows/macOS) или Docker Engine + compose plugin (Linux).
- На Windows — включённый WSL 2 и интеграция с Docker Desktop.
- Доступ к S3-бакету с ключами `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`.

### Настройка переменных окружения
Скопируйте шаблон и заполните реальными значениями:

```bash
cp .env.example .env
```

.env содержит:   
S3_BUCKET=mlops26-course-bucket  
S3_KEY=prepared/train.csv  
S3_ENDPOINT=https://storage.yandexcloud.net  
S3_REGION=ru-central1  
AWS_ACCESS_KEY_ID=your_key_id_here  
AWS_SECRET_ACCESS_KEY=your_secret_here  
MODEL_PATH=/app/models/model.pkl  

### Запуск обучения в Docker

```bash
cd docker
docker compose run --rm train
```

### Запуск сервиса Docker-API

Доступен также запуск двух контейнеров с возможностью сделать предсказание через /post. Для этого:  
1. Запускаем контейнеры
```bash
cd docker
docker compose up --build
```

2. Отправляем тестовый запрос:
```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"latitude":51.51,"longitude":-0.13,"accommodates":2,
       "bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":1,
       "neighbourhood_cleansed":"Westminster",
       "property_type":"Entire rental unit","room_type":"Entire home/apt"}'
# {"price":279.219,"version_of_model":"airbnb-catboost-v1"}
```

## Streamlit-дашборд анализа предсказаний

Локальный интерфейс для сравнения распределений цен между двумя выборками предсказаний (условного эталона и новых данных). Работает с CSV без запущенного докера/FastAPI-приложения

### Запуск

```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```

### Использование
После запуска приложение откроется на localhost. Необходимо загрузить базовую выборку в левое поле, "новую" - в правое.  
Данные можно взять из `/data`: baseline - базовая выборка, new - новая.  
Для каждой выборки приложение покажет статистики, а ниже - сравнительный анализ