FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy \
    scipy \
    matplotlib \
    seaborn \
    statsmodels \
    sktime \
    pandas \
    plotly \
    fastapi \
    "uvicorn[standard]" \
    scikit-learn \
    joblib \
    pydantic \
    mlflow \
    prometheus-client \
    prometheus-fastapi-instrumentator

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]