.PHONY: setup data train notebook test lint api app docker-build docker-run

setup:
	uv sync --python 3.11

data:
	uv run python -m src.data.download

train:
	uv run python -m src.models.train

notebook:
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_cohort_audit.ipynb

test:
	uv run pytest -v

lint:
	uv run ruff check .

api:
	uv run uvicorn src.serving.api:app --host 0.0.0.0 --port 8001

app:
	uv run streamlit run app/streamlit_app.py --server.port 8501

docker-build:
	docker build -t hospital-readmission-api:latest .

docker-run:
	docker run --rm -p 8001:8000 --name readmission-api-test hospital-readmission-api:latest
