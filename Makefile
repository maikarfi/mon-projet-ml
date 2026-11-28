.PHONY: installer donnees pipeline notebooks tests tout nettoyer

installer:
	pip install -r requirements.txt

donnees:
	python -m src.data.generate_dataset

pipeline:
	python -m src.pipeline

notebooks:
	python tools/build_notebooks.py
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace *.ipynb

tests:
	pytest

tout: donnees tests pipeline notebooks

nettoyer:
	rm -rf data/raw/* data/processed/* models/*.joblib
