# Simple Fraud detection tutorial example
It is simple example to get you familiar with mlflow usage in data science projects.

### Data
Create Data folder and put there data from:
https://www.kaggle.com/datasets/kartik2112/fraud-detection

### Prerequisites
Install poetry the way you like it. You can use it even as env manager (if so then skip conda path). If you still don't want to use poetry, then simply install the dependencies manually from pyproject.toml.
Recomended way to install poetry:
1) sudo apt install pipx
2) pipx install poetry
3) nano ~/.config/pypoetry/config.toml  # if you would like to use with conda
```
[virtualenvs]
create = false
```

### Run project
1) You can edit credentials in docker-compose.yml and run it
2) Set up environment:
```bash
cd Fraud_detection
conda create -n Fraud_detection python=3.10
conda activate Fraud_detection
poetry install --no-root
```
3) go through create_data.ipynb to create database which will be used for training
4) go through train.ipynb to train models and register the best