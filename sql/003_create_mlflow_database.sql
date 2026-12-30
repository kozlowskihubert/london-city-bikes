-- Separate database for MLflow run metadata, on the same PostgreSQL server as the data and Optuna
-- (sql/004_create_optuna_database.sql). MLflow and Optuna both track their schema version in an
-- `alembic_version` table, so they cannot share one database. MLflow creates its own tables here on first use (src.mlflow_logging.setup_mlflow).
-- Run once, outside a transaction (PostgreSQL has no CREATE DATABASE IF NOT EXISTS; an existing
-- database only raises "already exists"):  psql -U postgres -f sql/003_create_mlflow_database.sql
CREATE DATABASE mlflow;
