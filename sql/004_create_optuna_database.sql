-- Separate database for Optuna studies (tuning trials, params, heartbeats), on the same PostgreSQL
-- server as the data (`postgres`) and MLflow (`mlflow`). Optuna creates its own tables here on first
-- use (src.training_script.get_optuna_storage), so the data database holds only project tables.
-- Run once, outside a transaction (PostgreSQL has no CREATE DATABASE IF NOT EXISTS; an existing
-- database only raises "already exists"):  psql -U postgres -f sql/004_create_optuna_database.sql
CREATE DATABASE optuna;
