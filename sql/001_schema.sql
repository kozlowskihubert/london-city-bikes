-- Aggregated rides per cluster and 30-minute interval, with features.
-- Filled by src.dataset_preprocessing.aggregate_dataset_pipeline(..., should_load_to_postgres=True)
-- Train/val/test are not stored here: they are fixed date ranges in configs/train.yaml (data.*_period).
CREATE TABLE IF NOT EXISTS aggregatedrides (
    cluster        DOUBLE PRECISION NOT NULL,
    interval       TIMESTAMP        NOT NULL,
    starts         DOUBLE PRECISION,
    ends           DOUBLE PRECISION,
    day_of_week    DOUBLE PRECISION,
    hour_of_day    DOUBLE PRECISION,
    month          DOUBLE PRECISION,
    day_of_year    DOUBLE PRECISION,
    is_peak        DOUBLE PRECISION,
    temperature    DOUBLE PRECISION,
    precipitation  DOUBLE PRECISION,
    rain           DOUBLE PRECISION,
    wind_speed     DOUBLE PRECISION,
    holiday        DOUBLE PRECISION,
    PRIMARY KEY (interval, cluster)
);

-- Serves period queries ordered by cluster, interval (src.database.load_data_from_postgres)
CREATE INDEX IF NOT EXISTS idx_cluster_interval ON aggregatedrides (cluster, interval DESC);
