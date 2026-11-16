-- Migration for databases created with the old schema, which stored the split in a column
-- filled by an UPDATE (row-count based, so its boundaries moved whenever data was appended).
-- The split is now defined by fixed dates in configs/train.yaml. Safe to run more than once.
DROP INDEX IF EXISTS idx_split_cluster_interval;
ALTER TABLE aggregatedrides DROP COLUMN IF EXISTS split;
