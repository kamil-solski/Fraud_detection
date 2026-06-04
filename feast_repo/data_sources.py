from feast import FileSource
from datetime import timedelta

transaction_source = FileSource(
    name="transaction_features_source",
    path="feast_repo/data/offline_store/transaction_features.parquet",
    timestamp_field="trans_date_trans_time",
    created_timestamp_column="created_timestamp",
)

