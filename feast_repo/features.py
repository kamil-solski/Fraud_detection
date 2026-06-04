from feast import FeatureView, Field
from feast.types import Float64, Int64, String
from datetime import timedelta
from entities import transaction
from data_sources import transaction_source

# Modular approach: separate feature views by domain

transaction_base_features = FeatureView(
    name="transaction_base_features",
    entities=[transaction],
    ttl=timedelta(days=365),
    schema=[
        Field(name="amt_log", dtype=Float64),
        Field(name="unix_time", dtype=Int64),
        Field(name="distance", dtype=Float64),
    ],
    online=True,
    source=transaction_source,
    tags={"team": "fraud_detection", "type": "transaction"},
)

temporal_features = FeatureView(
    name="temporal_features",
    entities=[transaction],
    ttl=timedelta(days=365),
    schema=[
        Field(name="hour", dtype=Int64),
        Field(name="dayofweek", dtype=Int64),
        Field(name="month", dtype=Int64),
        Field(name="is_weekend", dtype=Int64),
    ],
    online=True,
    source=transaction_source,
    tags={"team": "fraud_detection", "type": "temporal"},
)

geo_features = FeatureView(
    name="geo_features",
    entities=[transaction],
    ttl=timedelta(days=365),
    schema=[
        Field(name="lat", dtype=Float64),
        Field(name="long", dtype=Float64),
        Field(name="merch_lat", dtype=Float64),
        Field(name="merch_long", dtype=Float64),
    ],
    online=True,
    source=transaction_source,
    tags={"team": "fraud_detection", "type": "geo"},
)

categorical_encoded_features = FeatureView(
    name="categorical_encoded_features",
    entities=[transaction],
    ttl=timedelta(days=365),
    schema=[
        Field(name="merchant_enc", dtype=Float64),
        Field(name="job_enc", dtype=Float64),
        Field(name="gender_enc", dtype=Int64),
        Field(name="age", dtype=Int64),
    ],
    online=True,
    source=transaction_source,
    tags={"team": "fraud_detection", "type": "categorical"},
)

# WARNING: is_fraud is label and should not be in feature view. It is used for training only.