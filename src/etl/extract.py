"""Extract raw transaction data from Postgres database."""

import os
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine
from typing import Optional


def get_offline_store_latest_timestamp(parquet_path: Path) -> Optional[str]:
    """
    Return the latest transaction timestamp already in the offline store.

    Used by the incremental extraction path to avoid re-pulling rows that are
    already persisted in Feast.  Returns None when the parquet doesn't exist or
    is empty so the caller falls back to a full extraction.
    """
    if not parquet_path.exists():
        return None
    try:
        df = pd.read_parquet(parquet_path, columns=['trans_date_trans_time'])
        if df.empty:
            return None
        return str(df['trans_date_trans_time'].max())
    except Exception:
        return None


def extract_raw_data(
    connection_string: str = None,
    limit: Optional[int] = None,
    since_timestamp: Optional[str] = None,
) -> pd.DataFrame:
    """
    Extract raw transaction data from Postgres.

    Args:
        connection_string: Database connection string (auto-detects Docker vs local).
        limit: Optional cap on rows returned (most recent transactions).
        since_timestamp: When set, only rows with trans_date_trans_time strictly
            greater than this value are returned.  Pass the result of
            get_offline_store_latest_timestamp() for incremental loads.

    Returns:
        DataFrame containing raw transaction data.
    """
    if connection_string is None:
        if os.getenv('DOCKER_CONTAINER'):
            host = os.getenv('POSTGRES_HOST', 'postgres')
            port = os.getenv('POSTGRES_PORT', '5432')
            connection_string = f"postgresql://frauduser:fraudpass@{host}:{port}/frauddb"
        else:
            connection_string = "postgresql://frauduser:fraudpass@localhost:5434/frauddb"

    engine = create_engine(connection_string)

    where = f"WHERE trans_date_trans_time > '{since_timestamp}'" if since_timestamp else ""
    query = f"SELECT * FROM fraud_data {where} ORDER BY trans_date_trans_time DESC"
    if limit:
        query += f" LIMIT {limit}"

    if since_timestamp:
        print(f"Incremental extraction: rows after {since_timestamp}")
    if limit:
        print(f"Extracting up to {limit:,} most recent transactions...")
    else:
        print("Extracting all matching transactions...")

    df = pd.read_sql(query, engine)
    print(f"[DONE] Extracted {len(df):,} rows from Postgres")
    return df