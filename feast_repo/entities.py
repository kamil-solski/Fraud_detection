from feast import Entity, ValueType

transaction = Entity(
    name="transaction_id",
    value_type=ValueType.STRING,
    description="Unique transaction identifier",
)

