import json

import numpy as np
import pandas as pd

_CONTAINERS = (dict, list, np.ndarray)


def parse_json(raw) -> tuple[pd.DataFrame, list[str]]:
    """Flatten one level of JSON and encode deeper values as JSON text.

    Returns (df, nested_columns) rather than warning directly — callers
    decide how to surface nested_columns (a Streamlit toast, an MCP tool
    response field, etc.), since this module has no UI of its own.
    """
    if isinstance(raw, list):
        records = raw
    elif isinstance(raw, dict):
        # A list of scalar values belongs to the record, not to a wrapper.
        records = [raw]
        for value in raw.values():
            if not isinstance(value, list) or (not value and len(raw) > 1):
                continue
            if all(isinstance(item, dict) for item in value):
                records = value
                break
    else:
        raise ValueError("Unsupported JSON structure.")

    df = pd.json_normalize(records, max_level=1)
    # json_normalize drops fields containing only empty objects. Keep them
    # as missing columns unless a populated object supplied flattened fields.
    empty_fields = {
        name for row in records if isinstance(row, dict)
        for name, value in row.items() if isinstance(value, dict) and not value
    }
    for name in sorted(empty_fields):
        if name not in df and not any(c.startswith(f"{name}.") for c in df):
            df[name] = None
    return _normalize_nested(df)


def parse_parquet(source) -> tuple[pd.DataFrame, list[str]]:
    return _normalize_nested(pd.read_parquet(source))


def _json_value(value):
    # Arrow list cells can be arrays of arrays, with NaN for missing items.
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return None if pd.isna(value) else value


def _encode_cell(value):
    if not isinstance(value, _CONTAINERS):
        return value
    if len(value) == 0:
        return None
    return json.dumps(_json_value(value), ensure_ascii=False, sort_keys=True, default=str)


def find_nested_columns(df: pd.DataFrame) -> list[str]:
    return [
        name for name, column in df.items()
        if pd.api.types.is_object_dtype(column.dtype)
        and any(isinstance(v, _CONTAINERS) for v in column)
    ]


def _normalize_nested(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Encode only container cells, leaving flat columns and their dtypes alone."""
    nested = find_nested_columns(df)
    for name in nested:
        # Inferring a dtype after replacing [] with None can round large integers.
        df[name] = pd.Series([_encode_cell(v) for v in df[name]], index=df.index, dtype=object)
    return df, nested
