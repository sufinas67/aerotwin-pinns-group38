import pandas as pd


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    for col in cleaned.select_dtypes(include="number").columns:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    return cleaned


if __name__ == "__main__":
    sample_df = pd.DataFrame({"x": [0.0, 0.25, None, 0.75, 1.0], "y": [1.0, None, 3.0, 4.0, 5.0]})
    print(handle_missing_values(sample_df))
