import pandas as pd
import numpy as np

def fill_missing(df):
    """
    Fill missing values intelligently:
    - Numeric columns: fill with median
    - Categorical columns: fill with mode
    """
    df_clean = df.copy()
    
    for col in df_clean.columns:
        if df_clean[col].isnull().sum() > 0:
            if df_clean[col].dtype in ['float64', 'int64']:
                # Fill numeric with median
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
            else:
                # Fill categorical with mode
                mode_val = df_clean[col].mode()
                if len(mode_val) > 0:
                    df_clean[col].fillna(mode_val[0], inplace=True)
    
    return df_clean

def drop_high_null_columns(df, threshold=0.5):
    """
    Drop columns where null percentage exceeds threshold
    """
    null_pct = df.isnull().sum() / len(df)
    cols_to_keep = null_pct[null_pct <= threshold].index
    return df[cols_to_keep]

def remove_duplicates(df):
    """Remove duplicate rows"""
    return df.drop_duplicates()

def detect_outliers(df, col):
    """Detect outliers using IQR method"""
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    return len(outliers), lower_bound, upper_bound


def run_cleaning(df, keep_columns=None):
    """Run a simple cleaning pipeline and return cleaned df and a report dict.
    keep_columns: list of column names that must be preserved (not dropped), if present.
    """
    original_shape = df.shape
    original_missing_total = int(df.isnull().sum().sum())
    original_dupes = int(df.duplicated().sum())

    # Missing per column before
    missing_before = df.isnull().sum().astype(int).to_dict()

    # Drop columns with > 80% missing (but preserve keep_columns)
    df_step = drop_high_null_columns(df, threshold=0.8)
    if keep_columns:
        to_restore = [c for c in (keep_columns or []) if c in df.columns and c not in df_step.columns]
        if to_restore:
            df_step = pd.concat([df_step, df[to_restore]], axis=1)
    dropped_columns = [c for c in df.columns if c not in df_step.columns]

    # Remove duplicates (always)
    df_step2 = remove_duplicates(df_step)
    removed_dupes = int(df_step.shape[0] - df_step2.shape[0])

    # Fill remaining missing values
    df_clean = fill_missing(df_step2)

    # After stats
    cleaned_shape = df_clean.shape
    cleaned_missing_total = int(df_clean.isnull().sum().sum())
    missing_after = df_clean.isnull().sum().astype(int).to_dict()

    report = {
        'original_shape': f"{original_shape[0]} rows, {original_shape[1]} cols",
        'cleaned_shape': f"{cleaned_shape[0]} rows, {cleaned_shape[1]} cols",
        'missing_before_total': original_missing_total,
        'missing_after_total': cleaned_missing_total,
        'duplicates_before': original_dupes,
        'duplicates_removed': removed_dupes,
        'dropped_columns': dropped_columns,
        'missing_before_by_column': missing_before,
        'missing_after_by_column': missing_after,
    }

    # Simple interpretation
    interpretation_lines = []
    if dropped_columns:
        interpretation_lines.append(f"• Dropped {len(dropped_columns)} columns with high missingness")
    if removed_dupes > 0:
        interpretation_lines.append(f"• Removed {removed_dupes} duplicate rows")
    if original_missing_total > 0 and cleaned_missing_total == 0:
        interpretation_lines.append("• Filled all missing values across remaining columns")
    elif original_missing_total > cleaned_missing_total:
        interpretation_lines.append("• Reduced missing values significantly with median/mode imputation")
    else:
        interpretation_lines.append("• No missing values detected; dataset was already complete")

    report['interpretation'] = "<br>".join(interpretation_lines)

    return df_clean, report