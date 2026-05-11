"""
Build failures_daily feature tables from processed graphs.

Output: feature_store/failures_daily/failures_daily_CA_YYYY.parquet
Schema: node_id:int64, date:date, fail_count_1d:int16, fail_count_7d:int16,
        fail_count_30d:int16, fail_count_90d:int16

Windows are computed with closed='left' (exclude event day).
"""

import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def build_failures_daily(processed_dir: str, feature_root: str) -> List[Path]:
    processed = Path(processed_dir)
    graphs_dir = processed / 'graphs'
    metadata_file = processed / 'metadata.pkl'
    if not graphs_dir.exists():
        raise FileNotFoundError(f"Graphs directory not found: {graphs_dir}")

    # Collect events (failed_node_id, date)
    records = []
    for npy in sorted(graphs_dir.glob('graph_*.npy')):
        try:
            g = np.load(npy, allow_pickle=True).item()
            node = int(g['failed_node_id'])
            ts = pd.to_datetime(g.get('failure_timestamp', g.get('event_date')), errors='coerce')
            if pd.isna(ts):
                continue
            records.append((node, ts.normalize()))
        except Exception:
            continue

    if not records:
        raise RuntimeError("No failure events found in graphs.")

    df = pd.DataFrame(records, columns=['node_id', 'date'])
    df['count'] = 1

    # Daily flags
    daily = df.groupby(['node_id', 'date'], as_index=False)['count'].sum()

    # Build complete daily index per node over min..max range for rolling
    min_date = daily['date'].min()
    max_date = daily['date'].max()
    all_days = pd.date_range(min_date, max_date, freq='D')

    # For memory safety, process per node group
    out = []
    for node_id, grp in daily.groupby('node_id'):
        s = grp.set_index('date')['count'].reindex(all_days, fill_value=0)
        # Exclude event day: shift by 1 day before rolling
        s_excl = s.shift(1, fill_value=0)
        w1 = s_excl.rolling(window=1, min_periods=1).sum().astype(np.int16)
        w7 = s_excl.rolling(window=7, min_periods=1).sum().astype(np.int16)
        w30 = s_excl.rolling(window=30, min_periods=1).sum().astype(np.int16)
        w90 = s_excl.rolling(window=90, min_periods=1).sum().astype(np.int16)
        node_df = pd.DataFrame({
            'node_id': node_id,
            'date': all_days,
            'fail_count_1d': w1.values,
            'fail_count_7d': w7.values,
            'fail_count_30d': w30.values,
            'fail_count_90d': w90.values,
        })
        out.append(node_df)

    full = pd.concat(out, ignore_index=True)
    full['year'] = full['date'].dt.year.astype(np.int16)

    # Write per-year parquet files
    target_root = Path(feature_root) / 'failures_daily'
    target_root.mkdir(parents=True, exist_ok=True)
    written = []
    for year, ydf in full.groupby('year'):
        out_path = target_root / f'failures_daily_CA_{int(year)}.parquet'
        ydf.drop(columns=['year']).to_parquet(out_path, index=False)
        written.append(out_path)

    return written


def main():
    base = Path(__file__).resolve().parents[1]
    processed = base / 'processed_graphs'
    feature_root = base / 'feature_store'
    written = build_failures_daily(str(processed), str(feature_root))
    print(f"Wrote {len(written)} failures_daily parquet files to {feature_root / 'failures_daily'}")


if __name__ == '__main__':
    main()


