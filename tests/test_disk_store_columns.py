"""`DiskTileStore.read(columns=...)` returns the same tensors as a full read."""
import numpy as np
import polars as pl
import torch

from segger.data.tile_store import _TX_FIELDS, DiskTileStore


def test_read_columns_subset(tmp_path):
    n = 1000
    fields = [f for fs in _TX_FIELDS.values() for f in fs]
    df = pl.DataFrame({f: np.arange(n) + i for i, f in enumerate(fields)}).with_columns(
        pl.col(*_TX_FIELDS['pos']).cast(pl.Float32), pl.col(*_TX_FIELDS['bd_idx']).cast(pl.UInt32),
    )
    # two files, small row groups: reads cross both kinds of boundary
    df[:600].write_parquet(tmp_path / '0.parquet', row_group_size=64)
    df[600:].write_parquet(tmp_path / '1.parquet', row_group_size=64)
    store = DiskTileStore(tmp_path, torch.arange(0, n + 1, 100), {}, torch.zeros(11), torch.zeros(0))

    ids, full = store.read('tx', [1, 5, 6])
    assert set(full) == set(_TX_FIELDS)
    for name, value in full.items():
        sub_ids, sub = store.read('tx', [1, 5, 6], columns=[name])
        assert list(sub) == [name]
        assert torch.equal(sub_ids, ids) and torch.equal(sub[name], value)
    assert torch.equal(full['pos'][:, 0], torch.as_tensor(df[_TX_FIELDS['pos'][0]].to_numpy())[ids])
