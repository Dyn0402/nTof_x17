"""late.py -- rows >= 12 ms or cosmic, one file per arm -> late_{A,B,C,D}.parquet"""
import pyarrow.dataset as ds, pyarrow.parquet as pq, pyarrow as pa, sys; pa.set_cpu_count(2); pa.set_io_thread_count(2)
for k in ('AC','BD'):
    d=ds.dataset(f'trk_{k}.parquet')
    for a in k:
        w=None
        for b in d.scanner(filter=(ds.field('arm')==a)&((ds.field('t_since_flash_ns')>=12e6)|ds.field('cosmic')),batch_size=200000,batch_readahead=2,fragment_readahead=1).to_batches():
            w=w or pq.ParquetWriter(f'late_{a}.parquet',b.schema)
            if b.num_rows: w.write_table(pa.Table.from_batches([b]))
        w.close(); print(a,pq.read_metadata(f'late_{a}.parquet').num_rows,flush=True)
