# TODO

## A later executemany set's extra key overrides a Python-side default

In an executemany, a set carrying a key the first set lacked keeps its value for
a column with a Python `default=`; Core uses the default and ignores the key.
Bare and prepared statements alike. Reproduced on sqlite for an INSERT; the code
path is the same on every driver, and an UPDATE's `onupdate=` likely shares it
(unchecked).

```python
t = sa.Table("t", md, sa.Column("id", sa.Integer, primary_key=True),
             sa.Column("name", sa.String), sa.Column("size", sa.Integer, default=7))
await db.execute(sa.insert(t), [{"name": "b"}, {"name": "c", "size": 3}])
# Core:    [("b", 7), ("c", 7)]
# rowform: [("b", 7), ("c", 3)]
```

Cause: the `if key in given: continue` guard in `_fill_defaults`
(`rowform/query.py`). Its docstring explains it with a write compiled without the
caller's keys, which no longer happens since #60. Fix by dropping the guard for
prefetch columns and pinning Core's values per driver.
