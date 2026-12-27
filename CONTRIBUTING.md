# Contributing

Bug reports and pull requests are welcome.

```bash
pip install -e ".[dev]"
make lint
make test
```

The tests run without AirSim, because the client is replaced by a mock (`tests/conftest.py`). Please add a test for each bug fix.

Files in `results/` are the logged data behind the paper. Do not edit them. If a change to `paper/` alters a printed number, `tests/test_paper_results.py` will fail.
