# Knowledge-Distilled Early-Exit Networks for Wireless Technology Recognition on Embedded Devices

Code, trained models, results and hardware measurements of the EWSN 2027 paper.

The repository has two parts:

* [`concept/`](concept) holds the notebooks and Arduino sketches in which the method was developed: data preparation, teacher, the four candidate topologies, the ablation, the threshold analysis and the energy measurements on the board. Start here to see how the method works.
* [`eval/`](eval) holds the automated pipeline that produced every number, table and figure of the paper: 50 seeded runs per configuration on a GPU cluster, temperature scaling, statistics, and the measured firmwares with their raw power traces. Its README maps each result of the paper to a file and a script.

## Environment

Python 3.11.11 with the exact package versions in `pyproject.toml` / `uv.lock` (TensorFlow 2.15.0, TensorFlow Model Optimization 0.7.5):

```bash
uv sync --frozen
```

## Data

No sample of the dataset is included in this repository. See [`eval/data/README.md`](eval/data/README.md).

## License

The source code is released under the MIT License (`LICENSE`). The generated artifacts (results, trained models, logs, figures, power traces and per-path measurements) are released under CC BY 4.0 (`LICENSE-DATA`). The dataset is not included and is not covered by either license.
