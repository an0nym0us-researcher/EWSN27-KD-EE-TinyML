# Raw power traces

The six raw Keysight N6705B traces (`<firmware>.csv.gz`, 239 MB in total) are not stored in git. They are published as the release asset `hardware-traces.zip`, which keeps the repository paths, so unzipping it at the repository root puts them in this folder:

```bash
curl -LO https://github.com/an0nym0us-researcher/EWSN27-KD-EE-TinyML/releases/latest/download/hardware-traces.zip
unzip hardware-traces.zip
```

SHA-256 of `hardware-traces.zip`: `7028ba1723acc32eb730f66fbbf8ba2be113d05f5b726476df3475258977d34f`

They are needed only by `hardware/analyze_traces.py`, `hardware/make_fig5.py` and the energy notebooks in `concept/5_energy/`. The values extracted from them are already in `hardware/measurements.json` and `hardware/per_path_measurements.json`.
