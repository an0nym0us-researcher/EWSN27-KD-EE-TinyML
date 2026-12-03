# Dataset

This repository does not contain any sample of the dataset. To reproduce the experiments, obtain the data from its source:

* **Protocol classes (C-V2X PC5, ITS-G5, LTE, 5G NR, Wi-Fi):** M. Girmay and A. Shahid, *Dataset: IQ samples of LTE, 5G NR, Wi-Fi, ITS-G5, and C-V2X PC5*, IEEE Dataport, 2023, https://doi.org/10.21227/72qq-z464(https://ieee-dataport.org/documents/dataset-iq-samples-lte-5g-nr-wi-fi-its-g5-and-c-v2x-pc5), licensed under Creative Commons Attribution.
* **White-noise control class:** the noise captures belong to the same measurement campaign but are not part of the IEEE Dataport release. Please contact the dataset authors to obtain them.

`common/data.py` expects two MATLAB files in `$KDEE_DATA/raw/`:

| File | Content |
|---|---|
| `dataset_noise_added.mat` | `X` (samples x 1760: I and Q streams of 880 samples each, 20 Msps) and `X_label` (class index 0-4) |
| `noise.mat` | `noise` (samples x 1760), white-noise captures; 18,500 of them are drawn with `np.random.seed(42)` as class 5 |

The resulting dataset has 111,000 samples, 18,500 per class. The first call caches it as `$KDEE_DATA/cache/X.npy` and `Y.npy`. The split used in the paper (stratified 60/20/20, `random_state=33`) is published as sample indices only (`results/60-20-20/split_indices.npz`) and can be regenerated with `common/check_split.py`.
