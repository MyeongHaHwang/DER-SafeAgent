# Third-party notices

The software dependencies, model weights, adapters and original IEEE circuit files are obtained separately. This repository includes synthetic experiment inputs, derived results, measured timings and energy use, and recorded model responses. See the scope note in LICENSE.

## Packages

| Package | Version tested | Licence | Used for |
|---|---|---|---|
| numpy | 2.4.3 | BSD-3-Clause and others (see the package) | arrays, random numbers |
| scipy | 1.17.1 | BSD-3-Clause | exact distributions |
| scikit-learn | 1.8.0 | BSD-3-Clause | keyword vote of the rule reader |
| joblib, threadpoolctl, cloudpickle | 1.6.0, 3.8.0, 3.1.3 | BSD-3-Clause | required by scikit-learn |
| pytest, pluggy, iniconfig | 9.0.3, 1.7.0, 2.3.1 | MIT | tests |
| packaging | 26.4 | Apache-2.0 or BSD-2-Clause | tests |
| Pygments | 2.21.1 | BSD-2-Clause | tests |
| setuptools | 84.2.1 | MIT | fetched by pip to build the package |
| matplotlib (optional) | 3.10.9 | Matplotlib licence (based on the PSF licence) | figures |
| opendssdirect.py with dss-python and dss_python_backend (optional) | 0.9.4, 0.15.7, 0.14.5 | BSD-type licences, see the packages | power flow |

The workflow file uses the GitHub actions `actions/checkout` and `actions/setup-python`.

## Models

| Model | Licence of the publisher | Role |
|---|---|---|
| Qwen2.5-7B-Instruct | Apache-2.0 | control adviser (with an adapter trained by the authors), record reader and offline judge |
| Llama-3.1-8B-Instruct | Llama 3.1 Community License | second model of the original submission |

No model weights and no adapters are included. The data contain recorded answers of Qwen2.5-7B-Instruct and, in `submission/`, proposed actions and numerical outcomes of runs with either model.

## Test feeders

The network model uses names, nominal load and nodes of the IEEE 13-node and 34-node test feeders. The feeder files that OpenDSS distributes are third-party material. They are needed only for `replay powerflow` and are not included.
The first four files below match the study fingerprints. The final two entries identify additional dependencies of the checked replay. The reference tree is available at <https://github.com/dss-extensions/electricdss-tst/tree/3b208397160213cae4a9e2d0a7d1aa3528ce26e1/Version8/Distrib/IEEETestCases>.

| File | SHA-256 |
|---|---|
| `13Bus/IEEE13Nodeckt.dss` | `033ccd4005c6538e9de5b2218e83001802ce14fbc5b6c312896ae8cbc5d4a504` |
| `13Bus/IEEELineCodes.DSS`, `34Bus/IEEELineCodes.DSS` | `40ef533dfcb22738edb1125b1e15e4a1a5d41b2cca4a2f969f5d955c9784daeb` |
| `34Bus/ieee34Mod1.dss` | `648f12f7f611ccf89bce68aea2142f0225ddcba78e81d16bd02e52e3a4b058f8` |
| `IEEELineCodes.DSS` (shared, parent directory) | `71bc16ef9c6084b9e3bab74fbdf967080b79624683465e1483b787ff160f58b3` |
| `13Bus/IEEE13Node_BusXY.csv` | `f8dd1528c72f339ebf41bf1355ed64ef12fbe30864fcc839ed5e5e9dc527846e` |
