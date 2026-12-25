# verl training runtime

This copy of verl and its documentation were modified for MM-OPD from
[verl v0.8.0](https://github.com/verl-project/verl/tree/7aed6b230776f963fa09509c10d9c3a767d1102c).

This package provides distributed training, Hydra configurations, reward
computation, checkpoint save/restore, and model export. Local fixes preserve
multimodal weight names during export, correct mRoPE position tensor layouts,
and support temperature scaling with activation offload. The MM-OPD package
metadata allows NumPy 2.x and pins the optional vLLM backend to 0.19.1.

Follow the [installation guide](../INSTALL.md) to install this copy of verl
alongside the pinned MM-OPD dependencies.

See [LICENSE](LICENSE) and [Notice.txt](Notice.txt) for the Apache 2.0 license
and notices.
