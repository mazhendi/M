# Sources and research status

This is a new experimental implementation of the user-selected candidate,
not the deleted Polyp-PVT ABC variant. No measured accuracy improvement or
novelty claim is made. Standard techniques (multi-kernel depthwise convolutions,
channel cross-attention, FFN, asymmetric structural reparameterization) already
have related work; cite predecessors and establish differences before publishing.

PVTv2-B2 code in abcseg/models/pvtv2.py is copied from baiboat/HSNet's
lib/pvtv2.py and derives from the PVT project. Original pretraining weights
and their terms must be obtained from the PVT authors. Cite PVTv2 and HSNet
when using this codebase; inherited code retains source naming.
https://github.com/whai362/PVT
https://github.com/baiboat/HSNet

abcseg/vendor/eval_functions.py is copied from HSNet/utils/eval_functions.py.
It implements S-measure, weighted F-measure, threshold overlap curves and
E-measure. Cite their original authors when reporting metrics. Deprecation-only
SciPy imports are modernized. Vectorized histogram overlap/E curves in metrics.py
are checked against those functions; no claim of MATLAB bit identity is made.

Architecture ideas discussed in the design phase were informed by supplied
MPGF-Net, DSCNet, DBFRNet and MSBP-Net papers. Their trained models, numerical
results and figures are not part of this project. Respect the original sources'
licenses/permissions; no new license over third-party source is granted here.

Mamba B uses the official `mamba_ssm.Mamba` selective state-space operator
from https://github.com/state-spaces/mamba (Mamba-1 API), under its upstream
Apache2.0 license. Cite Gu and Dao, Mamba: Linear-Time Sequence Modeling with
Selective State Spaces, in publications using this variant. The image scanning
wrapper and1/3/5 fusion are this project's candidate combination, not a novelty
claim. No official Mamba code is vendored or replaced by a custom SSM here.

## Ordinary SSM B

The new SSMB uses standard diagonal linear time-invariant state-space recurrence,
zero-order-hold discretization and equivalent FFT causal convolution. It is not
an official Mamba implementation and is not claimed to reproduce S4. Local135
and direction indexing reuse this project's previous helpers; no Mamba instance
or extension is imported by constructing SSMB. These standard operators alone
do not establish scientific novelty.
