# Third-party provenance

## ASAP

Official source: https://github.com/yunshengtian/ASAP

Pinned commit: 3727e716b57e0b508c4e9ecd9fefa6953e8f72da

Included as a Git submodule at external/ASAP. Its upstream LICENSE and notices apply; preserve those notices. CAD datasets and GNN model weights are not bundled here and must be obtained under their original distribution terms. RedMax/build dependencies remain in the upstream dependency structure.

Paper: Tian et al., ASAP: Automated Sequence Planning for Complex Robotic Assembly with Physical Feasibility, ICRA 2024. https://arxiv.org/abs/2309.16909

## Runtime packages

The Windows desktop launcher uses Python and Tk. The WSL worker uses the pinned ASAP/RedMax environment. The image encoder and STEP reader use the assets described in [the current runtime guide](docs/ASTRA_CASES_V1.md). Each dependency retains its own license.

No new license grant for the author's project code is inferred from making the repository public. A project-wide license can be added by the repository owner later.
