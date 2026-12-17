# Developer notes

Design documents, implementation plans, progress logs and audits kept with the code they describe.
They are **not** part of the published documentation site (`mkdocs.yml` excludes `docs/dev/`) and
are not shipped in the source distribution. They record *why* the library looks the way it does;
for *what* it does, read the user documentation one directory up.

| Directory | What it holds |
| --- | --- |
| `architecture-map.md` | The Phase-0 audit reconciling the layout with the 2.0 engineering plan |
| `causal_mbrl_agent/` | Design and progress log of `CausalMBRLAgent` (results: `docs/results/`) |
| `learned_scm/` | Design, plan and progress of `fit_scm` (learning the SCM from logs) |
| `online_causal_mbrl/` | Design and plan of `OnlineCausalMBRL` (learning the SCM while acting) |
| `rl_recentering/` | The 3.0 plan that recentred the library on reinforcement learning |
| `equilibrium_counterfactuals/` | Proposal, theory and adversarial review for the `magames` work (the paper and its frozen code artifact are kept outside the repo) |
