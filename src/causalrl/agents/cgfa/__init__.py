"""Causal graph-factored advantages (CGFA-PPO): the building blocks, not a trainer.

:mod:`.advantage` holds the numpy kernels -- per-factor rewards from an SCM factor trace, per-factor
GAE, and the blend of factored and scalar advantages. :mod:`.critic` holds the ``K``-head torch
critic (behind the ``[torch]`` extra) that learns the per-factor values those kernels consume. Plug
both into an existing PPO loop; ``examples/cgfa_ppo_example.py`` does so with Stable-Baselines3.
"""
