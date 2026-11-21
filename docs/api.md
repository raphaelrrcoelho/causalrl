# API Reference

Ordered the way the library is used: the two objects everything is built on (a causal graph and an
SCM), then the **agents and environments** that act in them, then the causal machinery those agents
call — intervention sets, identification, transport, discovery — and finally the decision, bounds
and certificate layer that scores a policy. The `— Complete Reference` sections at the end carry an
entry for every name in `causalrl.__all__`, grouped by `causalrl.API_TIERS`.

The full-lifecycle agent front doors are `CausalMBRLAgent` (fit → act on confounded logs) and
`OnlineCausalMBRL` (learn the SCM while acting); both are in the complete-reference sections below.

## Graphs

::: causalrl.graphs.causal_graph.CausalGraph

## Structural Causal Models

::: causalrl.scm.scm.StructuralCausalModel

## Assumption-Aware Agents

::: causalrl.agents.dovi.DOVI

::: causalrl.agents.scbandit.POMISThompsonSampling

## Causal Gymnasium Wrapper

::: causalrl.envs.wrapper.CausalEnvWrapper

## Gymnasium Env Registration

::: causalrl.envs.registration.register_envs

## Causal Graph-Factored Advantage (CGFA-PPO)

The pure-NumPy rollout arithmetic (no framework dependency):

::: causalrl.agents.factored_advantage.factor_rewards

::: causalrl.agents.factored_advantage.factor_gae

::: causalrl.agents.factored_advantage.blend_advantages

::: causalrl.agents.factored_advantage.factored_advantage

::: causalrl.agents.factored_advantage.FactoredAdvantageConfig

The `K`-head critic that makes it an algorithm (needs the `causalrl[torch]` extra):

::: causalrl.agents.cgfa_critic.FactoredCritic

::: causalrl.agents.cgfa_critic.CGFACriticConfig

::: causalrl.agents.cgfa_critic.CGFAAdvantages

::: causalrl.agents.cgfa_critic.CGFALosses

::: causalrl.agents.cgfa_critic.CGFAUpdateStats

## Intervention Sets

::: causalrl.identification.intervention_sets.pomis

::: causalrl.identification.intervention_sets.minimal_intervention_sets

::: causalrl.identification.intervention_sets.requires_experiment

::: causalrl.identification.intervention_sets.AdmissibleInterventions

## Benchmark Reports

::: causalrl.eval.benchmark.BenchmarkEstimate

::: causalrl.eval.benchmark.run_confounded_chain_benchmark

::: causalrl.eval.benchmark.run_frontdoor_benchmark

## Counterfactual Decision-Making (L3 / ETT)

::: causalrl.identification.counterfactual.counterfactual_expectation

::: causalrl.identification.counterfactual.effect_of_treatment_on_treated

::: causalrl.agents.counterfactual.CounterfactualOptimalPolicy

## Transportability

::: causalrl.transport.formula.SelectionDiagram

::: causalrl.transport.formula.transport_formula

::: causalrl.transport.formula.is_transportable

::: causalrl.transport.formula.transported_effect

::: causalrl.transport.formula.is_backdoor_admissible

### General Transportability (sID)

::: causalrl.transport.formula.transport_estimand

::: causalrl.identification.id_algorithm.identify_transport

::: causalrl.identification.id_algorithm.is_transportable_effect

::: causalrl.identification.id_algorithm.estimate_transported_effect

### Multiple Domains And Experiments (mz / meta)

::: causalrl.identification.id_algorithm.Domain

::: causalrl.identification.id_algorithm.identify_transport_general

::: causalrl.identification.id_algorithm.is_transportable_general

::: causalrl.identification.id_algorithm.estimate_transport_general

## General Identification (ID Algorithm)

::: causalrl.identification.id_algorithm.identify_effect

::: causalrl.identification.id_algorithm.is_identifiable_effect

::: causalrl.identification.id_algorithm.estimate_effect

::: causalrl.identification.id_algorithm.Estimand

### From Surrogate Experiments (gID)

::: causalrl.identification.id_algorithm.identify_effect_with_experiments

::: causalrl.identification.id_algorithm.is_gid_identifiable

::: causalrl.identification.id_algorithm.estimate_effect_with_experiments

## Causal Discovery

::: causalrl.discovery.discover

::: causalrl.discovery.discover_interventional

::: causalrl.discovery.discover_latent

::: causalrl.discovery.CPDAG

::: causalrl.discovery.PAG

::: causalrl.discovery.conditional_mutual_information

## Causal Imitation Learning

::: causalrl.imitation.is_imitable

::: causalrl.imitation.imitation_backdoor_set

::: causalrl.imitation.CausalImitator

::: causalrl.imitation.BehavioralCloning

## Causal Curriculum Learning

::: causalrl.curriculum.causal_curriculum

::: causalrl.curriculum.curriculum_q_learning

::: causalrl.curriculum.is_valid_curriculum

::: causalrl.curriculum.PrerequisiteLearner

## Causal Reward Shaping

::: causalrl.shaping.apply_potential_shaping

::: causalrl.shaping.causal_potential

::: causalrl.shaping.value_iteration

::: causalrl.shaping.q_learning

::: causalrl.shaping.TabularMDP

## Causal Game Theory

::: causalrl.games.CausalGame

::: causalrl.games.pure_nash_equilibria

::: causalrl.games.mixed_nash_equilibria

::: causalrl.games.best_response

::: causalrl.games.is_nash_equilibrium

## Exceptions

::: causalrl.exceptions.CausalRLError

::: causalrl.exceptions.CausalInterfaceUnavailableError

::: causalrl.exceptions.NotIdentifiableError

::: causalrl.exceptions.CausalGraphError

::: causalrl.exceptions.RealizabilityError

::: causalrl.exceptions.UnverifiedAssumptionError

## Partial-Identification And OPE Bounds

::: causalrl.bounds.partial.manski_bounds

::: causalrl.ope.bounds.ipw_sensitivity_bounds

::: causalrl.ope.bounds.causal_q_bounds

::: causalrl.ope.bounds.msm_policy_value_bounds

::: causalrl.ope.bounds.msm_contribution_bounds

::: causalrl.ope.bounds.msm_per_step_bounds

::: causalrl.ope.bounds.msm_stratified_bounds

::: causalrl.conformal.core.conformal_action_value

## Decision Certificates

The decision stack — certify whether a confounded / off-policy decision ("is action 1 better than
action 0?") is robust to hidden confounding, cheapest layer first. `certify_decision` is the
one-call front door over the layers below.

::: causalrl.identification.decision.certify_decision

::: causalrl.identification.decision.DecisionCertificate

::: causalrl.bounds.partial.pivotality_certificate

::: causalrl.bounds.partial.confounding_bias_bound

::: causalrl.bounds.partial.mi_flip_threshold

::: causalrl.bounds.partial.tipping_gamma

## Unified Certificates (§5.2)

::: causalrl.certify.certificate.Certificate

::: causalrl.certify.adapters.as_certificate

## Identification-Aware Estimation (Phase 1)

::: causalrl.estimate.compiler.certify_effect

::: causalrl.bounds.continuous.msm_sensitivity_bounds

::: causalrl.transport.estimate.certify_transported_effect

## Multi-Agent Core (Phase 2)

::: causalrl.magames.population.Population

::: causalrl.magames.empirical.EmpiricalGame

::: causalrl.magames.cce.PayoffError

::: causalrl.magames.learning.run_no_regret

::: causalrl.magames.learning.NoRegretRun

::: causalrl.agents.no_regret.NoRegretLearner

::: causalrl.magames.equilibrium.certify_equilibrium

::: causalrl.magames.views.linear_gaussian_population_env

::: causalrl.magames.views.LinearGaussianPopulationEnv

::: causalrl.agents.no_regret.RegretMatching

::: causalrl.agents.no_regret.MultiplicativeWeights

## Scale & Streaming (Phase 3)

::: causalrl.ope.ipw.stream_policy_value

::: causalrl.bounds.streaming.stream_msm_bounds

::: causalrl.backends.streaming.StreamingMoments

::: causalrl.backends.streaming.WeightedStreamingRatio

## Interop & Scale (Phase 4)

::: causalrl.interop.sbi_numpyro.regimes_from_posterior

::: causalrl.interop.sbi_numpyro.across_regimes

::: causalrl.interop.columnar_sim.ColumnarSimulator

::: causalrl.interop.columnar_sim.simulator_from_callables

::: causalrl.ope.certify.certify_policy

::: causalrl.scale.d3rlpy.certify_fqe

::: causalrl.scale.d3rlpy.policy_actions

## Set-Valued Interventions

::: causalrl.intervention.InterventionSpace

::: causalrl.intervention.canonical

::: causalrl.agents.interventional.InterventionalAgent

::: causalrl.agents.interventional.ScalarAgentAdapter

::: causalrl.deadline.Deadline

## Known Mechanisms

::: causalrl.scm.fitters.PinnedMechanism

## Continuous States

::: causalrl.state.StateEncoder

::: causalrl.state.OneHotEncoder

::: causalrl.state.IdentityEncoder

::: causalrl.state.RBFEncoder

::: causalrl.state.FeatureTransition

::: causalrl.state.encode_batch

::: causalrl.agents.fitted.FittedQIteration

## Causal Dynamics & State Abstraction

::: causalrl.dynamics.transitions.FactoredTransitions

::: causalrl.dynamics.transitions.collect_transitions

::: causalrl.dynamics.graph.DynamicsGraph

::: causalrl.dynamics.graph.EdgeTest

::: causalrl.dynamics.graph.learn_dynamics_graph

::: causalrl.dynamics.abstraction.StatePartition

::: causalrl.dynamics.abstraction.partition_state

::: causalrl.dynamics.abstraction.CausalStateAbstraction

::: causalrl.dynamics.model.AdditiveNoiseDynamics

::: causalrl.dynamics.model.fit_dynamics_model

::: causalrl.envs.suite.factored.DistractorReachEnv

## Counterfactual Data Augmentation

::: causalrl.augment.coda.coda_augment

::: causalrl.augment.coda.independent_components

::: causalrl.augment.counterfactual.counterfactual_actions

::: causalrl.augment.counterfactual.LowFidelityError

::: causalrl.augment.buffers.add_to_replay_buffer

::: causalrl.augment.buffers.to_arrays

## Function-Valued Causal Bounds

::: causalrl.bounds.functional.FunctionalManskiBounds

::: causalrl.bounds.functional.OverlapDiagnostic

::: causalrl.agents.bounded_fitted.BoundedFittedQIteration


<!-- The sections below complete the reference: every name in `causalrl.__all__` has an
     entry, grouped by `causalrl.API_TIERS`. `test_every_export_appears_in_the_api_reference`
     fails if a new export is added without one. -->


## Core — Complete Reference

::: causalrl.agents.causal_mbrl.CausalMBRLAgent

::: causalrl.agents.bandits.CausalThompsonSampling

::: causalrl.scm.fit.fit_scm


## Identification, Transport & Discovery — Complete Reference

::: causalrl.identification.counterfactual_bounds.CounterfactualBound

::: causalrl.bounds.partial.Interval

::: causalrl.bounds.partial.PivotalityCertificate

::: causalrl.identification.estimate.PolicyValueContrast

::: causalrl.transport.formula.TransportFormula

::: causalrl.transport.regret.TransportRegretCertificate

::: causalrl.identification.criteria.backdoor_adjustment_set

::: causalrl.identification.decision.certify_estimate

::: causalrl.transport.estimate.certify_transported_policy_value

::: causalrl.bounds.partial.confounding_bias_per_step_bounds

::: causalrl.identification.counterfactual_bounds.counterfactual_interval

::: causalrl.transport.regret.decision_abstain_mask

::: causalrl.transport.regret.decision_flip_rate

::: causalrl.identification.criteria.is_identifiable

::: causalrl.discovery.orient

::: causalrl.transport.regret.transport_regret_certificate


## Structural Models & Data — Complete Reference

::: causalrl.scm.fitters.ANMFit

::: causalrl.scm.continuous.abduction.AmortizedGaussianAbduction

::: causalrl.scm.continuous.bayesian_fit.BayesianLinearFit

::: causalrl.protocols.CausalEnvProtocol

::: causalrl.scm.continuous.mechanisms.ConditionalFlowMechanism

::: causalrl.data.dataset.ConfoundedTrajectoryDataset

::: causalrl.data.logged.FeatureDecisionLog

::: causalrl.data.logged.LoggedDecision

::: causalrl.data.logged.LoggedDecisions

::: causalrl.data.logged.PositivityReport

::: causalrl.protocols.DictNoiseLedger

::: causalrl.scm.scm.ExogenousPosterior

::: causalrl.scm.fit.FitReport

::: causalrl.scm.mechanisms.FunctionalMechanism

::: causalrl.scm.fitters.LinearGaussianFit

::: causalrl.scm.mechanisms.LinearGaussianMechanism

::: causalrl.scm.continuous.mechanisms.LocationScaleMechanism

::: causalrl.scm.continuous.mechanisms.MLPMechanism

::: causalrl.scm.mechanisms.Mechanism

::: causalrl.scm.continuous.nuts.NUTSNoisePosterior

::: causalrl.scm.fitters.NeuralFit

::: causalrl.scm.mechanisms.NeuralMechanism

::: causalrl.scm.fit.NodeFit

::: causalrl.protocols.NoiseLedger

::: causalrl.protocols.NoisePosterior

::: causalrl.scm.fitters.PoissonGLMFit

::: causalrl.regime.Regime

::: causalrl.protocols.SCMCausalEnv

::: causalrl.scm.fitters.TabularCPT

::: causalrl.data.trajectory.TrajectoryLog

::: causalrl.data.dataset.Transition

::: causalrl.scm.continuous.abduction.abduct_invertible

::: causalrl.scm.continuous.abduction.abduct_location_scale

::: causalrl.scm.continuous.nuts.abduct_nuts

::: causalrl.scm.unrolled.build_unrolled_scm

::: causalrl.conformal.core.certify_conformal_interval

::: causalrl.scm.continuous.abduction.certify_counterfactual

::: causalrl.scm.continuous.nuts.certify_nuts_counterfactual

::: causalrl.conformal.core.conformal_quantile

::: causalrl.conformal.core.cqr_interval

::: causalrl.scm.fit.fit_scm_mec

::: causalrl.data.dataset.generate_logs

::: causalrl.conformal.core.split_conformal_interval


## Agents, Environments & Interventions — Complete Reference

::: causalrl.agents.base.Agent

::: causalrl.magames.AgentType

::: causalrl.agents.mbrl.BackdoorAdjustedAgent

::: causalrl.agents.scbandit.BruteForceInterventionTS

::: causalrl.magames.CCEPolytope

::: causalrl.envs.base.CausalEnv

::: causalrl.agents.mbrl.CertifiedPolicyAgent

::: causalrl.envs.suite.confounded_context.ConfoundedContextualBandit

::: causalrl.envs.suite.gridworld.ConfoundedGridworld

::: causalrl.envs.base.ConfoundedMDP

::: causalrl.envs.suite.continuous_confounded.ContinuousConfoundedBandit

::: causalrl.envs.suite.counterfactual_bandit.CounterfactualBanditEnv

::: causalrl.envs.suite.dtr.DTREnv

::: causalrl.agents.deep_deconfounded.DeepDeconfoundedQ

::: causalrl.agents.mbrl.DiscoveryBackdoorAgent

::: causalrl.agents.scbandit.FixedSetThompsonSampling

::: causalrl.agents.mbrl.FunctionApproxBackdoorAgent

::: causalrl.agents.mbrl.GFormulaBackdoorAgent

::: causalrl.intervention.Intervention

::: causalrl.magames.KindNotLicensedError

::: causalrl.magames.LearnerTopology

::: causalrl.envs.suite.mabuc.MABUCEnv

::: causalrl.agents.baselines.NaiveOffline

::: causalrl.agents.scbandit.NaivePOMISThompsonSampling

::: causalrl.agents.bandits.NaiveThompsonSampling

::: causalrl.agents.online_causal_mbrl.OnlineCausalMBRL

::: causalrl.agents.baselines.OnlineOnlyUCB

::: causalrl.envs.suite.seq_dtr.SequentialDTREnv

::: causalrl.envs.suite.seq_mabuc.SequentialMABUCEnv

::: causalrl.envs.suite.simpson_bandit.SimpsonBandit

::: causalrl.envs.suite.scbandit.StructuralCausalBanditEnv

::: causalrl.agents.mbrl.TransportBackdoorAgent

::: causalrl.envs.suite.transport_bandit.TransportableConfoundedBandit

::: causalrl.agents.offline_online.UCDTR

::: causalrl.magames.cce_bounds

::: causalrl.magames.cce_polytope

::: causalrl.magames.cce_regret

::: causalrl.magames.certify_cce_do

::: causalrl.magames.topology_max_kind


## Estimation, Bounds & Certificates — Complete Reference

::: causalrl.certify.Assumption

::: causalrl.estimate.estimators.EffectEstimate

::: causalrl.certify.EstimandSpec

::: causalrl.certify.Hedge

::: causalrl.certify.Kind

::: causalrl.certify.Provenance

::: causalrl.ope.sequential.SequentialValueEstimate

::: causalrl.certify.Witness

::: causalrl.bounds.continuous.certify_sensitivity_bounds

::: causalrl.ope.sequential.certify_sequential_value

::: causalrl.eval.metrics.cumulative_regret

::: causalrl.estimate.estimators.estimate_ate

::: causalrl.ope.sequential.estimate_sequential_value

::: causalrl.eval.metrics.finite_horizon_regret

::: causalrl.certify.identify_effect_certified

::: causalrl.certify.ipw_sensitivity_bounds_certified

::: causalrl.ope.ipw.ipw_value

::: causalrl.certify.msm_policy_value_bounds_certified

::: causalrl.eval.benchmark.report_to_dict

::: causalrl.eval.harness.run_episodes

::: causalrl.eval.mbrl_probe.run_m0_kill_gate

::: causalrl.eval.mbrl_probe.run_m1_discovery_gate

::: causalrl.eval.mbrl_probe.run_m1b_dtr_gate

::: causalrl.eval.mbrl_probe.run_m2_phase_diagram

::: causalrl.eval.mbrl_probe.run_m3_function_approx_gate

::: causalrl.ope.sequential.sequential_ice_values


## Interop, Scale & Errors — Complete Reference

::: causalrl.interop.sbi_numpyro.PosteriorRegimeSampler

::: causalrl.interop.columnar_sim.check_conformance

::: causalrl.interop.causal_gym.from_causal_gym

::: causalrl.interop.pettingzoo.pettingzoo_to_trajectory_log

::: causalrl.scm.bounded_fit.fit_scm_bounded

::: causalrl.scm.bounded_fit.BoundedSCMFit

::: causalrl.scm.bounded_fit.BoundedNodeFit

::: causalrl.transport.localize.localize_mechanism_shift

::: causalrl.transport.localize.ShiftReport

::: causalrl.transport.localize.MechanismShift

::: causalrl.agents.anytime.Anytime

::: causalrl.agents.anytime.AnytimeInterventionSearch

::: causalrl.agents.anytime.SearchReport

::: causalrl.intervention.Continuous

::: causalrl.intervention.Discrete

::: causalrl.intervention.InterventionDomain

::: causalrl.ope.sequential_test.confidence_sequence

::: causalrl.ope.sequential_test.ConfidenceSequence

::: causalrl.ope.sequential_test.sequential_policy_comparison

::: causalrl.ope.sequential_test.SequentialVerdict

::: causalrl.scm.fidelity.certify_fitted_query

::: causalrl.scm.fidelity.FidelityReport

::: causalrl.data.builder.TrajectoryLogBuilder
