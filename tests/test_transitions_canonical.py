"""FactoredTransitions as the library's one columnar transition type, and its conversions."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from causalrl.data.dataset import generate_logs
from causalrl.data.rollout import iter_steps
from causalrl.data.trajectory import TrajectoryLog
from causalrl.data.transitions import FactoredTransitions, collect_transitions
from causalrl.envs.suite.factored import DistractorReachEnv
from causalrl.envs.suite.seq_dtr import SequentialDTREnv
from causalrl.state import IdentityEncoder, unpack_transitions


def _small(discrete: bool = True) -> FactoredTransitions:
    rng = np.random.default_rng(0)
    n = 7
    actions = rng.integers(0, 3, size=n) if discrete else rng.normal(size=(n, 2))
    return FactoredTransitions(
        states=rng.normal(size=(n, 2)),
        actions=actions,
        rewards=rng.normal(size=n),
        next_states=rng.normal(size=(n, 2)),
        dones=np.array([0, 0, 1, 0, 0, 0, 1], dtype=bool),
        truncated=np.array([0, 0, 0, 0, 1, 0, 0], dtype=bool),
        state_names=("x", "v"),
        n_actions=3 if discrete else None,
    )


def _same(a: FactoredTransitions, b: FactoredTransitions) -> None:
    for field in ("states", "actions", "rewards", "next_states", "dones", "truncated"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)
    np.testing.assert_array_equal(a.episode_ids, b.episode_ids)
    assert (a.state_names, a.action_names, a.n_actions) == (
        b.state_names,
        b.action_names,
        b.n_actions,
    )


def test_episode_ids_start_a_new_episode_after_every_terminal_or_truncated_row() -> None:
    data = _small()
    assert data.episode_ids.tolist() == [0, 0, 0, 1, 1, 2, 2]
    # A truncated row is an episode boundary but not terminal: its successor keeps its value.
    assert data.not_done.tolist() == [1, 1, 0, 1, 1, 1, 0]


def test_concat_numbers_the_second_log_after_the_first() -> None:
    data = _small()
    joined = data.concat(data)
    assert joined.episode_ids.tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5]
    _same(joined.subset(np.arange(7)), data)


@pytest.mark.parametrize("discrete", [True, False])
def test_trajectory_log_round_trip_is_exact(discrete: bool) -> None:
    data = _small(discrete)
    log = TrajectoryLog.from_transitions(data)
    _same(log.to_transitions(), data)


def test_tabular_dataset_round_trip_is_exact() -> None:
    dataset = generate_logs(SequentialDTREnv(seed=0), n_episodes=20, seed=0)
    data = FactoredTransitions.from_dataset(dataset)
    back = data.to_dataset(n_states=dataset.n_states)
    assert back.transitions == dataset.transitions
    assert (back.n_states, back.n_actions) == (dataset.n_states, dataset.n_actions)


def test_feature_transition_round_trip_and_unpack_returns_the_canonical_type() -> None:
    data = _small()
    features = data.to_feature_transitions()
    again = FactoredTransitions.from_feature_transitions(
        features, n_actions=3, state_names=("x", "v")
    )
    for field in ("states", "actions", "rewards", "next_states", "dones"):
        np.testing.assert_array_equal(getattr(again, field), getattr(data, field))
    batch = unpack_transitions(features, encoder=IdentityEncoder(["x", "v"]), n_actions=3)
    assert isinstance(batch, FactoredTransitions)
    np.testing.assert_array_equal(batch.not_done, (~data.dones).astype(float))


def test_transition_batch_is_deprecated() -> None:
    import causalrl.state as state

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert state.TransitionBatch._fields[-1] == "not_done"
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


def test_collect_transitions_keeps_truncation_apart_from_termination() -> None:
    env = DistractorReachEnv(horizon=5, seed=0)
    data = collect_transitions(env, 23, seed=0)
    assert not data.dones.any()  # this env never terminates on its own
    assert data.truncated.tolist() == [(i + 1) % 5 == 0 for i in range(23)]
    assert data.episode_ids.tolist() == [i // 5 for i in range(23)]


def test_iter_steps_honours_exactly_one_budget() -> None:
    env = SequentialDTREnv(horizon=2, seed=0)
    steps = list(iter_steps(env, lambda obs: 0, n_episodes=3, seed=0))
    assert len(steps) == 6 and sum(s.terminated for s in steps) == 3
    assert len(list(iter_steps(env, lambda obs: 0, n_steps=5, seed=0))) == 5
    with pytest.raises(ValueError, match="exactly one"):
        next(iter_steps(env, lambda obs: 0, seed=0))
