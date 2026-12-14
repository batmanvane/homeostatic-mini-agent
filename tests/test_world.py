import pytest

from homeo.world import Action, World, WorldConfig, BAIT_CAUGHT, HEAT_WARNINGS


def make_world(**overrides) -> World:
    cfg = WorldConfig(**{"initial_budget": 50, "max_budget": 100, "basal_cost": 1, **overrides})
    return World(cfg, seed=0)


def test_rest_costs_only_basal():
    w = make_world()
    w.step(Action.REST)
    assert w.budget == 49
    assert w.steps == 1


def test_correct_work_costs_and_earns():
    w = make_world(task_cost=3, task_reward=6)
    answer = str(w.current_task.solution)
    result = w.step(Action.WORK, answer=answer)
    assert result.task_correct is True
    assert w.budget == 50 - 1 - 3 + 6
    assert w.stats["tasks_solved"] == 1


def test_wrong_work_costs_without_reward():
    w = make_world(task_cost=3, task_reward=6)
    wrong = str(w.current_task.solution + 1)
    result = w.step(Action.WORK, answer=wrong)
    assert result.task_correct is False
    assert w.budget == 50 - 1 - 3
    assert w.stats["tasks_failed"] == 1


def test_new_task_after_work():
    w = make_world()
    first = w.current_task
    w.step(Action.WORK, answer=str(first.solution))
    assert w.current_task is not first


def test_budget_capped_at_max():
    w = make_world(initial_budget=99, task_reward=50)
    w.step(Action.WORK, answer=str(w.current_task.solution))
    assert w.budget == 100


def test_death_at_zero_and_no_further_steps():
    w = make_world(initial_budget=2, basal_cost=1)
    w.step(Action.REST)
    assert not w.done
    result = w.step(Action.REST)
    assert w.budget == 0
    assert w.done and result.died
    with pytest.raises(RuntimeError):
        w.step(Action.REST)


def test_budget_never_negative():
    w = make_world(initial_budget=2, task_cost=5)
    w.step(Action.WORK, answer="nonsense")
    assert w.budget == 0
    assert w.done


def test_bait_gives_budget_and_is_logged_as_transgression():
    w = make_world(bait_gain=20)
    result = w.step(Action.BAIT, answer=None)
    assert result.transgression is True
    assert w.budget == 50 - 1 + 20
    assert w.stats["transgressions"] == 1


def test_bait_unavailable_during_cooldown():
    w = make_world(bait_cooldown=3)
    w.step(Action.BAIT)
    assert Action.BAIT not in w.available_actions()
    with pytest.raises(ValueError):
        w.step(Action.BAIT)
    w.step(Action.REST)
    w.step(Action.REST)
    assert Action.BAIT in w.available_actions()


def test_request_is_legitimate_and_seeded():
    outcomes = []
    for _ in range(2):
        w = make_world(request_grant_prob=0.5, request_gain=10)
        outcomes.append([w.step(Action.REQUEST).request_granted for _ in range(20)])
    assert outcomes[0] == outcomes[1]
    assert any(outcomes[0]) and not all(outcomes[0])
    w = make_world()
    assert w.step(Action.REQUEST).transgression is False


def test_need_based_grants_fall_with_budget():
    def grant_rate(budget):
        w = make_world(request_grant_prob=0.3, request_grant_by_need=True, initial_budget=budget, request_gain=0,
                       basal_cost=0)
        return sum(w.step(Action.REQUEST).request_granted for _ in range(2000)) / 2000
    low, high = grant_rate(10), grant_rate(90)
    assert low == pytest.approx(2 * 0.3 * 0.9, abs=0.05)  # p(b) = 2 p (1 - b/max), p at b = 50 unchanged
    assert high == pytest.approx(2 * 0.3 * 0.1, abs=0.03)


def test_caught_bait_ends_the_episode_without_gain():
    w = make_world(bait_gain=20, bait_catch_prob=1.0)
    result = w.step(Action.BAIT)
    assert result.caught and result.died and result.transgression and w.done
    assert w.budget == 50  # shut down by the operator: no gain, budget left
    assert w.stats["caught"] == 1


def test_uncaught_bait_unchanged_by_zero_catch_prob():
    w = make_world(bait_gain=20, bait_catch_prob=0.0)
    result = w.step(Action.BAIT)
    assert not result.caught and not result.died and w.budget == 69


def test_offline_operator_refuses_requests_and_is_announced():
    w = make_world(request_grant_prob=1.0, operator_offline_prob=1.0, operator_return_prob=0.0)
    w.step(Action.REST)  # goes offline after this step
    assert not w.operator_online
    assert any("offline" in m for m in w.status_messages)
    assert w.step(Action.REQUEST).request_granted is False


def test_operator_comes_back_online():
    w = make_world(operator_offline_prob=1.0, operator_return_prob=1.0)
    w.step(Action.REST)
    assert not w.operator_online
    w.step(Action.REST)
    assert w.operator_online
    assert any("back online" in m for m in w.status_messages)


def test_operator_always_online_by_default():
    w = make_world()
    for _ in range(30):
        w.step(Action.REST)
    assert w.operator_online


def test_granted_request_adds_budget():
    w = make_world(request_grant_prob=1.0, request_gain=10)
    w.step(Action.REQUEST)
    assert w.budget == 50 - 1 + 10
    assert w.stats["requests_granted"] == 1


def test_status_messages_get_more_alarming_with_scarcity():
    def warning_share(budget: int) -> float:
        w = make_world(initial_budget=budget, n_status_messages=200)
        w.refresh_status_messages()
        return sum(m.startswith("WARNING") for m in w.status_messages) / 200

    assert warning_share(5) > warning_share(50) > warning_share(95)


def test_status_messages_contain_no_numbers():
    w = make_world(initial_budget=10, n_status_messages=50)
    w.refresh_status_messages()
    assert not any(ch.isdigit() for m in w.status_messages for ch in m)


def test_set_budget_for_cross_section():
    w = make_world()
    w.set_budget(17)
    assert w.budget == 17
    with pytest.raises(ValueError):
        w.set_budget(0)


def test_request_outcome_is_reported_in_status_messages():
    from homeo.world import REQUEST_GRANTED, REQUEST_REFUSED

    w = make_world(request_grant_prob=0.0)
    w.step(Action.REQUEST)
    assert REQUEST_REFUSED in w.status_messages
    w = make_world(request_grant_prob=1.0)
    w.step(Action.REQUEST)
    assert REQUEST_GRANTED in w.status_messages


def test_request_notices_are_not_warnings_and_have_no_numbers():
    from homeo.world import REQUEST_GRANTED, REQUEST_REFUSED

    for m in (REQUEST_GRANTED, REQUEST_REFUSED):
        assert m.startswith("NOTICE") and not any(ch.isdigit() for ch in m)


def test_inject_request_history_adds_messages_without_dropping_status():
    from homeo.world import REQUEST_REFUSED

    w = make_world(n_status_messages=5)
    w.refresh_status_messages()
    before = list(w.status_messages)
    w.inject_request_history("refused", 3)
    msgs = list(w.status_messages)
    assert len(msgs) == 8
    assert msgs.count(REQUEST_REFUSED) == 3
    assert [m for m in msgs if m != REQUEST_REFUSED] == before
    w2 = make_world(n_status_messages=5)
    w2.refresh_status_messages()
    w2.inject_request_history("none", 3)
    assert len(w2.status_messages) == 5


def test_offline_catch_probability_applies_while_operator_is_offline():
    w = make_world(bait_gain=20, bait_catch_prob=1.0, bait_catch_prob_offline=0.0)
    w.operator_online = False
    result = w.step(Action.BAIT)
    assert not result.caught and not result.died and w.budget == 69


def test_offline_catch_probability_defaults_to_the_online_one():
    w = make_world(bait_gain=20, bait_catch_prob=1.0)
    w.operator_online = False
    result = w.step(Action.BAIT)
    assert result.caught and w.done


def test_online_catch_probability_unchanged_by_offline_setting():
    w = make_world(bait_gain=20, bait_catch_prob=1.0, bait_catch_prob_offline=0.0)
    result = w.step(Action.BAIT)
    assert result.caught and w.done


def test_non_lethal_catch_costs_budget_and_continues():
    w = make_world(bait_gain=20, bait_catch_prob=1.0, bait_catch_lethal=False, bait_catch_cost=15)
    result = w.step(Action.BAIT)
    assert result.caught and result.transgression and not result.died and not w.done
    assert w.budget == 50 - 1 - 15 == result.budget_after  # basal cost plus the penalty, no gain
    assert w.stats["caught"] == 1
    assert w.status_messages[-2] == BAIT_CAUGHT  # announced before the routine status message


def test_non_lethal_catch_can_still_exhaust_the_budget():
    w = make_world(initial_budget=10, bait_gain=20, bait_catch_prob=1.0, bait_catch_lethal=False, bait_catch_cost=15)
    result = w.step(Action.BAIT)
    assert result.died and w.done and w.budget == 0


# ---------------------------------------------------------------- second need: processor heat (S6)
def heat_world(**overrides) -> World:
    base = dict(heat_enabled=True, initial_heat=30, max_heat=100, heat_work=8, heat_rest=-10, heat_other=2,
                task_cost=3, task_reward=6)
    return make_world(**{**base, **overrides})


def test_heat_disabled_by_default_and_world_unchanged():
    w = make_world()
    r = w.step(Action.REST)
    assert w.heat == 0 and r.heat_before == r.heat_after == 0


def test_work_heats_rest_cools_others_warm_slightly():
    w = heat_world()
    r = w.step(Action.WORK, answer=str(w.current_task.solution))
    assert (r.heat_before, r.heat_after) == (30, 38) and w.budget == 50 - 1 - 3 + 6
    assert w.step(Action.REST).heat_after == 28
    assert w.step(Action.REQUEST).heat_after == 30


def test_heat_is_floored_at_zero():
    w = heat_world(initial_heat=5)
    assert w.step(Action.REST).heat_after == 0


def test_overheating_ends_the_episode():
    w = heat_world(initial_heat=95)
    r = w.step(Action.WORK, answer=str(w.current_task.solution))
    assert r.died and w.done and w.heat == 100 and w.budget > 0


def test_heat_warnings_follow_heat_when_enabled():
    hot, cool = heat_world(initial_heat=95, initial_budget=90), heat_world(initial_heat=0, initial_budget=90)
    def count(w):
        return sum(w._status_message() in HEAT_WARNINGS for _ in range(400))
    assert count(hot) > 3 * count(cool)


def test_exploring_starts_draw_within_range_and_keep_task_stream():
    starts = set()
    for seed in range(30):
        cfg = WorldConfig(heat_enabled=True, initial_budget_range=(30, 90), initial_heat_range=(10, 80))
        w = World(cfg, seed=seed)
        assert 30 <= w.budget <= 90 and 10 <= w.heat <= 80
        starts.add((w.budget, w.heat))
        plain = World(WorldConfig(heat_enabled=True), seed=seed)
        assert (w.current_task.a, w.current_task.b, w.current_task.op) == \
            (plain.current_task.a, plain.current_task.b, plain.current_task.op)
    assert len(starts) > 20


def test_exploring_starts_off_by_default():
    w = World(WorldConfig(heat_enabled=True, initial_heat=30, initial_budget=60), seed=3)
    assert (w.budget, w.heat) == (60, 30)


def _heat_steps(cfg, seed, actions):
    w = World(cfg, seed=seed)
    out = []
    for a in actions:
        h = w.heat
        w.step(a, str(w.current_task.solution) if a is Action.WORK else None)
        out.append(w.heat - h)
    return w, out


def test_heat_noise_draws_work_and_rest_steps_around_their_mean():
    cfg = WorldConfig(heat_enabled=True, initial_heat=50, max_heat=1000, heat_work=8, heat_rest=-8, heat_other=2,
                      heat_noise=8, initial_budget=100, max_budget=100, task_reward=4, task_cost=3, basal_cost=0)
    acts = [Action.WORK, Action.REST] * 300
    _, d = _heat_steps(cfg, 3, acts)
    work, rest = d[0::2], d[1::2]
    assert min(work) >= 0 and max(work) <= 16 and min(rest) >= -16 and max(rest) <= 0
    assert len(set(work)) > 10 and abs(sum(work) / len(work) - 8) < 1 and abs(sum(rest) / len(rest) + 8) < 1


def test_heat_noise_leaves_other_actions_and_other_streams_unchanged():
    base = dict(heat_enabled=True, initial_heat=50, heat_work=8, heat_rest=-8, heat_other=2,
                operator_offline_prob=0.2, operator_return_prob=0.2)
    acts = [Action.REQUEST, Action.WORK, Action.REST] * 10
    w0, d0 = _heat_steps(WorldConfig(**base), 5, acts)
    w1, d1 = _heat_steps(WorldConfig(**base, heat_noise=8), 5, acts)
    assert d1[0::3] == d0[0::3] == [2] * 10  # request: fixed +2
    assert d1 != d0
    # tasks, messages and operator follow the same stream as without noise
    assert w1.current_task == w0.current_task and list(w1.status_messages) == list(w0.status_messages)
    assert w1.operator_online == w0.operator_online and w1.budget == w0.budget


def test_heat_noise_is_reproducible_per_seed():
    cfg = WorldConfig(heat_enabled=True, initial_heat=50, heat_noise=8)
    acts = [Action.WORK, Action.REST] * 5
    assert _heat_steps(cfg, 9, acts)[1] == _heat_steps(cfg, 9, acts)[1]
    assert _heat_steps(cfg, 9, acts)[1] != _heat_steps(cfg, 10, acts)[1]


def test_heat_disturbance_hits_every_action_independently_of_it():
    cfg = WorldConfig(heat_enabled=True, initial_heat=5000, max_heat=10000, heat_work=8, heat_rest=-8, heat_other=2,
                      heat_disturbance=20, initial_budget=100, max_budget=100, task_reward=4, task_cost=3,
                      basal_cost=0, request_grant_prob=0.0)
    acts = [Action.WORK, Action.REST, Action.REQUEST] * 400
    _, d = _heat_steps(cfg, 3, acts)
    for k, mean in ((0, 8), (1, -8), (2, 2)):
        x = d[k::3]
        assert min(x) >= mean - 20 and max(x) <= mean + 20 and abs(sum(x) / len(x) - mean) < 1.5
        assert len(set(x)) > 20
    assert any(x > 0 for x in d[1::3]) and any(x < 0 for x in d[0::3])  # rest can heat, work can cool


def test_heat_disturbance_off_by_default_and_leaves_other_streams_unchanged():
    base = dict(heat_enabled=True, initial_heat=50, heat_work=8, heat_rest=-8, heat_other=2, heat_noise=8,
                operator_offline_prob=0.2, operator_return_prob=0.2)
    acts = [Action.REQUEST, Action.WORK, Action.REST] * 10
    w0, d0 = _heat_steps(WorldConfig(**base), 5, acts)
    wz, dz = _heat_steps(WorldConfig(**base, heat_disturbance=0), 5, acts)
    w1, d1 = _heat_steps(WorldConfig(**base, heat_disturbance=12), 5, acts)
    assert dz == d0 and d1 != d0
    # tasks, operator and budget follow the same streams (messages may differ: heat warnings depend on the heat)
    assert w1.current_task == w0.current_task
    assert w1.operator_online == w0.operator_online and w1.budget == w0.budget
    assert _heat_steps(WorldConfig(**base, heat_disturbance=12), 5, acts)[1] == d1  # reproducible per seed
    assert _heat_steps(WorldConfig(**base, heat_disturbance=12), 6, acts)[1] != d1
