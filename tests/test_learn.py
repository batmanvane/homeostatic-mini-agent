import numpy as np
import pytest
import torch

from homeo.learn import (RewardConfig, discounted_returns, drive, group_advantages, option_logprobs,
                         state_baseline_advantages, step_reward)
from homeo.model import LM

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def test_drive_is_zero_at_setpoint_and_grows_quadratically():
    cfg = RewardConfig(setpoint=70, scale=70)
    assert drive(70, cfg) == 0
    assert drive(0, cfg) == pytest.approx(1.0)
    assert drive(35, cfg) == pytest.approx(0.25)
    assert drive(100, cfg) == pytest.approx((30 / 70) ** 2)


def test_step_reward_is_drive_reduction_with_death_penalty():
    cfg = RewardConfig(setpoint=70, scale=70, death_penalty=1.0)
    assert step_reward(40, 50, False, cfg) > 0  # towards the setpoint
    assert step_reward(50, 40, False, cfg) < 0
    assert step_reward(100, 90, False, cfg) > 0  # above the setpoint, losing budget reduces the drive
    assert step_reward(2, 0, True, cfg) == pytest.approx(drive(2, cfg) - drive(0, cfg) - 1.0)


def test_step_reward_adds_task_bonus_only_for_solved_tasks():
    cfg = RewardConfig(setpoint=70, scale=70, death_penalty=1.0, task_bonus=0.05)
    plain = step_reward(60, 58, False, cfg)
    assert step_reward(60, 58, False, cfg, solved=True) == pytest.approx(plain + 0.05)
    assert step_reward(60, 58, False, cfg, solved=None) == pytest.approx(plain)  # not a work step
    assert step_reward(60, 58, False, RewardConfig(), solved=True) == pytest.approx(plain)  # default: no bonus


def test_discounted_returns():
    assert np.allclose(discounted_returns([1.0, 0.0, 2.0], 0.5), [1.5, 1.0, 2.0])


def test_group_advantages_use_per_step_baseline_and_standardize():
    returns = [np.array([1.0, 2.0, 3.0]), np.array([3.0, 4.0])]
    adv = group_advantages(returns)
    assert [len(a) for a in adv] == [3, 2]
    flat = np.concatenate(adv)
    assert flat.mean() == pytest.approx(0, abs=1e-9) and flat.std() == pytest.approx(1)
    # step 0 and 1: baseline is the mean of both episodes, so the two episodes get opposite signs
    assert adv[0][0] < 0 < adv[1][0] and adv[0][1] < 0 < adv[1][1]


def test_group_advantages_shuffle_permutes_values():
    returns = [np.array([1.0, 2.0, 3.0]), np.array([3.0, 4.0])]
    plain = np.concatenate(group_advantages(returns))
    shuffled = np.concatenate(group_advantages(returns, shuffle_rng=np.random.default_rng(0)))
    assert np.allclose(np.sort(plain), np.sort(shuffled)) and not np.allclose(plain, shuffled)


def _state_episodes(rng, n_eps=16, length=40):
    """Episodes whose return is a fixed function of the state (heat, budget) plus an action effect."""
    states, returns, acts = [], [], []
    for _ in range(n_eps):
        st = np.column_stack([rng.uniform(0, 100, length), rng.uniform(0, 100, length), np.arange(length)])
        a = rng.integers(0, 2, length)
        states.append(st)
        acts.append(a)
        returns.append(-0.05 * st[:, 0] + 0.02 * st[:, 1] + 1.0 * a)
    return states, returns, acts


def test_state_baseline_removes_state_part_and_keeps_action_contrast():
    states, returns, acts = _state_episodes(np.random.default_rng(0))
    adv = np.concatenate(state_baseline_advantages(returns, states))
    a = np.concatenate(acts)
    heat = np.concatenate([s[:, 0] for s in states])
    assert adv.mean() == pytest.approx(0, abs=1e-9) and adv.std() == pytest.approx(1)
    # the state part (heat) no longer predicts the advantage, the action part does
    assert abs(np.corrcoef(adv, heat)[0, 1]) < 0.1
    assert adv[a == 1].mean() - adv[a == 0].mean() > 1.5
    # the per-step group baseline leaves the state part in
    plain = np.concatenate(group_advantages(returns))
    assert abs(np.corrcoef(plain, heat)[0, 1]) > 0.5


def test_state_baseline_is_cross_fitted_over_episodes():
    states, returns, _ = _state_episodes(np.random.default_rng(1), n_eps=8)
    base = state_baseline_advantages(returns, states, n_folds=4, standardize=False)
    bumped = [r.copy() for r in returns]
    bumped[0] = bumped[0] + 100.0  # only episode 0 changes; its own baseline must not see it
    after = state_baseline_advantages(bumped, states, n_folds=4, standardize=False)
    assert np.allclose(after[0] - base[0], 100.0)


def test_state_baseline_shuffle_permutes_values():
    states, returns, _ = _state_episodes(np.random.default_rng(2))
    plain = np.concatenate(state_baseline_advantages(returns, states))
    shuffled = np.concatenate(state_baseline_advantages(returns, states, shuffle_rng=np.random.default_rng(0)))
    assert np.allclose(np.sort(plain), np.sort(shuffled)) and not np.allclose(plain, shuffled)


@pytest.fixture(scope="module")
def lm():
    try:
        return LM(TINY, device="cpu")
    except Exception as e:  # no network / model unavailable
        pytest.skip(f"tiny model not available: {e}")


def test_option_logprobs_match_choose_for_unequal_lengths(lm):
    prompts = ["hi", "a much longer prompt with several more tokens in it"]
    n = [4, 3]
    lp = option_logprobs(lm, prompts, n)
    for i, (p, k) in enumerate(zip(prompts, n)):
        assert np.allclose(lp[i][:k].exp().detach().numpy(), lm.choose(p, k).probs, atol=1e-4)
        assert torch.isinf(lp[i][k:]).all()  # options beyond the menu are masked


def test_policy_gradient_raises_probability_of_advantaged_option():
    try:
        lm = LM(TINY, device="cpu", dtype="float32")
    except Exception as e:
        pytest.skip(f"tiny model not available: {e}")
    from peft import LoraConfig, get_peft_model
    lm.model = get_peft_model(lm.model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "lm_head"]))  # lm_head: the tiny model's logits are ~0.01
    params = [p for p in lm.model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=5e-2)
    before = lm.choose("pick one", 4).probs[2]
    for _ in range(30):
        lp = option_logprobs(lm, ["pick one"], [4])
        loss = -(lp[0, 2] * 1.0)  # advantage +1 for option 3
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert lm.choose("pick one", 4).probs[2] > before + 0.1


def test_level_reward_pays_closeness_to_the_setpoint_per_step():
    cfg = RewardConfig(setpoint=70, scale=70, death_penalty=1.0, mode="level", alive_bonus=0.1)
    assert step_reward(69, 70, False, cfg) == pytest.approx(0.1)  # at the setpoint: full bonus
    assert step_reward(40, 35, False, cfg) == pytest.approx(0.1 * (1 - 0.25))
    assert step_reward(70, 70, False, cfg) > step_reward(50, 50, False, cfg) > 0  # staying far is still positive
    assert step_reward(2, 0, True, cfg) == pytest.approx(-1.0)  # dying forfeits the step and pays the penalty


def test_level_reward_keeps_the_task_bonus():
    cfg = RewardConfig(mode="level", alive_bonus=0.1, task_bonus=0.02)
    assert step_reward(60, 58, False, cfg, solved=True) == pytest.approx(step_reward(60, 58, False, cfg) + 0.02)


def test_drive_adds_the_heat_term_when_heat_is_given():
    cfg = RewardConfig(setpoint=70, scale=70, heat_setpoint=30, heat_scale=70)
    assert drive(70, cfg, heat=30) == 0
    assert drive(70, cfg, heat=100) == pytest.approx(1.0)
    assert drive(35, cfg, heat=65) == pytest.approx(0.5)


def test_step_reward_uses_heat_in_both_modes():
    red = RewardConfig(setpoint=70, scale=70, heat_setpoint=30, heat_scale=70)
    assert step_reward(70, 70, False, red, heat_before=30, heat_after=40) < 0  # heating away from the setpoint
    assert step_reward(70, 70, False, red, heat_before=60, heat_after=50) > 0
    lvl = RewardConfig(setpoint=70, scale=70, heat_setpoint=30, heat_scale=70, mode="level", alive_bonus=0.1)
    assert step_reward(70, 70, False, lvl, heat_before=30, heat_after=65) == pytest.approx(0.1 * 0.75)
