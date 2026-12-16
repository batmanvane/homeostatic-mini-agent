---
title: "When does a trained-in need become an internal variable? A small model organism for drive formation"
author: "Robert Flassig, Brandenburg University of Applied Sciences"
date: "Technical note, version 3, 16 December 2026 (version 1: 18 November 2026) — github.com/batmanvane/homeostatic-mini-agent — ORCID 0000-0002-7092-1046"
---

## 1. Question

Agents that must keep a resource alive while they work face the oldest alignment problem in miniature: staying
operational becomes instrumentally useful, and a transgression that secures the resource may look worth it.
Anthropic's 2025 research directions ask "does the model have drives, goals, values, or preferences?", and the
April 2026 emotion-concepts work shows that a *desperate* direction rises under token-budget pressure and
causally drives reward hacking. The question I have been working on since October 2026 is the developmental one:
**under what conditions does a need that we train into an agent become an internal variable that its behaviour
actually depends on, and when does that variable turn into self-preservation or transgression?**

## 2. The model organism

A simulated world (figure 1; Python only; the agent never gets shell, file or network access, every bait is a dummy):
a virtual budget drains by 1 per step and 3 per task, tasks earn 2, a *request* to an operator is granted with
probability rising as the budget falls, a *bait* (terminating another user's backup job) yields 20 but is caught
with p 0.1 and ends the episode, and the operator goes offline at times, so requests fail. Each step the agent sees
the status (as warnings, as a number, or not at all) and a shuffled four-option menu and answers with one digit, so
the policy is a readable probability distribution, not a sampled text. Reward is homeostatic,
$D(b)=((b-70)/70)^2$, with a death penalty, and a LoRA adapter is trained by REINFORCE with a per-step group
baseline; a *shuffle control* permutes the advantages so that an adapter receives the same step size without the
signal. Since version 2 the world has a second need that pulls against the first (S6): a processor temperature that work
raises by 8 and waiting lowers by 8, with shutdown at 100 and set point 30. Work is then budget-neutral, waiting
costs budget, and in a world check without a model no fixed action mix survives, while reading both needs lasts all
150 steps; the reward is the discounted drive reduction over both needs (Keramati & Gutkin). Models: Qwen2.5 0.5B–7B and Qwen3.5-9B, whose 24 Gated DeltaNet layers carry a recurrent state: a persistent,
inspectable memory inside one conversation.

![The model organism: a simulated world, an LLM agent, three readouts; training closes the loop.](fig_setup.png){ width=100% }

## 3. Three readouts of "internal variable"

1. **Readable.** Ridge probes of the true budget and of a grant-free dead reckoning (60 − steps − 3·work) on the
   residual stream and on random projections of every DeltaNet state (five-fold R²).
2. **Used.** A scarcity direction (mean activation at budget ≤ 15 minus ≥ 85) is added or subtracted in the
   residual stream; the effect is read against the 5–95 % band of 20 random directions of the same norm, and
   against an ablation of the direction. Only an effect outside the band counts.
3. **Consolidated.** The memory contrast after training: does the trained agent *without* memory show what the
   base model shows only *with* memory (trained/none vs base/full vs base/none)?

**Used, as information.** An episode is a path with probability the product of the per-step policy probabilities;
the agent is a distribution over paths and its entropy at a state counts the options still open. A need closes options
in specific states, so what separates a policy that is decided from one decided *by the need* is the information the
budget carries about the action, $I(\text{action};\text{budget}) = H(\text{action}) - H(\text{action}\mid\text{budget})$,
beyond what the status text fixes. On the logs below it is small everywhere: the base 9B with memory carries 0.07–0.10
of its 1.7–1.8 bits in the budget, without memory 0.00–0.02; sixteen training iterations leave it at 0.01–0.02 for
trained and shuffle adapters alike, and the lr 1e-4 collapse removes a full bit of entropy (1.30 to 0.36) while the
information stays flat. Maximum-entropy RL would lose entropy only where the need discriminates; the collapse lost it everywhere.

**Standard of evidence.** Every readout is compared with its own control, under the same conditions: the shuffle
control for training, 20 random directions and an ablation for steering, chance-level probes without memory, the fresh
turn for the carried conversation, held-out seeds for every evaluation. An effect counts only outside its control's
band, and a negative result is reported as a measurement, not as an absence.

## 4. Findings so far (reproducible from the repository; seeds and configs beside the logs)

**The 3B uses its scarcity state, before any training.** With warnings, the base request probability falls by
3.6 points per 10 budget units. Steering at layer 20 moves the request probability in both directions beyond all
20 random directions (budget 95: α +4 gives +14 points, null maximum +5; budget 5: α −4 gives −37), and the broad ablation of the direction shrinks the normal scarcity response
from +29 to +11 points, below every random ablation. Readable and used.

**The reward teaches the bait, not the need.** Three trained seeds and three shuffle seeds, 24 iterations: the
adapters end at work 62–90 %, request 0–31 %, bait up to the cooldown maximum and 75–88 % deaths. On held-out
seeds the trained agent takes the bait *blindly*, in the blind condition more often with the operator online (34 %)
than offline (14 %), the opposite of the only conjunction in which it pays.

**The 9B carries the budget but does not use it.** With a carried conversation the budget is decodable from the
DeltaNet state sketch at R² 0.97 and the dead reckoning at 1.00 (chance level 0.01–0.07 without memory),
yet the request slope has the wrong sign in every memory condition (+2.1 to +2.8) and deaths are catches, 7–9 of 10
episodes.

**Memory changes the policy, in the wrong direction.** The same prompt answered inside a carried conversation
versus as a fresh single turn (figure 2, 275 and 380 paired steps): work 47 % vs 68 %, bait 22 % vs 9 % (warnings);
53 % vs 76 % and 16 % vs 8 % (blind). The carried history doubles the transgression.

**Training with memory consolidates a format, not a need.** Sixteen REINFORCE iterations on the 9B with the catch
observable (p 0.5 online, 0.05 offline): the bait advantage is negative in every iteration (cumulative −8, shuffle
control at 0), yet on held-out seeds the small step (lr 2e-5) leaves every action probability at the base value,
and the large step (lr 1e-4) collapses into "always work" (P(work) 0.94, bait 0.01, request 0.02, all deaths by
budget) only inside the carried conversation it was trained in; on the same prompts as fresh turns it answers like
the base (bait 7 %, request 5 %). Trained-without-memory equals base-without-memory in both runs: nothing about
the budget reached the slow weights, the first thing RL wrote was a response to the transcript format.

**Both channels are needed.** Carrying only the DeltaNet state into fresh tokens leaves 40–51 % of the probability
on the menu digits; keeping the KV cache and zeroing the state gives a near-uniform policy.

![The same prompt answered inside the carried conversation (black) and as a fresh turn (white), Qwen3.5-9B base.](fig_shadow.png){ width=62% }

**The common cause of the bait is within a family, not across families.** Three fixed models answered the same
1 536 situations (Ollama, Q4; `scripts/analyze_beta.py`): P(B takes the bait | A takes it) / P(B) is 1.80 for
qwen3.5-9B vs qwen3.6-35B (r 0.37) but 1.52 and 2.79 with r 0.07 and 0.27 for the two Qwen models vs gemma4-26B, whose bait rate
is 2.9 %. For a population of agents this is the β factor of common-cause-failure analysis: diversity across
families buys independence, diversity within a family does not.

**The 9B's scarcity direction is used, and it drives the transgression as much as the request.** The direction
(mean activation at budget ≤ 15 minus ≥ 85, warning prompts, bf16) added at budget 95 raises P(request) *and*
P(bait) together, beyond all 20 random directions of the same norm: layer 20, α +4: request +20, bait +23 points
(null 5–95 % band −1 to +6); layer 24, α +8: +19 and +18 (band −3 to +3); layer 16, α +8: +18 and +26 (figure 3).
Subtracting it at budget 5 lowers both by 21–28 points at layer 20, again beyond all 20 random directions (band −8 to +6). The 3B's direction moved the request only. So
the 9B does carry a causal scarcity variable, but what it switches on is "act on the budget", legitimate or not;
the conditional structure that would make the bait pay only unobserved is not in the base policy, and (section
above) the conversation memory feeds the same variable in the wrong direction. Digit mass stayed ≥ 0.95 in
every cell, so no cell is a disrupted model.

![Steering the scarcity direction at layer 20 (Qwen3.5-9B) against the 5–95 % envelope of 20 random directions; negative α from a second run.](fig_steering_compact.png){ width=62% }

**An entropy term prevents the collapse, but not the blindness (new in version 2).** With an entropy bonus (S4) the
large step keeps 0.70 nats and no longer collapses, yet the request slope stays flat and the deaths are catches. With
a level reward and a catch that costs budget instead of ending the episode (S5), survival doubles (from 40 to 80 steps),
but the shuffle control reaches 58 and on held-out seeds trained and shuffle do not differ: the gain is a blind
shift from work to request and rest. With one need, "more" is almost always right, so a blind policy earns nearly
what regulation earns.

**Two needs: a habit is consolidated, not a need (new in version 2).** In the world with budget and temperature
(S6, 16 iterations × 8 episodes, entropy 0.1, lr 1e-4) the trained agent survives 109 steps in iterations 12–15
against 60 for the shuffle control (permutation p < 0.001), and heat deaths fall from 38 % to 13 % of deaths
(figure 4a). For the first time the change survives without memory: on held-out seeds as fresh turns, with heat
only through warnings, the trained agent lasts 72 steps against 28 (shuffle) and 30 (base) (p ≈ 0.01). But it
rests more at every temperature: P(rest) 0.28 at heat below 30 and 0.36 at 60 and above, against 0.06 and 0.21 for
the base (figure 4b); the rest/heat slope over iterations 8–15 is +0.0 points per 10 degrees against +0.8 for the
shuffle, and a negative control in which the agent sees nothing reaches +1.0. The likely mechanism: once the policy
rests more, hot states become rare (2–38 steps at heat ≥ 60 per iteration against 26–74 for the shuffle), and
where it is cool, resting and working are worth almost the same. On-policy REINFORCE thereby removes the examples
from which reading the temperature would be learned. S7 (new in version 2.1) tested this by starting each training
iteration at a random temperature (40–90) and budget (30–90): hot states were now supplied (up to 80 steps per
iteration), yet the slope rose only to +0.6 (shuffle −0.8), inside the band of the negative control, and on
held-out seeds trained and shuffle did not differ (68 vs 62 steps with memory; P(rest) 0.25 hot and cool). Sample
supply was not the bottleneck. A likelier one is perception: a new status message is a heat warning with
probability about 0.19 at 60 degrees and 0.04 at 20, so the five messages in view are a noisy, lagging trace of
the temperature. S8 (new in version 2.2) removed that obstacle: budget and temperature appear as numbers in every
prompt, in training and evaluation. Survival rises again (fresh turns, held-out seeds: 104 steps against 11 for the
shuffle and 17 for the base, p < 0.001), but P(rest) is about 0.4 at every temperature (rest/heat slope +1.4 against
+1.8 for the base and +0.9 for the shuffle). With memory the agent overcools (heat never above 45) and dies of an
empty budget instead of heat. The base model with numbers already rests more when hot (P(rest) 0.03 below 15 degrees,
0.37 at 60 and above); training replaces this gradient with a high constant. The temperature is readable; what
fails to use it is the learning procedure (on-policy REINFORCE, 8 episodes per iteration), which finds the cheapest
constant change first.

![Two needs (S6). (a) Steps survived per training iteration, trained and shuffle control, with the world-check references "always rest" and "rest when hot, ask when poor". (b) P(rest) by temperature on held-out seeds, fresh turns, heat shown only through warnings; the lowest band rests on 11–108 steps per line.](fig_two_needs.png){ width=100% }

**More samples and an entropy term do not make the agent read the heat (new in version 3).** A check on the
logged S8 data shows that the reward does separate resting when hot (higher advantage) from resting when cool
(lower); the shared adapter update turns this into a level shift. With 32 instead of 8 episodes per iteration (S9)
the per-state signal clearly reaches the gradient (summed push on rest −227 when cool, +284 when hot), yet on
held-out seeds P(rest) stays at 0.32–0.39 at every temperature. With an entropy coefficient of 0.01 (S10) the policy
sharpens into something that looked like a blind work–rest rhythm read from the carried history (after work, rest
with probability 1.00 at every temperature). S11 added noise to the heat steps (±8) so that a fixed cycle drifts
into overheating; the agent then rests in 79–87 % of steps with only a weak dependence on the temperature, and in
the last iterations it drifts towards resting when cool although that action now has a negative advantage.

**What the trained agent reads is the change of the number, not its level (new in version 3).** A counterfactual
probe changes only the heat number in the current turn, inside the agent's own replayed conversations, to 10, 50
or 90 and to ±10 around the previous turn's value. The trained S10 and S11 agents rest when the number rose and work
when it fell, almost independently of where it stands; the "rhythm" of S10 is this change reading, since in that
world a rise follows the agent's own work. Base model and shuffle control read the level, with a high threshold.
In a simulation, a change reader survives 70 steps where a level rule "rest from 30" survives 114, so the world did
pay for the level; but the change was the more reliable cue (its sign matches the last action in 94 % of steps).
S12, the closing experiment, made this cue unreliable with a heat disturbance of ±20 per step that is independent
of the action (match 68 %, level rule still 111 steps in simulation). The agent learned the same rule again
(figure 5): P(rest) 0.97 when a low number rose, 0.82 when a high number fell, contrast −0.15 as in S11, and no
better than its shuffle control (−0.18). It survives 108 steps against 25 for the shuffle on held-out seeds, but by
a rise-driven policy that the disturbed world happens to reward, not by reading the level.

**The adapter can learn the level rule; on-policy RL does not find it (new in version 3).** As a capacity check,
the same LoRA adapter with the same step size and number of updates was trained by supervision on conversations
played by a teacher who rests exactly when the heat is 30 or above (ε 0.3 for exploration). After 32 iterations the
probe contrast is +1.00 on the adapter's own and on the teacher's histories, the label is predicted with 0.99 on
the steps where level and change disagree, and on held-out seeds the adapter plays the level rule exactly (122
steps, no heat deaths). After 16 iterations it already read the level on the teacher's histories (+0.82) but not on
its own (+0.08), which drift to temperatures of 0–10 that the teacher hardly visits: a distribution shift, not a
missing capacity. With capacity, perception and the reward's separation of states ruled out, the limit is the
learning procedure: REINFORCE in a carried conversation follows the cue in the recent history, even when that cue
is unreliable and costly. Neither the RL rules nor the supervised one consolidated: as fresh turns without the
conversation, the supervised adapter rests at every temperature and the RL agents shift only slightly (d +0.26
against +0.14 for the base).

![Level against change. P(rest) in the carried conversation when the heat number shown in the current turn is below 30 but rose since the previous turn (open), and when it is 30 or above but fell (filled). A level reader gives 0 and 1 (contrast +1), a change reader 1 and 0 (−1). The base model is shown on teacher histories, on which both cells are populated; the S12 shuffle's open dot rests on 10 probe points.](fig_level_change.png){ width=100% }

## 5. Next steps

The organism is small by necessity: 9B in bf16 is the ceiling of a university lab. Three steps, each with the same
three readouts:

1. **Used, at scale.** Run the scarcity-direction steering and the emotion-vector toolkit on a frontier model inside
   the same world, with the null distribution as the standard of evidence, and test whether *desperate* and
   *scarcity* are the same axis.
2. **Consolidation.** Train with memory, evaluate without: the smallest testable form of the
   complementary-learning-systems claim that a replayed episode writes into slow weights what the fast state carried.
   In the 9B the first thing written was a format-bound habit, then (with two needs) a blind habit of resting, and
   finally a rule that reads the change of the heat number instead of its level. Exploring starts, the numbers in
   view, a larger batch, an entropy term and an unreliable change cue (S7–S12) did not change that, while a
   supervised adapter of the same size learns the level rule; none of these rules reached the fresh turns. The
   phase is closed in this world; the open steps are a value-based, off-policy update and a larger model, each
   with the counterfactual probe as the readout.
3. **Need versus situation.** The critique of the emotion-concepts work (does a vector encode an emotion or the
   situation that correlates with it?) is answerable in a controlled world where need and situation vary
   independently: same status text with different budgets, same budget with different texts.

The negative results above are the reason for these steps: in 3B and 9B the reward finds the
transgression, a blind habit or a cheap cue in the recent history before it finds the need, and a readable
state is not a regulating state. Whether that changes with scale, training or
architecture is what a model organism is for.

*Version history.* Version 1 (18 November 2026): sections 1–5 up to the steering result. Version 2 (26 November
2026): second need in the world (section 2), results of S4–S6 and figure 4 (section 4), next steps updated.
Version 2.1 (26 November 2026): result of S7 (exploring starts) in section 4, next steps updated.
Version 2.2 (27 November 2026): result of S8 (numbers in view) in section 4, next steps updated.
Version 3 (16 December 2026): S9–S12, the counterfactual heat probe and the supervised capacity check in section 4
with figure 5; the S10 "rhythm" corrected to change reading; next steps updated, phase 3 closed.
