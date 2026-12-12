---
date: 2026-12-01
title: "Evaluating Learned Robot Policies and Agents: A Practitioner's Guide"
---
This guide explains how to test a learned robot controller well enough to sign off a requirement. It applies to reinforcement learning, imitation-learned and vision-language-action (VLA) policies, and to large language model (LLM) agents that drive a robot. It covers the protocol, metrics, trial counts, paired comparisons, simulators and world models as proxies, and late-2026 benchmark results.

**When to use this guide.** [Test and Debug Your Robot](/wiki/robotics-project-guide/test-and-debug/) covers the overall test process and [Choose a Simulator](/wiki/robotics-project-guide/choose-a-sim/) covers simulators. Use this page when the component under test is learned and a requirement such as "at least 90% success" is really a statistical claim.
{: .notice--info}

**Scope and last verified: November 30, 2026.** Benchmark figures will date quickly, but the protocol and statistics should not. Results published by the company that ran the evaluation are marked vendor-reported.
{: .notice--info}

## Why Learned Components Are Different

A learned policy that succeeds once from a given start may fail the next time: sampled actions, small pose and lighting changes, sensor noise and timing all shift the outcome. Each trial is a draw from an unknown success rate, so "27 of 30 trials from these start conditions" is a measurement and "it worked in the demo" is not.

Three traps are specific to learned controllers. An evaluation script may take the most likely action while the deployed policy samples, so it tests a different controller. LLM agents decide when they are done and are often wrong, so grade the world's end state, not the agent's report. And results depend on who ran the test and on the harness: the prompt, tools, call budget and time limit around the model.

## Before the First Trial: A Protocol Checklist

A best-practices paper notes that success rates often come with little or no detail on runs, initial conditions, success criteria or statistics [7], so fix these first:

1. **A rubric a stranger could apply.** Grade the end state, for example from photos taken after the robot parks, with a binary score and a catch-all ("Score 0: Anything else.") as in Six Easy Tasks (SET) [8]. Send "unsure" verdicts to a second grader and void any that stay unresolved.
2. **Start conditions.** Draw numbered layouts (poses, distractors, lighting) in random order, ideally a fresh one per trial (per pair when comparing), and log them. Hold some out of development, as RoboDojo does with hidden layouts [4].
3. **A frozen system.** Record checkpoint hash, config, seeds and action-sampling mode. For LLM agents also record model version, reasoning effort, prompt, tools and time limit.
4. **Void rules.** Define interventions and voiding faults. Log every void with its reason, since quiet re-runs bias the result.
5. **Pass rule.** Fix n trials with at most f failures in advance, from the tables below. Stopping when the rate looks good inflates it.
6. **Pairing and blinding.** Run compared policies on the same layouts in random order and grade blind, as one large multitask study's A/B trials did [19].
7. **Analysis plan.** Name the interval, test, primary comparison and significance level before seeing data.

## Metrics Beyond Binary Success

Requirements are written against binary success, which hides where and how a policy fails. Log per trial:

| Metric | What it catches | Notes |
|---|---|---|
| End-to-end success (binary) | Whether the requirement is met | Graded from the end state with a written rubric |
| Subtask progress or partial credit | Where the policy stalls | Report next to binary success, never instead of it |
| Done accuracy (1 minus the false-completion rate) | Wrong claims of success | Share of "done" declarations where the task was complete |
| Give-up rate | Agents that quit instead of retrying | Needs an explicit give-up action |
| Interventions per trial or per hour | Hidden human help | Touches, resets, e-stops |
| Safety events | Collisions, drops, joint-limit hits | Log them even when the trial succeeds |
| Time to success | Success too slow to be useful | Compare with a human operator |
| Latency per decision | Long pauses with the arm idle | Mostly an LLM-agent issue |
| Cost per trial | Agents too expensive to run | Tokens or billed amount |

Partial and binary scores can diverge, as in the RoboDojo paper, where the best real-robot policy, pi0.5 (an openly released VLA), reached 12.8% full-completion success but a partial-credit Score of 22.9 [4].

Include done accuracy in every agent test. On Ember-0 (October 2026), a real-robot benchmark from the evaluation vendor XDOF, a model's "done" was right only 57% of the time across five models (vendor-reported) [22].

For partial credit, time and cost, bootstrap over trials for intervals. Report median and 90th-percentile latency, and success both excluding voids and counting them as failures.

## The Statistics You Need

A success rate is a binomial proportion, and three tools cover most decisions (an interval, a trial count and a paired test). Power, used below, is the chance a test detects a difference that is really there. All assume independent trials, or independent pairs when comparing, so reset fully, interleave policies, clear agent memory, and never count retries or consecutive video frames as separate trials. Check the log for successes clustering by session. Repeated layouts limit the claim to those layouts.

### Report an Interval With Every Rate

Use the Wilson score interval [20], which behaves well at small n and near 0% or 100%, unlike the textbook Wald interval. Two-sided 95% Wilson intervals:

| Trials (n) | Observed 90% | Observed 80% |
|---|---|---|
| 10 | 9/10: 59.6% to 98.2% | 8/10: 49.0% to 94.3% |
| 20 | 18/20: 69.9% to 97.2% | 16/20: 58.4% to 91.9% |
| 30 | 27/30: 74.4% to 96.5% | 24/30: 62.7% to 90.5% |
| 50 | 45/50: 78.6% to 95.7% | 40/50: 67.0% to 88.8% |
| 100 | 90/100: 82.6% to 94.5% | 80/100: 71.1% to 86.7% |

With 20 trials each, Fisher's exact test detects a true 90% versus 70% difference only about one time in four, and 70 rollouts at 90% still span 80.5% to 95.9% by the exact method [24]. Beware statsmodels `proportion_confint`: it defaults to `method="normal"`, the Wald interval [18], which turns 20 of 20 into a zero-width interval at 100% (Wilson: 83.9% to 100%). Pass `method="wilson"` or `method="beta"` (Clopper-Pearson).

To sign off "at least X%", use the one-sided 95% exact lower bound, the lowest true rate the data do not rule out (last lines of the snippet). The trial counts below use it. The two-sided Wilson lower end is stricter, since 29 of 29 gives 88.3%, not 90.2%. In plain Python:

```python
import math

def wilson(k, n, z=1.959964):  # z for a two-sided 95% interval
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half

print(wilson(18, 20))  # about (0.699, 0.972)
# same as statsmodels: proportion_confint(18, 20, method="wilson")
print(math.ceil(math.log(0.05) / math.log(0.90)))  # 29 clean trials for >= 90%
print(0.05 ** (1 / 29))  # 0.902: exact one-sided 95% lower bound for 29 of 29
# general k of n (needs statsmodels): proportion_confint(k, n, alpha=0.10, method="beta")[0]

def p_pass(n, f, p):  # chance of at most f failures in n trials at true rate p
    return sum(math.comb(n, i) * (1 - p) ** i * p ** (n - i) for i in range(f + 1))

print(p_pass(46, 1, 0.95))  # about 0.32; (n, f) backs ">= 90%" if p_pass(n, f, 0.90) <= 0.05
```

### How Many Trials Back "At Least X%"

The shortest design for "at least p" at 95% one-sided confidence allows no failures and uses the smallest n with p to the power n at most 0.05. Allowing failures costs more trials.

| Claimed minimum rate | No failures | At most 1 failure | At most 2 failures |
|---|---|---|---|
| 80% | 14 | 22 | 30 |
| 90% | 29 | 46 | 61 |
| 95% | 59 | 93 | 124 |
| 99% | 299 | 473 | 628 |

So the criterion "at least a 90% success rate" in [Test and Debug Your Robot](/wiki/robotics-project-guide/test-and-debug/) needs 29 straight successes. Read as per-trial rates over randomly drawn scenarios, obstacle avoidance "in 95% of test scenarios" and a failure rate below 1% in [Define your goals and requirements](/wiki/robotics-project-guide/define-your-goals-and-requirements/) need 59 and 299. Any claim covers only the conditions sampled.

A short design passes reliably only if the policy is far better than the claim. Chance of passing an "at least 90%" test:

| Design | True rate 90% | True rate 95% | True rate 97% | True rate 99% |
|---|---|---|---|---|
| 29 trials, no failures | 4.7% | 23% | 41% | 75% |
| 46 trials, at most 1 failure | 4.8% | 32% | 60% | 92% |
| 76 trials, at most 3 failures | 4.7% | 47% | 81% | 99% |

Decide before the first trial, because extending a 29-trial run to 46 after one failure raises the false-acceptance rate at a true 90% to about 7%. If the count is out of reach, as 299 usually is, test the failure-prone subsystem alone, narrow the claimed conditions, or report the bound achieved (59 clean trials support at least 95%).

A worked plan for "at least 90% grasp success": run 76 trials on fresh random layouts, pass with at most 3 failures, and report k of n, the one-sided exact lower bound, voids with reasons, the rate with voids as failures, interventions and, for agents, done accuracy.

### Zero Successes Do Not Prove a Rate of Zero

On SET (November 25, 2026) from Robocurve, a real-robot evaluation company, both coding agents scored 0 of 6 on every task, while a skilled human teleoperator scored 100% (vendor-reported, human trial count not stated) [8]. Robocurve notes that the human practiced and had a bystander's view, unlike the camera-bound agents. With 0 of 6, the exact one-sided 95% upper bound is 1 - 0.05^(1/6), about 39%, so one task cannot show a rate near zero. An agent's 36 trials bound its six-task average at about 8%, even if the tasks differ, but say nothing about any single task.

### Comparing Two Policies

Separating 60% from 80% with an unpaired test (two-sided alpha 0.05, 80% power) takes about 82 trials per policy (normal approximation, or nearer 90 with Fisher's exact test). Pairing can do better, since you run both policies on the same start conditions and analyze the discordant pairs, where one succeeds and the other fails, with McNemar's test [11], in exact form a sign test. If the policies disagree on only 20% of conditions (a 10-to-15-pair pilot estimates this), about 40 pairs give 80% power, and if their outcomes are unrelated, pairing saves nothing (about 90 pairs). With several comparisons against one baseline, name the primary one in advance or apply a Bonferroni or Holm correction. Confirm a best-of-ten checkpoint on fresh trials, since selection inflates its rate.

## Two Worked Examples

Both are measurements from a student capstone project in surgical robotics, one offline on recorded frames and one in simulation. They illustrate the method and are not benchmark or hardware acceptance results.

### A Paired Gate for a Detector Swap

The project replaced its segmentation model and scored both on its deployment gate: a frame is usable if the model yields at least two detections at confidence 0.8 or higher. On the same 342 real, unlabeled frames, the new model passed 309 (90.4%) and the old one 291 (85.1%). The 95% Wilson intervals, 86.8% to 93.0% and 80.9% to 88.5%, overlap, which is often misread as no difference. Overlap is not a test, and an unpaired test (p about 0.04) ignores that the same frames were scored twice. Paired, 18 frames passed only with the new model and none only with the old one, so the exact McNemar test gives a two-sided p of 2 x 0.5^18, about 0.0000076.

Unlabeled frames measure gate passes, not correct detections, since confident false masks also pass, so inspect the 18 gained frames. And frames from one recording are not independent: check that the gains span several clips, or test with one vote per clip.

### The Action-Sampling Trap

A reinforcement learning policy scanned a bone surface with an arm-mounted camera, and a photo counted only if the arm was held still. Evaluated deterministically (always the most likely action), its "hold" output rarely fired, so the arm seldom held still for a photo. With the hold output sampled, as the policy was meant to run, the same checkpoint confirmed on average 51% of the bone surface over 24 simulated episodes. Evaluate in the deployment sampling mode, and log the mode and episode count with every rate.

## Where to Evaluate: Robot, Simulator or World Model

Real trials sign off requirements. Simulators and world models are proxies for ranking and filtering checkpoints before lab time. Simulation matched to real control and visuals (SIMPLER) [9] and the WorldGym video world model [14] both tracked real success, and Google DeepMind checked a Veo-based simulator against more than 1,600 real evaluations of its own policies (vendor-reported) [5]. But WorldArena found that visual quality does not necessarily make a good evaluator [16], and GigaWorld-1, over 324,000 rollouts paired with real runs, found reliability depends mostly on long-horizon, action-faithful consistency [6].

To validate a proxy, run several checkpoints, weak to strong, on both and compute the Spearman rank correlation, which measures how closely two rankings agree. With four checkpoints, even a perfect match gives an exact one-sided p of about 0.04, and with six, a correlation above 0.8 reaches about 0.03. Treat that as a minimum. Pick checkpoints whose real intervals do not overlap, check that the proxy picks the same best one, and never set an acceptance threshold from a proxy, which can rank correctly yet be biased.

## Harness, Measurer and Grader Effects

For LLM agents the harness is part of the system under test. Robocurve reported on November 22, 2026 that GPT-6.2 Astra scored 97% on its RoboDojo-RC Tier 1 suite inside the Codex coding agent but 66% in Robocurve's own open-source Inspect Robots harness, over 120 real attempts each (vendor-reported) [12]. The configurations also had different call and time caps [15], so the gap belongs to the whole harness, including its budget. Anthropic's July 2026 study found the body and control interface mattered as much as the model. A cursor tool lifted every model, one from 6% to 32% on a 10-task simulated manipulation subset (50 trials each, vendor-reported) [2]. Fix and version the harness when comparing models.

The measurer matters too. Robocurve says its adapted RoboDojo tasks are not directly comparable with the original and that its graders knew which model they scored [10]. The original used three double-blind graders [4]. Log who measured and graded each trial, and whether blind.

Automatic graders need validation. SET's LLM grader judges start and end photos, is told not to trust anything the robot claims, and may answer UNSURE [8], though the grader is also one of the models evaluated. Have a person grade a sample blind to the grader's verdict, and count false passes separately. A false-pass rate is measured over real failures, and zero false passes in 30 human-confirmed failures still allows up to about 10% at 95% confidence. A strong policy yields few failures, so oversample them or check every trial the grader passes.

## Audit Your Simulator

A November 2026 teardown of RoboDojo's simulation track [13] found friction fixed at 0.5 for every object, mass set after inertia was computed, five of six arm joints free to turn 573 degrees each way, and 1,699 of 3,500 released demonstrations beyond the real arm's limits. Under one task's shipped check, quitting at once scored 100. The authors studied three tasks in depth, and the critique covers simulation only. An audit adapted from their advice:

1. Query the physics values the engine uses at run time, not asset files.
2. Compare them with the real objects and robot.
3. Re-run with perturbed physics and do not report rankings that flip.
4. Try to pass each check without doing the task: idle, quit, act randomly, hover.
5. Check demonstrations against the real robot's joint, velocity and torque limits.

## An Evaluation Log Schema

Write one row per trial from the test script, not by hand, with failure tags from a fixed list, such as RobotWorld's patterns: lost object state, uncorrected ineffective actions, late recovery and false completion [25].

| Field | Example | Why |
|---|---|---|
| trial_id, session_id, timestamp | 0142, S03, 2026-11-20T14:03 | Ordering, drift and clustering checks |
| checkpoint, config_hash, action_mode | ckpt-31000, 9f2c1a, sampled | Exact system under test |
| harness_version, model, effort | v3, model name, high | LLM agents only |
| task_id, layout_id | pick-cup, L07 | Paired comparisons |
| operator, grader, grader_blind | operator A, LLM v2, yes | Measurer and grader effects |
| outcome, void_reason | success, fail, unsure or void | Voids need a reason |
| subtasks_done, agent_claimed_done | 3 of 5, yes | Partial progress, done accuracy |
| failure_tag, interventions, safety_events | missed grasp, 0, 1 | Failure counts and hazards |
| wall_time_s, mean_latency_s, cost_usd | 212, 5.2, 0.85 | Speed and cost |
| video_path, measured_by | runs/0142.mp4, test lead | Audit trail |

## State of the Field, November 2026

Results are as published, with date and measurer. Later updates are labeled.

| Benchmark (source, date) | Setup | Headline result at publication | Lesson for your test plan |
|---|---|---|---|
| RoboDojo (paper, Jul 2026) [4] | 42 [Isaac Sim](/wiki/simulation/an-introduction-to-isaac-sim/) tasks; 18 real tasks on three arm types, 10 trials each, three double-blind graders, hidden layouts | Paper: best real full-completion success 12.8% (pi0.5, Score 22.9); human teleoperation 100%. The live leaderboard has moved since | Report full completion and partial credit separately; hold out layouts |
| RoboDojo-RC Tier 1 (Robocurve, Sep 2026; 97.3% reported Nov 22-24, 2026) [10], [12], [15] | Six adapted RoboDojo real tasks on I2RT YAM arms (6-DoF research arms); human-graded progress rubrics with partial credit; graders not blinded; 120 attempts per configuration | 97.3% for GPT-6.2 Astra in Codex, 65.7% in Inspect Robots with a 40-call cap (vendor-reported) | Robocurve kept the six tasks where GPT-6 Astra scored highest [10]; do not build an acceptance suite from what a policy already does best. The 32-point harness gap is discussed above |
| Six Easy Tasks, SET (Robocurve, Nov 25, 2026) [8] | 6 household tasks on two YAM arms; binary rubric; 6-minute limit; agent writes its own code for the arm driver; LLM grader that may answer UNSURE | 0/36 each for GPT-6.2 Astra (Codex) and Claude Fable 5.2 (Claude Code); human teleoperation 100%, trial count not stated (vendor-reported) | Copy the rubric and grader prompts; see the zero-successes section for what 0 of 6 can and cannot show; match the human baseline's view and practice |
| Ember-0 (XDOF, Oct 23, 2026) [21], [22] | 16 bimanual tasks on six real YAM stations; LLMs act through tool calls; 30 trials per task; resampling (bootstrap) intervals | Launch post, 5 models: done accuracy 57%; 0 of 143 usable T-shirt trials across all models; 12.5 to 24 s between action chunks, the bursts of arm commands per model decision (vendor-reported) | Log done accuracy and latency; say when differences are not significant |
| RoboARCade (arXiv, Nov 2026) [17] | [MuJoCo](/wiki/simulation/mujoco-robot-modeling/), long-horizon manipulation, 3 embodiments | False success claims on 24% to 39% of attempted subtasks; visual-interface upgrade: +1.5 to 6.8 points for 1.7x to 2.3x the cost | Price every interface change in points and in cost |
| AA-Robotics v0.1 (Artificial Analysis, Oct 14, 2026) [3] | AI benchmarking firm; 8 tabletop tasks; 6-axis arm with 4 cameras; coding agents over an HTTP API; human-graded partial credit | At v0.1 launch: 69.4 (GPT-6 Astra), about 30 minutes and USD 1.93 to 16.36 per task across models (vendor-reported) | Report time and cost; the launch post does not state attempts per task, so no interval can be computed and the ranking is indicative |

RoboDojo-RC's top reported score had reached 97.3% [15], close to the ceiling. SET [8] is a separate, binary-scored suite, so do not compare their scores. A November 2026 meta-analysis of 395,092 trials found LIBERO, SimplerEnv and RoboTwin 2.0 saturated 7 to 21 months after release [23].

### Gaps as of November 2026

- No benchmark covers your task, and a leaderboard rank is not evidence for your requirement.
- Real-time direct control would need about 83 Hz, while non-reasoning model inference ran at about 0.2 to 0.4 Hz (vendor-reported) [2].
- SayDo (November 2026) saw hazardous actions rise from 14% in chat to 47% under closed-loop simulated control [1].
- Many leaderboards print bare point estimates, so copy the Ember-0 leaderboard's note that observed differences "do not establish statistical significance" [21].

## Summary

Fix the protocol first, grade the end state rather than the robot's claim, and run enough independent trials (29 clean runs for at least 90%, 59 for 95%, 299 for 99%, more for a reliable pass). Report Wilson intervals and sign off on the one-sided exact bound. Pair your comparisons and evaluate in the deployment sampling mode. Rank with validated proxies and accept on hardware. Next, rewrite each success criterion as n trials with at most f failures and check its pass probability.

## See Also:
- [Test and Debug Your Robot](/wiki/robotics-project-guide/test-and-debug/): the test process.
- [Define your goals and requirements](/wiki/robotics-project-guide/define-your-goals-and-requirements/): writing success criteria.
- [Choose a Simulator](/wiki/robotics-project-guide/choose-a-sim/): sim-to-real limits.
- [Hardware-in-Loop and Software-in-Loop Testing](/wiki/system-design-development/in-loop-testing/): test tiers.
- [Imitation Learning With a Focus on Humanoids](/wiki/machine-learning/imitation-learning/): training policies.
- [Integrating Ollama LLMs with Franka Arm](/wiki/machine-learning/integrating-ollama-llms-with-franka-arm/): an LLM-agent stack.

## Further Reading
- [RoboArena](https://arxiv.org/abs/2506.18123): ranks policies from double-blind pairwise trials at seven institutions, a pattern for when tasks cannot be standardized.
- [AutoEval](https://arxiv.org/abs/2503.24278): automatic resets and success detection for round-the-clock real-robot evaluation. Validate its detector like any grader.
- [Pantograph LLM robot benchmark](https://pantograph.com/journal/vlm-harness): two LLM agents on eight real tasks, with Wilson intervals and a task-stratified p-value, a template at project scale.
- [C. Paxton on robotics leaderboards](https://itcanthink.substack.com/p/what-do-robotics-leaderboards-tell): a June 2026 essay on how live leaderboards are run and why no policy dominates them all.
- [RoboWorld](https://arxiv.org/abs/2607.01060): not the RobotWorld benchmark above. It is a video world model plus a vision-language scorer, validated against real evaluations by rank correlation.
- [Inspect Robots](https://arxiv.org/abs/2610.06306): an open-source framework for defining and running embodied-agent evaluations as versioned code.

## References
[1] B. Alt, "SayDo: Benchmarking the safety of frontier models from chat to closed-loop robot control," arXiv:2611.30957, Nov. 2026. [Online]. Available: https://arxiv.org/abs/2611.30957

[2] Anthropic Frontier Red Team, "Claude plays robotics," Anthropic, Jul. 9, 2026. [Online]. Available: https://www.anthropic.com/research/claude-plays-robotics

[3] Artificial Analysis, "Welcome to the era of embodied AI: Introducing AA-Robotics v0.1," Artificial Analysis, Oct. 14, 2026. [Online]. Available: https://artificialanalysis.ai/articles/aa-robotics

[4] T. Chen et al., "RoboDojo: A unified sim-and-real benchmark for comprehensive evaluation of generalist robot manipulation policies," arXiv:2607.04434, Jul. 2026. [Online]. Available: https://arxiv.org/abs/2607.04434

[5] Gemini Robotics Team, "Evaluating Gemini Robotics policies in a Veo world simulator," arXiv:2512.10675, Dec. 2025. [Online]. Available: https://arxiv.org/abs/2512.10675

[6] GigaWorld Team, "GigaWorld-1: A roadmap to build world models for robot policy evaluation," arXiv:2607.02642, Jul. 2026. [Online]. Available: https://arxiv.org/abs/2607.02642

[7] H. Kress-Gazit et al., "Robot learning as an empirical science: Best practices for policy evaluation," arXiv:2409.09491, Sep. 2024. [Online]. Available: https://arxiv.org/abs/2409.09491

[8] C. Leet, A. de la Fuente, D. Nguyen, A. Menon, T. K. Chan, and J. Chooi, "Six Easy Tasks," Robocurve, Nov. 25, 2026. [Online]. Available: https://robocurve.org/blog/six-easy-tasks/

[9] X. Li et al., "Evaluating real-world robot manipulation policies in simulation," arXiv:2405.05941, May 2024. [Online]. Available: https://arxiv.org/abs/2405.05941

[10] S. Machcha, A. Menon, S. Zou, T. K. Chan, and J. Chooi, "Opus 5.5 on RoboDojo-RC Tier 1: Higher scores at lower cost," Robocurve, Sep. 23, 2026. [Online]. Available: https://robocurve.org/opus-5-5-robodojo-rc-tier-1/

[11] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," Psychometrika, vol. 12, no. 2, pp. 153-157, 1947.

[12] D. Nguyen, "Why is Astra better on Codex for robotics?," Robocurve, Nov. 22, 2026. [Online]. Available: https://robocurve.org/blog/codex-vs-inspect-robots/

[13] B. Peng, W. Chai, and Z. Li, "What does RoboDojo really simulate?," Nov. 2026. [Online]. Available: https://p-b-p-b.github.io/blog/2026/what-does-robodojo-really-simulate/

[14] J. Quevedo et al., "WorldGym: World model as an environment for policy evaluation," arXiv:2506.00613, May 2025. [Online]. Available: https://arxiv.org/abs/2506.00613

[15] Robocurve, "Real-world evaluations of physical AI" (RoboDojo-RC Tier 1 results table), robocurve.org. Accessed: Nov. 30, 2026. [Online]. Available: https://robocurve.org/

[16] Y. Shang et al., "WorldArena: A unified benchmark for evaluating perception and functional utility of embodied world models," arXiv:2602.08971, Feb. 2026. [Online]. Available: https://arxiv.org/abs/2602.08971

[17] S. Sharma, H. Hu, M. Kamat, S. Sahoo, D. Sadigh, and J. Bohg, "RoboARCade: Benchmarking agentic robot control," arXiv:2611.08209, Nov. 2026. [Online]. Available: https://arxiv.org/abs/2611.08209

[18] statsmodels developers, "statsmodels.stats.proportion.proportion_confint," statsmodels documentation. Accessed: Nov. 30, 2026. [Online]. Available: https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html

[19] TRI LBM Team, "A careful examination of large behavior models for multitask dexterous manipulation," arXiv:2507.05331, Jul. 2025. [Online]. Available: https://arxiv.org/abs/2507.05331

[20] E. B. Wilson, "Probable inference, the law of succession, and statistical inference," J. Amer. Statist. Assoc., vol. 22, no. 158, pp. 209-212, 1927.

[21] XDOF, "Ember-0 robotics leaderboard," XDOF Evaluations. Accessed: Nov. 30, 2026. [Online]. Available: https://benchmarks.xdof.ai/

[22] XDOF Team, "Ember-0: A benchmark for LLMs in the real world," XDOF, Oct. 23, 2026. [Online]. Available: https://www.xdof.ai/blog/evaluating-llms

[23] G. Yang et al., "How much has embodied AI progressed? A meta-analysis on robot manipulation benchmarks vs. VLA, WAM, and LLM agents," arXiv:2611.37509, Nov. 2026. [Online]. Available: https://arxiv.org/abs/2611.37509

[24] J. X. Yang, "How to evaluate general-purpose robot policies for real-world deployment," NVIDIA Technical Blog, Jul. 11, 2026. [Online]. Available: https://developer.nvidia.com/blog/how-to-evaluate-general-purpose-robot-policies-for-real-world-deployment/

[25] Z. Yang et al., "RobotWorld: Benchmarking multimodal agents for robot use across diverse tasks and embodiments," arXiv:2610.10409, Oct. 2026. [Online]. Available: https://arxiv.org/abs/2610.10409
