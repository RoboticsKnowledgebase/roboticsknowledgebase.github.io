---
date: 2026-12-08
title: Agentic Task Planning and Execution
---
Delivery robots have been the subject of hype ever since GPT-3 came out and took the world by storm. Yet three years later, we still hadn’t seen a robot take on the role of a delivery person by walking into a shopping mall, picking up a food order, and delivering it to your apartment door. What is holding back the deployment of these robots? Long-horizon tasks have long been a major bottleneck for deploying robots in the real world because robotic systems need to handle whatever situations and emergencies they encounter. Manually accounting for every possible case with traditional state machines and behavior trees is impractical, but as AI agents have advanced, researchers have begun proposing pipelines that bring powerful multimodal coding agents such as Claude and ChatGPT into the loop. That is the core idea of agentic planning in 2026: the AI agent acts as the robot’s brain in the physical world, understanding the skills at its disposal, planning and executing tasks, and generating integration code along the way.

## Code-as-Policy

A robot policy can take the form of a program that uses observations to decide which actions to take. In code-as-policy approaches, a language model generates this program by combining calls to the robot’s existing perception, planning, and control interfaces ([Code as Policies](https://arxiv.org/abs/2209.07753), [ProgPrompt](https://ieeexplore.ieee.org/document/10161317/), [RoboCodeX](https://proceedings.mlr.press/v235/mu24a.html)). Related approaches use language models to select feasible skills or specify spatial objectives for a motion planner ([SayCan](https://arxiv.org/abs/2204.01691), [VoxPoser](https://proceedings.mlr.press/v229/huang23b.html)). Expressing a policy as code makes its logic available for inspection and modification, and feedback from one execution can guide revisions before the next attempt ([CaP-X](https://arxiv.org/abs/2603.22435)).

Figure 1 illustrates this idea with a block-stacking task from [Code as Policies](https://arxiv.org/abs/2209.07753). The system exposes tested perception and control functions, such as `detect_objects` and `pick_place`, as callable skills. Registering these skills tells the model what the robot can do and how to call each function. Given a natural-language instruction, the model generates policy code that calls these functions to carry out the task. For a new instruction, it can reuse the same skills and generate new top-level code with different control flow.

![Code as Policies Figure 1 — Language model programs](/assets/images/planning/agentic-code-as-policies.png)

*Figure 1. A language model composes perception and control operations into an executable policy.* [Liang et al., Code as Policies, Fig. 1](https://arxiv.org/html/2209.07753#S1.F1)

Skill registration is a core step in the code-as-policy paradigm, though its implementation may vary from paper to paper. [SayCan](https://arxiv.org/abs/2204.01691) uses stepwise skill selection based on task relevance and feasibility. Each skill has an executable policy, a short description, and a learned value function. At each step, SayCan multiplies the language model’s relevance score for each skill description by the value function’s estimate of the skill’s chance of success in the current state. It executes the highest-scoring skill and repeats the selection process in the resulting state. Code-generating approaches expose capabilities as callable functions. [Code as Policies](https://arxiv.org/abs/2209.07753) gives the model API hints and instruction-to-code examples that show how to combine perception and control calls, such as passing an object’s detected position to a pick-and-place routine. What to include in the registry is also open to debate. Some papers include examples of function calls in the registry, while others may expose only function signatures and docstrings.

Beyond deciding what to include in the registry, another important design decision is how to prompt the code-generating agent. You might explicitly ask the agent to check preconditions and include recovery motions in the plan ([ProgPrompt](https://ieeexplore.ieee.org/document/10161317/)), or ask it to reason further about the visual inputs, for example, by inferring the grasp position and sliding axis ([RoboCodeX](https://proceedings.mlr.press/v235/mu24a.html)).

## Learn from Failure

A failed robot action can trigger replanning ([Inner Monologue](https://proceedings.mlr.press/v205/huang23c.html), [REFLECT](https://proceedings.mlr.press/v229/liu23g.html)), provide training data for a control policy ([HIL-SERL](https://arxiv.org/html/2410.21845#S3.SS4)), or prompt a repair to generated policy code ([ASPIRE](https://arxiv.org/html/2607.00272v2#S2)). Replanning uses execution outcomes or evidence about the cause of failure to decide how to finish the current task with the skills already available. Policy learning uses trial data and human corrections to change which actions the controller chooses in similar states on future runs. Program repair uses evidence from individual calls to identify where the code needs to change, then reruns the revised program to test the fix. Validated repairs can also guide code generation for future tasks. Choose what to record and how to represent it based on how the system will use the failure data.

![ASPIRE Figure 2 — Trace-guided debugging](/assets/images/planning/agentic-aspire-trace-debugging.png)

*Figure 2. Camera views and operation-level logs help the agent diagnose a failed approach and validate a repair.* [Lu et al., ASPIRE, Fig. 2](https://arxiv.org/html/2607.00272v2#S2.F2)

[Inner Monologue](https://proceedings.mlr.press/v205/huang23c.html) and [REFLECT](https://proceedings.mlr.press/v229/liu23g.html) use language feedback for **replanning**. Let’s imagine your robot is about to press a floor button and ride the elevator. To decide what to do next, the robot can turn the latest skill result and camera frames from before and after the press into a short text update for the planner. For example, “The floor button was visible and within reach. The fingertip hit the rim, and the indicator stayed dark.” That update supports re-estimating the button center and retrying the press from the same stance. If the camera instead shows that the button is out of view, the next action is to reposition and reacquire it. After the retry, the indicator state tells the planner whether to continue the task.

For **policy learning** ([HIL-SERL](https://arxiv.org/html/2410.21845#S3.SS4)), the same attempt becomes a sequence of training samples. Store each step in a replay buffer as a transition containing the observation before the action, the control action, the resulting observation, and the reward. For the button press, the observations could include a camera crop and the fingertip pose, and a successful press could earn a reward when the indicator lights up. If a human takes over and steers the fingertip toward the center, the executed correction becomes another training sample that can change how the controller acts in similar situations.

For **program repair** ([ASPIRE](https://arxiv.org/html/2607.00272v2#S2.SS1)), record a structured trace with one entry per call. Each entry links the operation name, arguments, and returned result to relevant camera keyframes from before and after the call. For the same button press, compare the detected button center with the target passed to the press routine and the image of where the fingertip landed. If detection was correct but the commanded target was shifted toward the rim, the agent can revise how the program computes the press target and rerun the sequence to verify the fix.

## Implementation Details

If you made it through the literature review thinking, “My LLM could’ve summarized those papers,” fair enough. Here’s the good stuff a [previous capstone team](https://mrsdprojects.ri.cmu.edu/2026teama/) actually got working on a robot - something worth your attention (before it gets too outdated…)!

- **Split the system into a planner, an executor, and a recorder.** The planner turns a task into a behavior tree. The executor runs the tree and calls robot skills. The recorder saves the execution trace, agent decisions, and sensor evidence so the team can review what happened.

- **Register each skill with a YAML contract.** Add one `.yaml` file per skill to the registry’s contracts directory. Each skill’s YAML contract declares its `kind`, such as an `action` that performs an operation or a `condition` that checks the robot’s state, along with any typed inputs and outputs, preconditions, robot resources the skill needs (such as control of the mobile base or arm), and timeouts. The contract also tells the executor how to call the skill. In the excerpt below, the `navigate_to` skill publishes its `goal` as a `PoseStamped` message on the ROS 2 topic `/route_goal`.

```yaml
name: navigate_to
kind: action
interface:
  transport: topic
  name: /route_goal
  ros_type: geometry_msgs/msg/PoseStamped
inputs:
- name: goal
  type: pose
  field: .
resources:
- base
timeout_s: 120
```

- **Generate a behavior tree.** The planner takes the task, named map locations, and the skill contracts registered for the current run. It selects and arranges skills to accomplish the task. A validator checks skill names, required inputs, and declared resource conflicts between parallel branches, then sends any errors back to the planner for a limited number of revisions. The final output is a validated BehaviorTree.CPP v4 XML tree that uses blackboard references such as `{goal}` to pass values between nodes.

- **Keep execution onboard and delegate specific decisions.** The executor runs the tree. Connect the external agent through a client that can access the robot’s ROS 2 environment. The client subscribes to the executor’s request topic and publishes the agent’s replies on a separate decision topic. When a behavior-tree node needs a judgment, such as whether an action succeeded or which recovery to try, the executor publishes a request with a unique ID, the available evidence, and the allowed choices. The client passes the request to the agent and sends back its choice and rationale with the same ID. The executor matches the reply to the waiting node, validates the choice, and runs the corresponding branch.

- **Check what changed in the world.** Define the expected physical effect for each critical action. Use direct sensor checks when available. When a judgment is needed, give the agent selected camera frames and action feedback and ask for a fixed outcome label.

- **Choose from predefined recovery actions.** Give the agent recent skill history, failure feedback, and relevant observations. It returns a choice such as retrying or repositioning, along with a reason and any parameters, such as a pose offset. The executor validates the choice, runs the matching branch, and checks the result.

- **Handle known failures in the tree.** Use `Fallback` branches and bounded `RetryUntilSuccessful` nodes for predictable failures. Define when to stop or ask an operator for help.

## Some Final Comments

(from human not LLM)

- Agentic planning is still super slow in 2026. It’s great during development, though. Let the agent learn from failures and revise the behavior tree automatically. When demo day rolls around, run the tree you’ve already refined through testing. Save the on-the-fly tree generation for development.

- Good logs matter. They give you concrete data and make it easy to calculate the metrics you use to check whether the system meets its requirements.

- Smarter sometimes means slower. You can afford to let tests run slowly and collect the data you need. When the agent keeps generating the same bit of useful code during testing, graduate it from a one-off to a reusable skill. So give agentic planning and execution a go during development and let it help you improve your code.

- Agentic planning is only as reliable as the low-level skills it relies on. Build and test those skills carefully. Failure recovery is just a Band-Aid for flaky code.

- Every so often during development, review and clean up both the code and the behavior tree.  Otherwise, a few quick fixes later, you’ve got spaghetti code.

## See Also

- [Behavior Trees](/wiki/planning/behavior-tree/)
- [Integrating OLLAMA LLMs with Franka Arm](/wiki/machine-learning/integrating-ollama-llms-with-franka-arm/)

## References

1. M. Ahn et al., “[Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://arxiv.org/abs/2204.01691),” arXiv:2204.01691, 2022.

2. L. Fu et al., “[CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation](https://arxiv.org/abs/2603.22435),” arXiv:2603.22435, 2026.

3. W. Huang et al., “[VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models](https://proceedings.mlr.press/v229/huang23b.html),” in Proc. CoRL, 2023.

4. J. Liang et al., “[Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753),” arXiv:2209.07753, 2022.

5. R. Lu et al., “[ASPIRE: Agentic /Skills Discovery for Robotics](https://arxiv.org/abs/2607.00272),” arXiv:2607.00272, 2026.

6. Y. Mu et al., “[RoboCodeX: Multimodal Code Generation for Robotic Behavior Synthesis](https://proceedings.mlr.press/v235/mu24a.html),” in Proc. ICML, 2024.

7. I. Singh et al., “[ProgPrompt: Generating Situated Robot Task Plans using Large Language Models](https://ieeexplore.ieee.org/document/10161317/),” in Proc. IEEE ICRA, 2023.
