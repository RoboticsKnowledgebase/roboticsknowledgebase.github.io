---
date: 2024-12-05
title: Planning
---
The **Planning** section offers resources and tutorials on motion planning techniques, ranging from classical algorithms like A* to modern approaches such as Frenet-frame trajectory planning and multi-robot navigation strategies. This section is tailored to help researchers and developers understand, implement, and optimize planning algorithms for diverse robotics applications.

We are actively seeking contributions to expand the resources available in this section.

## Key Subsections and Highlights

- **[Advanced MoveIt usage for Manipulator Motion Planning](/wiki/planning/advanced-moveit-manipulator-planning/)**
  Discusses motion planning for dual XArm 7 manipulators using RRTStar and Cartesian planners. Includes details on custom cost objectives and testing in simulation.

- **[Agentic Task Planning and Execution](/wiki/planning/agentic-task-planning-and-execution/)**
  Reviews how LLM coding agents plan and execute long-horizon robot tasks (code-as-policy, skill registration, learning from failure) and shares implementation lessons from an agentic behavior-tree pipeline with YAML skill contracts, BehaviorTree.CPP, and ROS 2.

- **[A* Implementation Guide](/wiki/planning/astar-planning-implementation-guide/)**
  A step-by-step tutorial on implementing the A* algorithm for robot motion planning. Covers key concepts such as heuristic design, map representation, and non-holonomic motion primitives for Ackermann vehicles.

- **[Extensions To A* for Dynamic Planning](/wiki/planning/non-a-star-planning/)**
  Explores popular extensions like Theta\* and Safe Interval Path Planning (SIPP) to address pitfalls of standard A\* on physical robots in dynamic environments.

- **[Behavior Trees](/wiki/planning/behavior-tree/)**
  Comprehensive guide to Behavior Trees for robot decision-making. Covers BT architecture vs FSM/HFSM, node types (Action, Condition, Sequence, Fallback), AirStack implementation, and ROS2 integration with hands-on tutorials.

- **[CHOMP Path Planning](/wiki/planning/chomp-planning/)**
  An optimization-based trajectory planner that produces smooth, collision-free paths for manipulators like the xArm.

- **[Manipulator Trajectory Planning using CuRoBo](/wiki/planning/curobo-trajectory-planning/)**
  Introduces CuRoBo-based manipulator trajectory planning in Isaac Sim, including setup, `motion_gen` workflow, and advanced batch planning capabilities.

- **[Coverage Planning Implementation Guide](/wiki/planning/coverage-planning-implementation-guide/)**
  Details cellular decomposition-based coverage planning methods for ensuring full area coverage. Applications include drone monitoring and robotic vacuum cleaning.

- **[Google Linear Optimization Package (GLOP)](/wiki/planning/glop/)**
  Explains how to use the Google Linear Optimization Package (GLOP) in C++ to solve robotic task planning problems as convex optimization tasks. Includes a case study from the Lunar ROADSTER project.

- **[Trajectory Planning in the Frenet Space](/wiki/planning/frenet-frame-planning/)**
  Explains Frenet-frame trajectory planning, useful for structured environments like highways. Includes algorithmic steps, transformation techniques, and advantages over Cartesian coordinates.

- **[Industrial and Specialized Motion Planning Approaches](/wiki/planning/pilz-chomp/)**
  Presents two specialized approaches: PILZ Industrial Motion Planner for deterministic industrial-style motions and CHOMP for covariant gradient-based trajectory optimization.

- **[Move Base Flex](/wiki/planning/move-base-flex/)**
  A comprehensive guide to the ROS-based Move Base Flex navigation stack. Covers its architecture, plugin implementation, and customization for 2.5D/3D maps or custom planners.

- **[Multi-Robot Navigation Stack Design](/wiki/planning/multi-robot-planning/)**
  Compares planning- and control-based approaches for centralized multi-robot navigation. Includes prioritized A* and Lazy Traffic Controller implementations.

- **[Overview of Motion Planning](/wiki/planning/planning-overview/)**
  Introduces key motion planning paradigms, such as search-based and sampling-based methods, with examples like D* Lite and RRT.

- **[Perception-Based Grasp Planning](/wiki/planning/perception-based-grasp-planning/)**
  Compares analytic, heuristic and learned approaches for planning grasps from RGB-D camera data. Covers common pitfalls on a real robot such as noisy depth, calibration errors and clutter.

- **[Resolved-Rate Motion Control](/wiki/planning/resolved-rates/)**
  A Jacobian-based control scheme for precise Cartesian movements of robot manipulators, ideal for real-time applications like surgical robotics and motion compensation.

- **[Sampling-Based Motion Planning with RRT and PRM Variants](/wiki/planning/rrt-prm-planning/)**
  Explores implementations of RRT and PRM variants, focusing on practical enhancements such as goal biasing, path smoothing, and multi-agent coordination.

## Development Needs
This section seeks contributions in the following areas:
- Advanced sampling-based algorithms (e.g., RRT*, PRM*)
- Hybrid approaches combining search- and sampling-based methods
- Tutorials on implementing planners using modern libraries (e.g., OMPL, ROS Navigation2)
- Case studies on integrating planners with robot systems
