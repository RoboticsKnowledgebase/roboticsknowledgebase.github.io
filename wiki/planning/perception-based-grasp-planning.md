---
date: 2026-12-06 # YYYY-MM-DD
title: Perception-Based Grasp Planning
---
Picking up an object is one of the most common jobs given to a robot arm and also one of the easiest to get wrong outside the lab. Before the arm moves, the robot has to look at the scene, work out where the object is and decide where its gripper should go so that the object does not slip, tip over or knock into its neighbors. This article explains how robots make that decision from camera and depth data, a problem called perception-based grasp planning.

## What Is Grasp Planning?

Say that you want a robot arm to pick a cereal box out of a bin of groceries. The robot has to find the box, choose where the fingers or suction cup go, reach that spot without hitting the bin wall and check that the box came up with it. Most real systems follow the same pipeline:

![The typical perception-based grasp planning pipeline](/assets/images/planning/grasp-planning-pipeline.svg)

An RGB-D camera captures color and depth, the robot segments the scene into objects, the planner proposes and scores candidate grasps, unreachable or colliding ones are filtered out and the arm executes the best one. Most failures on a real robot can be traced back to one specific step.

Planners also differ in the kind of grasp they output. DoF (degrees of freedom) is the number of values needed to describe it:

- **Top-Down (4-DoF)**: The gripper always comes straight down, so only position, one rotation angle and opening width are needed. Simple and fast with an overhead camera, but no side grasps.
- **6-DoF**: The gripper can approach from any direction, which shelves and tall objects need, but many grasps will be unreachable.
- **Suction**: A contact point and an approach direction. It only works on surfaces the cup can seal against.

## Approaches to Grasp Planning

**Note**: Grasp planning is a fast-moving research area. The methods below were last checked in December 2026.

### 1. Analytic (Model-Based)

If you have a 3D model of every object, grasps can be scored offline with physics. At run time, the robot estimates each object's position and orientation and reuses those grasps. This is precise and explainable, but it fails on objects you never modeled and any pose error shifts the grasp.

### 2. Geometric Heuristics

These fit simple shapes to the point cloud (the 3D points built from the depth image) of one object and apply hand-written rules such as "put the suction cup on the largest flat face". RANSAC finds flat faces by fitting planes, and PCA finds a face's long axis.

- **Pros**: Runs in milliseconds on a CPU with no training data and is a strong baseline for boxes and cans.
- **Cons**: Brittle on soft, irregular or transparent objects and poor in clutter.

### 3. Learned Top-Down (4-DoF)

A network finds the best grasps in an overhead depth image. Dex-Net 2.0 scores sampled grasps with a network called GQ-CNN, and GG-CNN is small enough to run at up to 50 Hz. These are fast but cannot grasp from the side, and the pre-trained GQ-CNN models expect a camera 50 to 70 cm above the workspace.

### 4. Learned 6-DoF

![A Franka arm picking objects from a cluttered table using grasps predicted by Contact-GraspNet](/assets/images/planning/contact-graspnet-clutter-grasps.jpg)
*Contact-GraspNet grasps executed on a real Franka arm in a cluttered scene. Figure from Sundermeyer et al., [arXiv:2103.14127](https://arxiv.org/abs/2103.14127), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Networks such as Contact-GraspNet and GraspGen take the scene point cloud and propose grasps from any direction. They are the usual choice for unknown objects in clutter with a two-finger gripper.

- **Pros**: Any direction, works in clutter and needs no object models.
- **Cons**: Most are trained for one gripper, so longer or wider fingers may collide or miss. Most also need an NVIDIA GPU, and top-scoring grasps still need reachability checks.

### 5. Suction-Specific

Suction planners such as Dex-Net 3.0 turn a depth image into an affordance map, an image where each pixel's value says how good it would be to place the cup there. Porous, crinkled or very small surfaces leak, and heavy objects picked off-center twist off.

### 6. Language-Guided

To pick an object by name, Grounding DINO turns a prompt like "blue mug" into a box and Segment Anything (SAM) turns the box into a mask for any planner above.

## Choosing an Approach

- **3D Model of Every Object**: Pose estimation plus precomputed grasps.
- **Suction, Mostly Boxes**: Geometric heuristics.
- **Suction, Mixed Objects**: A learned suction affordance map.
- **Two Fingers, From Above**: GG-CNN or Dex-Net.
- **Two Fingers, Side Grasps**: Contact-GraspNet or GraspGen.

Start with the simplest method that could work and only switch when you know why it fails.

**Pro-Tip**: Research grasping code often pins old CUDA, Python or TensorFlow versions. Run each model in its own Docker container.

## Common Pitfalls on a Real Robot

Published success rates come from the authors' own robots, objects and cameras, so expect worse results at first on yours.

### 1. Noisy and Missing Depth

Transparent plastic often reads as whatever is behind it, shiny or very dark surfaces show up as holes and stereo cameras like the ZED need visible texture, so plain white surfaces can come back empty. Use a matte tabletop, crop to your workspace and check that depth is aligned to color and converted from millimeters to meters.

### 2. Calibration Errors

A 1 degree rotation error in hand-eye calibration (the camera's pose relative to the robot) moves a point 1 m away by about 1.7 cm. Check it by showing the point cloud and robot model together in RViz, make sure the gripper offset in your URDF matches the real gripper and recalibrate after any bump.

### 3. Clutter and Recovery

Pick the most exposed object first and re-image after every pick. Try grasps in score order until one is reachable, verify each grasp with finger width or vacuum pressure and test at low speed with collision checking on and an emergency stop within reach.

**Note**: Most research code has no hard ROS dependency, so you can wrap it in a ROS 1 or ROS 2 node. The existing GPD and GQ-CNN ROS wrappers are ROS 1 only.

## Lessons From Our Project

Our [MRSD capstone team](https://mrsdprojects.ri.cmu.edu/2026teamg/) built a two-arm cell that picks medical supplies from a cluttered bin with suction.

1. **Start With a Geometric Baseline**: RANSAC and PCA on Grounding DINO and SAM masks were much faster and more repeatable than random sampling and carried our first demonstration before we moved to a learned planner.
2. **Fix the Exposure**: With auto-exposure, every built-in depth setting of our ZED lost roughly 40% to 50% of a white box's surface. A fixed exposure dropped that to zero.
3. **Check Calibration Against the Robot**: We compared the arm's visible base with the robot model in RViz. Even so, grasps were slightly biased toward the camera and we corrected a constant height mismatch with a fixed offset.
4. **Plan for Failure**: Recovery behaviors, such as extra table cameras that found dropped items, raised transparent packages from 80% to 100%.

## Summary

Analytic planners are precise but need object models, geometric heuristics are a fast baseline and learned planners handle unknown objects and clutter if your setup matches their training data. Depth quality, calibration and recovery deserve as much effort as the planner.

## See Also:
- [Hand-Eye Calibration](/wiki/sensing/handeye-calibration/)
- [Realsense RGB-D Camera](/wiki/sensing/realsense/)
- [Neural Depth Sensing in ZED Stereo Cameras](/wiki/sensing/neural-depth-sensing-in-zed/)
- [Advanced MoveIt Usage for Manipulator Motion Planning](/wiki/planning/advanced-moveit-manipulator-planning/)

## References
* J. Bohg, A. Morales, T. Asfour and D. Kragic, "Data-Driven Grasp Synthesis—A Survey," IEEE Transactions on Robotics, vol. 30, no. 2, pp. 289–309, 2014. [Online]. Available: https://arxiv.org/abs/1309.2660.
* R. Newbury et al., "Deep Learning Approaches to Grasp Synthesis: A Review," IEEE Transactions on Robotics, vol. 39, no. 5, pp. 3994–4015, 2023. [Online]. Available: https://arxiv.org/abs/2207.02556.
* J. Mahler et al., "Dex-Net 2.0: Deep Learning to Plan Robust Grasps with Synthetic Point Clouds and Analytic Grasp Metrics," Robotics: Science and Systems (RSS), 2017. [Online]. Available: https://arxiv.org/abs/1703.09312.
* M. Sundermeyer, A. Mousavian, R. Triebel and D. Fox, "Contact-GraspNet: Efficient 6-DoF Grasp Generation in Cluttered Scenes," IEEE International Conference on Robotics and Automation (ICRA), 2021. [Online]. Available: https://arxiv.org/abs/2103.14127.
