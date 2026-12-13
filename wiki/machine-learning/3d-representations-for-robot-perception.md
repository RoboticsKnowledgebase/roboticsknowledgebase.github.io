---
# Jekyll 'Front Matter' goes here. Most are set by default, and should NOT be
# overwritten except in special circumstances.
# You should set the date the article was last updated like this:
date: 2026-12-12 # YYYY-MM-DD
# This will be displayed at the bottom of the article
# You should set the article's title:
title: Choosing a 3D Representation for Robot Perception
# The 'title' is automatically displayed at the top of the page
# and used in other parts of the site.
---
Every robot that reasons about geometry has to store it somehow, and that choice shapes everything downstream: map memory, collision-check speed, which networks can consume or produce the data, and how those networks are trained. This article compares the four representations robotics teams meet most often (voxel grids, point clouds, meshes, and implicit functions), shows how to convert between them, and summarizes the loss used when a network must predict each one.

## At a Glance

![The Stanford Bunny as a mesh, point cloud, voxel grid, and implicit surface](/assets/images/machine-learning/3d-representations/bunny-four-representations.gif)

*One object, four representations: the Stanford Bunny [19] as a mesh, 3,000 surface samples, a 24³ voxel grid, and the zero level set of a distance field.*

| | Voxel grid | Point cloud | Mesh | Implicit function |
|---|---|---|---|---|
| **Stores** | Occupancy or distance per cell | Samples on the surface | Vertices + faces | A function queried at any point |
| **Memory scales with** | Volume (cubic in resolution) | Number of points | Surface complexity | Network size |
| **Free space** | Yes | No | No | Yes (SDF/occupancy) |
| **Topology** | Any | None | Fixed when learned | Any |
| **Training loss** | Binary cross-entropy | Chamfer distance | Chamfer + smoothness | BCE or L1 (+ Eikonal) |
| **Typical robot use** | Navigation, mapping | Detection, segmentation | Simulation, grasping | Shape completion, planning with SDFs |

## Voxel Grids
A voxel grid divides space into a regular 3D lattice, each cell storing occupancy, a probability, or a signed distance. Lookups are constant time, so collision checks are trivial; free and unknown space are explicit; and 3D convolutions apply directly. The cost is memory: a 128³ grid has about 2.1 million cells and 256³ about 16.8 million (roughly 67 MB as 32-bit floats), most of them empty air.

![The bunny voxelized at 8, 16, 32, and 64 cells per side](/assets/images/machine-learning/3d-representations/voxel-resolution-memory.png)

*The same object at four resolutions. Each doubling multiplies the cell count by 8, while the occupied fraction drops from 37% to 4%: most of a dense grid stores empty space.*

Robotics systems therefore avoid dense grids for large spaces. OctoMap [1] subdivides only occupied regions in an octree, and Voxblox [2] and nvblox [3] allocate voxel blocks only near surfaces and store a truncated signed distance (TSDF), which gives planners distance-to-obstacle for free.

**Learning voxels.** Predicting occupancy is a per-voxel binary classification, trained with binary cross-entropy on logits (`torch.nn.BCEWithLogitsLoss`) [15]. Because most voxels are empty, a network can score well by predicting "empty" everywhere; if outputs come out too sparse, weight the occupied class (`pos_weight`) or use a focal or Dice loss.

## Point Clouds
A point cloud is an unordered set of 3D points, which is what lidars and depth cameras produce. Memory scales with point count rather than scene volume, and point clouds are easy to transform, merge, and downsample. They have no connectivity and no free space, need a k-d tree for neighbor queries, and need permutation-invariant networks such as PointNet [4]; see [Deep Learning Techniques for 3D Datasets](/wiki/machine-learning/deep-learning-techniques-for-3d-datasets/).

**Learning point clouds.** Predicted and ground-truth points have no correspondence, so networks that output point sets are usually trained with the **Chamfer distance** [5], which matches each point to its nearest neighbor in the other set, in both directions:

$$d_{CD}(P, Q) = \frac{1}{|P|}\sum_{p \in P} \min_{q \in Q} \lVert p - q \rVert^2 + \frac{1}{|Q|}\sum_{q \in Q} \min_{p \in P} \lVert p - q \rVert^2$$

PyTorch3D provides it as `pytorch3d.loss.chamfer_distance` [17]. Both terms are needed, as the figure below shows.

![Point sets optimized with each half of the Chamfer distance](/assets/images/machine-learning/3d-representations/chamfer-both-terms.png)

*1,000 points, starting as a blob inside the bunny, optimized toward 2,000 surface samples (grey). With only the prediction-to-target term, every point lands on the surface but they pile onto the nearest part. With only the target-to-prediction term, a few points move to cover the surface and the rest stay where they started. With both terms, the points cover the shape and stay on it.*

Chamfer distance still ignores how evenly points are spread, so clumps in easy regions and sparse coverage of thin parts (chair legs, tool handles) can score well. The Earth Mover's Distance enforces a one-to-one matching and fixes this at a much higher cost [5].

## Polygon Meshes
A mesh stores vertices and the faces that connect them. It is the native format of CAD, rendering, and simulators such as Gazebo, Isaac Sim, and MuJoCo, and it provides the surface normals that grasp planners use. Meshes are compact for smooth surfaces, but topology is hard to change, and meshes built from sensor data are often noisy and not watertight.

**Learning meshes.** A common approach, introduced by Pixel2Mesh [6], deforms a template mesh by predicting an offset for every vertex. Training samples points on both the predicted and target surfaces and applies Chamfer distance, plus regularizers that keep the surface well behaved: Laplacian smoothing, edge-length, and normal-consistency terms (all available in `pytorch3d.loss` [17]). Too little smoothing gives spiky surfaces; too much shrinks the mesh and rounds off corners. Because the template's topology is fixed, a sphere can never become a mug with a handle.

## Implicit Representations
An implicit representation stores a function: given a 3D point, it returns occupancy (Occupancy Networks [7]), signed distance (DeepSDF [8], or a TSDF), or density and color (NeRF [9]). Resolution is effectively unlimited, topology is arbitrary, and a signed distance field directly gives distance-to-obstacle and its gradient, which optimization-based planners such as CHOMP [12] need. The costs are slow queries (a network evaluation per point), an extra extraction step to get a mesh, and per-scene training for neural fields.

3D Gaussian Splatting [10] is a related recent approach, but an explicit one: it represents a scene as many small colored 3D Gaussians optimized from images, which renders much faster than querying a neural field.

**Learning implicit fields.** For occupancy, sample query points, label them inside or outside, and use binary cross-entropy [7]. For signed distance, regress distance with an L1 loss [8] and add an **Eikonal** term, mean((‖∇d‖ − 1)²), which keeps the field a valid distance function [11].

## Converting Between Representations

| From → To | Method | What is lost or invented |
|---|---|---|
| Depth image → point cloud | Back-project pixels with the intrinsics | Nothing; exact |
| Point cloud → voxels | Bin points into cells | Detail below the cell size |
| SDF / occupancy → mesh | Marching cubes [13] | Features thinner than the grid spacing |
| Mesh → point cloud | Area-weighted face sampling | Connectivity |
| Point cloud → mesh | Poisson [14] or ball-pivoting reconstruction | Invents surface where data is missing |

![A color image, its depth image, and the back-projected point cloud](/assets/images/machine-learning/3d-representations/rgbd-backprojection-redwood.png)

*Depth → point cloud: one RGB-D frame from the Redwood living-room sample [20], back-projected with pinhole intrinsics (f = 525 px). Each pixel becomes one colored 3D point.*

![The bunny sampled with 100, 1,000, and 10,000 points](/assets/images/machine-learning/3d-representations/mesh-sampling-bunny.png)

*Mesh → point cloud: area-weighted sampling picks each triangle with probability proportional to its area, so the density is uniform regardless of how finely the mesh is tessellated.*

![Marching cubes on a dumbbell shape at three grid resolutions](/assets/images/machine-learning/3d-representations/marching-cubes-resolution.png)

*Implicit → mesh: marching cubes on the signed distance field of two spheres joined by a thin bar. At 12³ and 24³ the grid spacing is wider than the bar, so the bar disappears; at 64³ it is recovered.*

In Open3D [18], these conversions take a few lines each:

```python
import open3d as o3d

intr = o3d.camera.PinholeCameraIntrinsic(o3d.camera.PinholeCameraIntrinsicPresets.PrimeSenseDefault)
pcd = o3d.geometry.PointCloud.create_from_depth_image(o3d.io.read_image("depth.png"), intr)
pcd = pcd.voxel_down_sample(voxel_size=0.01)
pcd.estimate_normals()
mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=0.05)
resampled = mesh.sample_points_uniformly(number_of_points=10000)
```

PyTorch3D [17] offers GPU versions that stay differentiable where possible (`cubify` for voxels to mesh, `sample_points_from_meshes`, `marching_cubes`), and `skimage.measure.marching_cubes` returns vertices, faces, normals, and values for a NumPy volume.

> Every conversion loses something. Convert as late as possible, and keep the raw sensor data for debugging.

## Comparing Learned Outputs Fairly
Single-view 3D reconstruction has been studied with every representation: voxels (3D-R2N2 [15]), point sets [5], deformed meshes [6], and occupancy functions [7]. Each tends to fail in a characteristic way. Voxel outputs look blocky and lose thin parts that occupy few cells. Point outputs capture detail cheaply but have no surface. Template meshes give clean surfaces but keep the template's topology. Implicit outputs handle any topology but need a meshing step and many queries.

To compare such outputs across representations, convert all of them to points and report an **F-score at a distance threshold** [16]: precision is the fraction of predicted points near the ground truth, recall the fraction of ground-truth points near the prediction, and the F-score their harmonic mean. Unlike raw Chamfer distance, it does not depend on object scale. Tatarchenko et al. [16] also showed that many single-view networks behave more like shape retrieval than true reconstruction, which is worth checking before trusting such a model on a robot.

## Choosing for Your Robot
- **Navigation and mapping:** voxels in an octree or hashed TSDF (OctoMap [1], Voxblox [2], nvblox [3]).
- **Detection and segmentation from lidar or depth:** point clouds, with PCL or a point-based network [4].
- **Grasping and manipulation:** point clouds for perception, converted to meshes or SDFs for contact and collision.
- **Simulation and digital twins:** watertight meshes with simplified convex collision shapes.
- **Learned shape completion or reconstruction:** implicit fields for arbitrary topology and resolution; voxels for speed and simplicity.

## Summary
Voxels make free space and collision checks easy but cost memory cubically. Point clouds match what sensors produce but have no surface. Meshes are compact and renderable but have fixed topology when learned. Implicit fields offer any resolution and topology at the cost of query time. Each has a natural loss: binary cross-entropy for occupancy, Chamfer distance for points, and Chamfer plus smoothness regularization for meshes. Most robot stacks hold several representations at once, so decide deliberately where the conversions happen and what each one discards.

## Sources and Figures
The comparisons and recommendations in this article are the authors' own synthesis; methods and results from the literature are cited in the text and listed under References. All figures were created by the authors for this article, with code written for it, from two public datasets: the Stanford Bunny from the Stanford 3D Scanning Repository [19] and the Redwood RGB-D living-room sample distributed with Open3D [20].

## See Also
- [Deep Learning Techniques for 3D Datasets](/wiki/machine-learning/deep-learning-techniques-for-3d-datasets/)
- [Point Cloud Library (PCL), 3D Sensors and Applications](/wiki/sensing/pcl/)
- [Accelerating Point Cloud Processing with CUDA PCL (cuPCL)](/wiki/sensing/accelerating-point-cloud-processing-with-cuda-pcl/)
- [Registration Techniques in Robotics](/wiki/math/registration-techniques/)

## Further Reading
- [PyTorch3D documentation](https://pytorch3d.org/docs/why_pytorch3d)
- [Open3D documentation](https://www.open3d.org/docs/release/)
- [OctoMap](https://octomap.github.io/) and [nvblox](https://github.com/nvidia-isaac/nvblox)
- [NeRF project page](https://www.matthewtancik.com/nerf), with video results [9]
- [3D Gaussian Splatting project page](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), with video results [10]
- [The Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)

## References
1. A. Hornung, K. M. Wurm, M. Bennewitz, C. Stachniss, and W. Burgard, "OctoMap: An Efficient Probabilistic 3D Mapping Framework Based on Octrees," *Autonomous Robots*, 2013.
2. H. Oleynikova, Z. Taylor, M. Fehr, R. Siegwart, and J. Nieto, "Voxblox: Incremental 3D Euclidean Signed Distance Fields for On-Board MAV Planning," *IROS*, 2017.
3. A. Millane, H. Oleynikova, E. Wirbel, R. Steiner, V. Ramasamy, D. Tingdahl, and R. Siegwart, "nvblox: GPU-Accelerated Incremental Signed Distance Field Mapping," *ICRA*, 2024.
4. C. R. Qi, H. Su, K. Mo, and L. J. Guibas, "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation," *CVPR*, 2017.
5. H. Fan, H. Su, and L. J. Guibas, "A Point Set Generation Network for 3D Object Reconstruction from a Single Image," *CVPR*, 2017.
6. N. Wang, Y. Zhang, Z. Li, Y. Fu, W. Liu, and Y.-G. Jiang, "Pixel2Mesh: Generating 3D Mesh Models from Single RGB Images," *ECCV*, 2018.
7. L. Mescheder, M. Oechsle, M. Niemeyer, S. Nowozin, and A. Geiger, "Occupancy Networks: Learning 3D Reconstruction in Function Space," *CVPR*, 2019.
8. J. J. Park, P. Florence, J. Straub, R. Newcombe, and S. Lovegrove, "DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation," *CVPR*, 2019.
9. B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, and R. Ng, "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis," *ECCV*, 2020.
10. B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis, "3D Gaussian Splatting for Real-Time Radiance Field Rendering," *ACM Transactions on Graphics (SIGGRAPH)*, 2023.
11. A. Gropp, L. Yariv, N. Haim, M. Atzmon, and Y. Lipman, "Implicit Geometric Regularization for Learning Shapes," *ICML*, 2020.
12. N. Ratliff, M. Zucker, J. A. Bagnell, and S. Srinivasa, "CHOMP: Gradient Optimization Techniques for Efficient Motion Planning," *ICRA*, 2009.
13. W. E. Lorensen and H. E. Cline, "Marching Cubes: A High Resolution 3D Surface Construction Algorithm," *SIGGRAPH*, 1987.
14. M. Kazhdan, M. Bolitho, and H. Hoppe, "Poisson Surface Reconstruction," *Eurographics Symposium on Geometry Processing*, 2006.
15. C. B. Choy, D. Xu, J. Gwak, K. Chen, and S. Savarese, "3D-R2N2: A Unified Approach for Single and Multi-view 3D Object Reconstruction," *ECCV*, 2016.
16. M. Tatarchenko, S. R. Richter, R. Ranftl, Z. Li, V. Koltun, and T. Brox, "What Do Single-view 3D Reconstruction Networks Learn?," *CVPR*, 2019.
17. N. Ravi, J. Reizenstein, D. Novotny, T. Gordon, W.-Y. Lo, J. Johnson, and G. Gkioxari, "Accelerating 3D Deep Learning with PyTorch3D," *arXiv:2007.08501*, 2020.
18. Q.-Y. Zhou, J. Park, and V. Koltun, "Open3D: A Modern Library for 3D Data Processing," *arXiv:1801.09847*, 2018.
19. G. Turk and M. Levoy, "Zippered Polygon Meshes from Range Images," *SIGGRAPH*, 1994. Model from the Stanford 3D Scanning Repository.
20. S. Choi, Q.-Y. Zhou, and V. Koltun, "Robust Reconstruction of Indoor Scenes," *CVPR*, 2015. Sample frames distributed with Open3D.
