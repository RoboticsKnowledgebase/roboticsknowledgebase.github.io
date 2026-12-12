---
# Jekyll 'Front Matter' goes here. Most are set by default, and should NOT be
# overwritten except in special circumstances.
# You should set the date the article was last updated like this:
date: 2026-12-07 # YYYY-MM-DD
# This will be displayed at the bottom of the article
# You should set the article's title:
title: Choosing a 3D Representation for Robot Perception
# The 'title' is automatically displayed at the top of the page
# and used in other parts of the site.
---
Every robot that reasons about geometry has to store it somehow, and that choice shapes everything downstream: map memory, collision-check speed, which networks can consume or produce the data, and how those networks are trained. This article compares the four representations robotics teams meet most often (voxel grids, point clouds, meshes, and implicit functions), shows how to convert between them, and gives the loss used when a network must predict each one.

## At a Glance

| | Voxel grid | Point cloud | Mesh | Implicit function |
|---|---|---|---|---|
| **Stores** | Occupancy or distance per cell | Samples on the surface | Vertices + faces | A function queried at any point |
| **Memory scales with** | Volume (cubic in resolution) | Number of points | Surface complexity | Network size |
| **Free space** | Yes | No | No | Yes (SDF/occupancy) |
| **Topology** | Any | None | Fixed when learned | Any |
| **Training loss** | Binary cross-entropy | Chamfer distance | Chamfer + smoothness | BCE or L1 (+ Eikonal) |
| **Typical robot use** | Navigation, mapping | Detection, segmentation | Simulation, grasping | Shape completion, planning with SDFs |

## Voxel Grids
A voxel grid divides space into a regular 3D lattice, each cell storing occupancy, a probability, or a signed distance. Lookups are constant time, so collision checks are trivial; free and unknown space are explicit; and 3D convolutions apply directly. The cost is memory: a 128³ grid has about 2.1 million cells, and 256³ has about 16.8 million (roughly 67 MB as 32-bit floats), most of them empty air. Coarse grids also turn surfaces into staircases.

Robotics systems therefore avoid dense grids for large spaces. OctoMap subdivides only occupied regions in an octree, and Voxblox and nvblox allocate voxel blocks only near surfaces and store a truncated signed distance (TSDF), which gives planners distance-to-obstacle for free.

**Learning voxels.** Each voxel is a binary classification, so predict logits and use binary cross-entropy:

```python
import torch.nn.functional as F

def voxel_loss(pred_logits, target_occupancy):        # both (B, D, H, W)
    return F.binary_cross_entropy_with_logits(pred_logits, target_occupancy.float())
```

Most voxels are empty, so a network can score well by predicting "empty" everywhere. If outputs come out too sparse, set `pos_weight` or use a focal or Dice loss.

## Point Clouds
A point cloud is an unordered set of 3D points, which is what lidars and depth cameras produce. Memory scales with point count rather than scene volume, and point clouds are easy to transform, merge, and downsample. They have no connectivity and no free space, need a k-d tree for neighbor queries, and need permutation-invariant networks such as PointNet (see [Deep Learning Techniques for 3D Datasets](/wiki/machine-learning/deep-learning-techniques-for-3d-datasets/)).

**Learning point clouds.** Predicted and ground-truth points have no correspondence, so the standard loss is the **Chamfer distance**: each point is matched to its nearest neighbor in the other set, in both directions.

$$d_{CD}(P, Q) = \frac{1}{|P|}\sum_{p \in P} \min_{q \in Q} \lVert p - q \rVert^2 + \frac{1}{|Q|}\sum_{q \in Q} \min_{p \in P} \lVert p - q \rVert^2$$

Both terms matter: the first alone lets all points collapse onto one part of the shape, and the second alone lets extra points scatter anywhere.

```python
from pytorch3d.ops import knn_points

def chamfer_loss(pred, target):                        # (B, N, 3), (B, M, 3)
    d_pred = knn_points(pred, target, K=1).dists[..., 0]   # squared distances
    d_tgt = knn_points(target, pred, K=1).dists[..., 0]
    return d_pred.mean() + d_tgt.mean()
```

![Point cloud optimized with Chamfer loss next to the target chair](/assets/images/machine-learning/3d-representations/fitting-point-cloud-chamfer.gif)

*A point cloud fitted to a chair by minimizing Chamfer distance (left: fitted, right: target).*

Chamfer distance ignores how points are distributed, so clumps in easy regions and sparse coverage of thin parts (chair legs, tool handles) can still score well. Earth Mover's Distance fixes this at a much higher cost.

## Polygon Meshes
A mesh stores vertices and the faces that connect them. It is the native format of CAD, rendering, and simulators such as Gazebo, Isaac Sim, and MuJoCo, and it provides the surface normals that grasp planners use. Meshes are compact for smooth surfaces, but topology is hard to change, and meshes built from sensor data are often noisy and not watertight.

**Learning meshes.** A common approach starts from a template mesh such as a sphere and predicts an offset for every vertex. Training samples points on both surfaces and applies Chamfer distance, plus a **Laplacian smoothing** term that keeps the surface from crumpling:

```python
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.loss import mesh_laplacian_smoothing

def mesh_loss(pred_mesh, gt_mesh, n=5000, w_smooth=0.1):
    pts_pred = sample_points_from_meshes(pred_mesh, n)
    pts_gt = sample_points_from_meshes(gt_mesh, n)
    return chamfer_loss(pts_pred, pts_gt) + w_smooth * mesh_laplacian_smoothing(pred_mesh)
```

![Sphere mesh deformed to fit a chair](/assets/images/machine-learning/3d-representations/fitting-mesh-sphere-deformation.gif)

*A sphere deformed to fit a chair. The seat, back, and legs match, but a sphere cannot open holes, so the surface stretches and folds across the gaps between the legs and under the seat.*

Too low a smoothness weight gives spiky surfaces; too high shrinks the mesh and rounds off corners.

## Implicit Representations
An implicit representation stores a function: given a 3D point, it returns occupancy (Occupancy Networks), signed distance (DeepSDF, TSDF), or density and color (NeRF). Resolution is effectively unlimited, topology is arbitrary, and a signed distance field directly gives distance-to-obstacle and its gradient, which optimization-based planners such as CHOMP need. The costs are slow queries (a network evaluation per point), an extra extraction step to get a mesh, and per-scene training for neural fields.

3D Gaussian Splatting is a related recent approach, but an explicit one: it represents a scene as many small colored 3D Gaussians optimized from images, which renders much faster than querying a neural field.

![NeRF rendering of the Lego scene](/assets/images/machine-learning/3d-representations/nerf-lego.gif) ![VolSDF surface extracted from the Lego scene](/assets/images/machine-learning/3d-representations/volsdf-lego-geometry.gif)

*Left: a NeRF (density field) rendering novel views. Right: a VolSDF signed distance field trained on the same images, with its zero level set extracted as a mesh.*

**Learning implicit fields.** For occupancy, sample query points, label them inside or outside, and use binary cross-entropy. For signed distance, regress distance with an L1 loss and add an **Eikonal** term, mean((‖∇d‖ − 1)²), to keep the field a valid distance function.

## Converting Between Representations

| From → To | Method | What is lost or invented |
|---|---|---|
| Depth image → point cloud | Back-project pixels with the intrinsics | Nothing; exact |
| Point cloud → voxels | Bin points into cells | Detail below the cell size |
| SDF / occupancy → mesh | Marching cubes | Features thinner than the grid spacing |
| Mesh → point cloud | Area-weighted face sampling | Connectivity |
| Point cloud → mesh | Poisson or ball-pivoting reconstruction | Invents surface where data is missing |

![Two RGB-D views back-projected into point clouds and merged](/assets/images/machine-learning/3d-representations/rgbd-backprojection-plant.png)

*Depth → point cloud: two RGB-D captures back-projected separately (left, middle) and merged (right). Each view alone has holes where the other view sees the plant.*

![Cow mesh and point clouds sampled from it](/assets/images/machine-learning/3d-representations/mesh-sampling-cow.png)

*Mesh → point cloud: the original mesh, then 10, 100, 1,000, and 10,000 area-weighted samples.*

![Torus mesh extracted with marching cubes](/assets/images/machine-learning/3d-representations/marching-cubes-torus.png)

*Implicit → mesh: a torus defined by an implicit equation, sampled on a 64³ grid and meshed with marching cubes.*

In Open3D, these conversions take a few lines each:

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

PyTorch3D offers GPU versions that stay differentiable where possible (`cubify` for voxels to mesh, `sample_points_from_meshes`), and `skimage.measure.marching_cubes` returns vertices, faces, normals, and values for a NumPy volume.

> Every conversion loses something. Convert as late as possible, and keep the raw sensor data for debugging.

## Case Study: One Image, Four Outputs
Predicting a 3D shape from a single RGB image makes the tradeoffs visible, because one image encoder (for example a pretrained ResNet) can feed a decoder for each representation: 3D transposed convolutions for 32³ voxels, an MLP for N × 3 points, an MLP for vertex offsets on an icosphere, and an MLP that classifies query points for an implicit field.

![The same chair predicted as voxels, points, a mesh, and an implicit field](/assets/images/machine-learning/3d-representations/single-view-chair-comparison.png)

*One test chair with thin back slats and legs, predicted by four decoders trained on ShapeNet chairs.*

The figure shows the typical failure of each. The voxel and implicit outputs get the overall silhouette but fill in the slatted back and merge the legs, because thin parts occupy very few cells or samples. The points cover the right extent but are noisy, with no surface. The mesh, deformed from a sphere, cannot open holes and becomes spiky where it tries to reach thin parts. On average over the test set, the point decoder scored highest, since each point moves freely and the metric is itself computed on points.

To compare representations fairly, convert all outputs to points and report an **F-score at a distance threshold**: precision is the fraction of predicted points near the ground truth, recall the fraction of ground-truth points near the prediction, and the F-score their harmonic mean. Unlike raw Chamfer distance, it does not depend on object scale.

## Choosing for Your Robot
- **Navigation and mapping:** voxels in an octree or hashed TSDF (OctoMap, Voxblox, nvblox).
- **Detection and segmentation from lidar or depth:** point clouds, with PCL or a point-based network.
- **Grasping and manipulation:** point clouds for perception, converted to meshes or SDFs for contact and collision.
- **Simulation and digital twins:** watertight meshes with simplified convex collision shapes.
- **Learned shape completion or reconstruction:** implicit fields for arbitrary topology and resolution; voxels for speed and simplicity.

## Summary
Voxels make free space and collision checks easy but cost memory cubically. Point clouds match what sensors produce but have no surface. Meshes are compact and renderable but have fixed topology when learned. Implicit fields offer any resolution and topology at the cost of query time. Each has a natural loss: binary cross-entropy for occupancy, Chamfer distance for points, and Chamfer plus Laplacian smoothing for meshes. Most robot stacks hold several representations at once, so decide deliberately where the conversions happen and what each one discards.

## See Also
- [Deep Learning Techniques for 3D Datasets](/wiki/machine-learning/deep-learning-techniques-for-3d-datasets/)
- [Point Cloud Library (PCL), 3D Sensors and Applications](/wiki/sensing/pcl/)
- [Accelerating Point Cloud Processing with CUDA PCL (cuPCL)](/wiki/sensing/accelerating-point-cloud-processing-with-cuda-pcl/)
- [Registration Techniques in Robotics](/wiki/math/registration-techniques/)

## Further Reading
- [PyTorch3D documentation](https://pytorch3d.org/docs/why_pytorch3d)
- [Open3D documentation](https://www.open3d.org/docs/release/)
- [OctoMap](https://octomap.github.io/)
- [nvblox](https://github.com/nvidia-isaac/nvblox)
- [CMU 16-825 Learning for 3D Vision](https://learning3d.github.io/)

## References
- A. Hornung, K. M. Wurm, M. Bennewitz, C. Stachniss, and W. Burgard, "OctoMap: An Efficient Probabilistic 3D Mapping Framework Based on Octrees," *Autonomous Robots*, 2013.
- C. R. Qi, H. Su, K. Mo, and L. J. Guibas, "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation," *CVPR*, 2017.
- H. Fan, H. Su, and L. J. Guibas, "A Point Set Generation Network for 3D Object Reconstruction from a Single Image," *CVPR*, 2017.
- N. Wang, Y. Zhang, Z. Li, Y. Fu, W. Liu, and Y.-G. Jiang, "Pixel2Mesh: Generating 3D Mesh Models from Single RGB Images," *ECCV*, 2018.
- L. Mescheder, M. Oechsle, M. Niemeyer, S. Nowozin, and A. Geiger, "Occupancy Networks: Learning 3D Reconstruction in Function Space," *CVPR*, 2019.
- J. J. Park, P. Florence, J. Straub, R. Newcombe, and S. Lovegrove, "DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation," *CVPR*, 2019.
- B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, and R. Ng, "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis," *ECCV*, 2020.
- L. Yariv, J. Gu, Y. Kasten, and Y. Lipman, "Volume Rendering of Neural Implicit Surfaces," *NeurIPS*, 2021.
- B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis, "3D Gaussian Splatting for Real-Time Radiance Field Rendering," *ACM Transactions on Graphics (SIGGRAPH)*, 2023.
- M. Tatarchenko, S. R. Richter, R. Ranftl, Z. Li, V. Koltun, and T. Brox, "What Do Single-view 3D Reconstruction Networks Learn?," *CVPR*, 2019.
- H. Oleynikova, Z. Taylor, M. Fehr, R. Siegwart, and J. Nieto, "Voxblox: Incremental 3D Euclidean Signed Distance Fields for On-Board MAV Planning," *IROS*, 2017.
