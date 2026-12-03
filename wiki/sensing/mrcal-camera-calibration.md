---
date: 2026-12-01 # YYYY-MM-DD
title: Practical Camera Calibration with mrcal
---
This tutorial explains how to calibrate a robotics camera, monocular or stereo, narrow or wide-angle, with mrcal, an open-source calibration toolkit, and how to find out whether the result can be trusted. It covers capturing data, detecting corners, choosing a lens model, running the solve, and reading the output. Most of the page is about validation: projection uncertainty, cross-validation between independent solves, residual patterns, and common failure cases. It then extends the same "measure how good it is" thinking to timing, with a trick for measuring camera timestamp latency, and to camera-IMU calibration with Kalibr. The data path is written for ROS 2: recording with `ros2 bag record`, extracting frames from the bag with a short Python script, and exporting the result as a `camera_info` file and a static transform, with Kalibr, the one ROS 1 tool, run in Docker. The workflow is based on the calibration pipeline of the FireSense MRSD team, and the mrcal commands and the bag extraction and conversion steps were run end to end on synthetic data.

## Why "how good is it?" is the real question
Every calibration tool prints a number at the end of the solve, usually the RMS reprojection error in pixels. It is tempting to treat a small number as proof of a good calibration. It is not, for four reasons:

- **It can be improved by throwing data away.** Dropping the hardest frames or the corner observations near the image edge lowers the RMS and makes the calibration worse. The mrcal documentation makes the same point: a metric that improves when less data is used cannot be a measure of quality.
- **Outlier rejection runs before the number is computed.** A model that cannot fit part of the data can reject those corners as outliers, and the reported RMS only describes what is left.
- **It says nothing about where there is no data.** A camera calibrated only with the board near the image center can report a tiny RMS and still be wrong near the image corners.
- **It measures the fit, not the truth.** A flexible model fits noise as well as signal, and a lean model can fit the data it was given while predicting poorly everywhere else.

A concrete example from the synthetic dataset used later on this page: the same 100 board observations were calibrated with `LENSMODEL_OPENCV4` and with `LENSMODEL_OPENCV8`. Both solves reported an RMS reprojection error of 0.3 px. The lean model had quietly discarded 1.4 to 2.7 percent of the corners as outliers, the richer model discarded none, and the difference between two independent calibrations was about twice as large for the lean model. The summary line was identical. Only the validation steps below told the two apart.

The FireSense team saw the same effect on real recordings. One recording of 11,230 raw frames yielded only 119 and 113 usable board observations for the left and right cameras. The held-out RMS was a respectable 0.31 px and 0.44 px, yet the pipeline still labeled the result *provisional*, because the evidence needed to validate the lens model was insufficient. A small RMS did not make the calibration trustworthy.

So the goal of a calibration session is not a small RMS. It is to answer four questions with evidence:

1. **Is there enough data where it is needed?** (projection uncertainty and coverage)
2. **Would a repeat calibration agree?** (cross-validation between independent solves)
3. **Does the model actually fit the data?** (residual patterns and outliers)
4. **Does the calibration hold up on the task?** (stability over time and end-to-end checks)

The rest of this page follows the workflow that produces the calibration and then spends most of its time on these four questions.

## Background and tools
[mrcal](https://mrcal.secretsauce.net/) is a calibration and camera-geometry toolkit by Dima Kogan, built around a few ideas that matter for this tutorial:

- **Calibration is an optimization problem with a statistical model.** mrcal solves for the camera intrinsics, the camera poses, and the pose of the calibration board in every frame, and it models the noise in the corner detections. Because of that, it can predict how sensitive the result is to noise (*projection uncertainty*) instead of only reporting how well the data fit.
- **Rich lens models are first class.** In addition to the familiar OpenCV models, mrcal has `LENSMODEL_SPLINED_STEREOGRAPHIC`, a flexible spline-based model that represents real wide-angle lenses well.
- **Comparing calibrations is a built-in operation.** Two calibrations are compared by their projection behavior, not by their parameters, and the tooling makes this a one-line command.
- **A `.cameramodel` file keeps the data that produced it.** A model written by `mrcal-calibrate-cameras` embeds the optimization inputs (the observations and board poses), which is what makes the residual and uncertainty tools work. Converting a model to another format loses this information.

Terminology used on this page:

| Term | Meaning |
| --- | --- |
| Intrinsics | The camera's own projection parameters: focal lengths `fx`, `fy`, principal point `cx`, `cy`, and the lens-model parameters. |
| Extrinsics | The pose of a camera relative to a reference, for example the second camera of a stereo pair relative to the first. |
| Lens model | The function that maps a viewing direction to a pixel. Examples: `LENSMODEL_OPENCV8`, `LENSMODEL_SPLINED_STEREOGRAPHIC_...`. |
| Corners file | A text table of detected board corners, `filename x y level` (or `weight`), usually named `corners.vnl`. |
| Residual | The difference in pixels between an observed corner and where the solved model says it should be. |
| Capture position | One physical placement of the board. Several frames taken at one position are not independent observations. |

### Installation
On Debian 12 / Ubuntu 22.04 or newer, the packages are the recommended route:

```bash
sudo apt install mrcal python3-mrcal mrgingham
mrcal-calibrate-cameras --help
```

The `mrgingham` package is the chessboard corner detector and is needed only for chessboard calibrations. Older distributions can use the mrcal APT repository described on the [mrcal install page](https://mrcal.secretsauce.net/install.html). PyPI wheels of mrcal also exist and were used to test the commands in this tutorial, but the project recommends the Debian packages where possible, and the `mrgingham` detector is not available as a wheel. The examples here were run with mrcal 2.5.2. Record the version you used, because options and defaults change between releases.

## The workflow at a glance
![The calibration workflow: capture, detect, choose a model, solve, then validate with uncertainty, cross-validation, and residual analysis](/assets/images/sensing/mrcal-calibration-workflow.png)

| Step | What you do | Main tool |
| --- | --- | --- |
| 1. Capture | Record images of a rigid board that cover the image and the working range | `ros2 bag record` |
| 2. Detect | Extract frames from the bag, then turn images into a table of corner coordinates | `rosbags`, then `mrgingham` or your own detector |
| 3. Choose a model | Pick a lens model and an initial focal length | `mrcal-show-splined-model-correction` |
| 4. Solve | Optimize intrinsics, poses, and board poses | `mrcal-calibrate-cameras` |
| 5. Validate | Check uncertainty, cross-validation, residuals, region of validity | `mrcal-show-projection-uncertainty`, `mrcal-show-projection-diff`, `mrcal-show-residuals` |

Two sections near the end extend the workflow beyond the lens: [timing calibration](#timing-calibration-how-late-are-your-timestamps) measures how late the camera stamps are, and [camera-IMU calibration with Kalibr](#camera-imu-calibration-with-kalibr) uses the intrinsics from this page to find the camera-IMU transform and time offset.

The page assumes a ROS 2 robot (Humble or newer). Bags are read with the pure-Python [`rosbags`](https://ternaris.gitlab.io/rosbags/) package, so the calibration computer needs mrcal and Python but no ROS installation. The one tool that does need ROS 1, Kalibr, runs in a Docker container and gets a converted bag.

![Data flow of a calibration on a ROS 2 robot: a ROS 2 bag feeds an intrinsics lane (extract frames, mrgingham and mrcal, validate, export camera_info) and a Kalibr lane in Docker (convert to a ROS 1 bag, run Kalibr, judge, export a static transform), with timing checks and one declared latency applied at export](/assets/images/sensing/ros2-calibration-dataflow.png)
*Where each step runs. Blue is the ROS 2 robot, green is plain Python plus mrcal, and orange is ROS 1 inside Docker. Both lanes end back in ROS 2: a `camera_info` file for the image pipeline and a static transform for tf2.*

The extraction, conversion, and export steps were run against synthetic ROS 2 bags in both `mcap` and `sqlite3` storage (see [Try it without hardware](#try-it-without-hardware)). The `ros2` and Docker commands follow the rosbag2 and Kalibr documentation.

## Step 1: Capture the data
The quality of a calibration is decided at capture time. No lens model or solver setting repairs a bad dataset, and the validation tools below mostly measure how well the data were collected.

### The board
- **Use a chessboard.** The detector observes the corner, which is the feature the model needs. Grids of circles require the detector to infer the center from the circle's outline, and for tilted views or non-pinhole lenses that inference is biased in ways mrcal's uncertainty model does not capture. Corners of AprilTags have correlated noise, which violates mrcal's assumption of independent noise on each point. The mrcal documentation recommends chessboards over both.
- **Make it rigid and flat.** The solver assumes a constant board shape. A board that flexes with handling, temperature, or humidity produces errors that look like a lens problem. Mount the print on a stiff backing such as aluminum honeycomb or a thick metal or composite plate. By default mrcal also estimates a small, constant board deformation; the option `--skip-calobject-warp-solve` assumes a perfectly flat board instead. The FireSense team used a thick metal board and disabled the deformation solve. If you are unsure of your board, compare solves with and without it, and treat a large difference as a warning about the board.
- **Measure the spacing.** `--object-spacing` is the distance between neighboring inner corners in meters. A wrong spacing scales all extrinsics (baselines, board distances) but is easy to catch: compare the baseline of a stereo pair to a tape measure.
- **Size the board for the lens.** Large boards viewed from close up give the best constraints, but very close views are out of focus and can violate mrcal's central-projection assumption (all viewing rays meeting at one point). Wide lenses need larger boards. The practical rule from the mrcal documentation is to calibrate with whatever board you have, analyze the result, and change the setup if the diagnostics ask for it.

### The camera
- **Lock the lens first.** Set focal length, focus, and aperture to their final working values and lock them mechanically before you collect data. Intrinsics are sensitive to small mechanical changes.
- **Calibrate from the sensor's native images.** Use the same images, resolution, and bit depth the robot will use. Do not calibrate from images that were contrast-stretched, converted to 8 bit for display, resized, cropped, or already rectified. The FireSense pipeline reads the original timestamped frames and treats its display-enhanced copies as debugging aids only.
- **Control exposure and motion blur.** Blurred or badly exposed corners are biased, not just noisy. Use short exposures, good light, and keep the board still while the frame is captured.
- **Rolling shutter needs a stationary scene.** mrcal does not model rolling-shutter distortion. The camera and the board must both be stationary during each exposure.
- **Synchronize multi-camera captures.** Stereo and multi-camera solves assume that every camera saw the board at exactly the same instant. Use a hardware trigger, or keep the cameras and board physically still at each capture. Software-timed capture is usually too loose.

### The dance
The board must be shown to the camera in a way that constrains the model everywhere it will be used.

- **Capture close-ups that fill the image.** The most informative views are close-ups where the board spans a large part of the frame.
- **Tilt the board by roughly 45 degrees** about both axes. Oblique views separate focal length from distance. Stop tilting when the detector starts losing corners.
- **Cover the edges and corners of the image.** The mrgingham detector discards a board unless every corner is found, so edge coverage needs deliberate effort and a live preview.
- **Cover the working range.** A camera used for far objects still needs a good close-up dataset, because that is what determines the intrinsics. Blurry close-ups are acceptable if they are not extreme, since the uncertainty gain usually outweighs the noise.
- **For multi-camera systems, capture close-ups for every camera and some views seen by several cameras.** The close-ups define the intrinsics. The joint views define the extrinsics. Without joint views the extrinsics are undefined and the solver complains about a singular Hessian.
- **Collect about 100 usable frames or more.** Detections that fail are dropped, so capturing extra is cheap. The projection-uncertainty plots tell you whether you needed more.

Capture lesson from FireSense: **count capture positions, not frames.** If the board is held still, a 30 Hz camera produces hundreds of nearly identical frames. A recording of thousands of frames can represent only a few dozen independent views. The FireSense pipeline detects stationary "capture plateaus", keeps one representative per plateau, and refuses to call a result authoritative with fewer than 20 trusted plateaus (and still warns below 40). A good habit is to pause on each pose, move deliberately to the next one, and log the number of distinct poses as you go.

![Four synthetic calibration images: a close head-on board, a board tilted by about 45 degrees, a board toward the right edge, and a closer board lower in the frame, each with detected inner corners marked](/assets/images/sensing/mrcal-board-views.png)
*Typical views from a synthetic wide-angle capture, with detected inner corners in green. Close-ups fill much of the usable image, oblique views add tilt, and some boards are placed toward the edge. Even a close head-on view of a wide lens leaves a dark margin around the board; the edges of the imager still need their own observations.*

### Recording in ROS 2
Record the raw image topic, the camera info if the driver publishes it, and the IMU if a later step needs it. Do not record anything that has been processed.

```bash
# Humble ships sqlite3 as the default. For mcap: sudo apt install ros-humble-rosbag2-storage-mcap
ros2 bag record --storage mcap -o calib_2026-12-02_a \
  /cam0/image_raw /cam0/camera_info /imu0
ros2 bag info calib_2026-12-02_a
```

- **Pick a storage format and keep it.** Iron and newer record `mcap` by default. Humble records `sqlite3` unless the mcap plugin is installed and `--storage mcap` is given. The steps on this page read both. mcap files carry their message definitions, while sqlite3 bags do not, so `rosbags` takes the standard definitions from the distribution named by `--typestore` (default `ros2_humble`).
- **Record `image_raw`, not a processed topic.** Use the same image that the robot will use. A rectified, debayered, resized, or JPEG-compressed topic (`image_rect`, `image_raw/compressed`) changes the pixels around the corners that the detector reads. Calibrate the raw stream and let the camera info say what it is.
- **Watch the data rate.** An uncompressed 1280 by 720 mono stream at 30 Hz is about 27 MB/s. If the disk or the recorder cannot keep up, frames are dropped. Raise `--max-cache-size`, or use per-file compression (`--compression-mode file --compression-format zstd`, which `rosbags` can read).
- **Check what arrived.** `ros2 bag info` lists the message count per topic. Compare it with the expected rate times the duration, or run the stamp-interval check in [Cheap checks first](#cheap-checks-first), which also finds gaps. Before a long session, `ros2 topic hz /cam0/image_raw` shows the live rate.
- **If a topic is empty, suspect QoS.** Camera drivers commonly publish with best-effort QoS. `ros2 topic info -v /cam0/image_raw` shows what the publisher offers, and `--qos-profile-overrides-path` lets the recorder match it.
- **Pause on every pose.** The recorder keeps every frame, so a stationary board produces hundreds of copies of one view. Hold each pose for a second or two, move deliberately, and decimate during extraction (next step), while still counting capture positions and not frames.

## Step 2: Detect the corners
### Extract frames from the bag
mrgingham and mrcal read image files, so the first step is to turn the bag into images. The pure-Python `rosbags` package (`pip install rosbags`) reads `mcap` bags, `sqlite3` bags, and bags with per-file zstd compression, and needs no ROS installation. Walk every `sensor_msgs/Image` on the chosen topic, honor the row `step`, and write lossless PNG. Mono images keep their bit depth (8 or 16 bit), color images (`bgr8`, `rgb8`, `bgra8`) keep their channels, and Bayer images are debayered. Make sure that your detector reads 16-bit PNG, or convert every frame with the same fixed scale.

A few choices matter:

- **Decimate.** Keep at most a few frames per second for a slowly moving board. The recorder already kept every frame, and identical views do not add information.
- **Several cameras.** Pair each frame of the first camera with the nearest `header.stamp` of each other camera, drop a frame that has no partner within a few milliseconds, and write `frame00012-camera0.png`, `frame00012-camera1.png`, and a table of both stamps, the layout used by the [stereo example](#capture-and-solve).
- **Which time.** Name and order frames by `header.stamp`, the time the sensor driver claims, not by the time the recorder received the message. The reasons are in [ROS 2 timestamps](#ros-2-timestamps-and-bag-time).
- **A stamp layout.** For the timing fit and for `kalibr_bagcreater`, write `cam0/<stamp_ns>.png` and an `imu0.csv` instead (see [Timing calibration](#timing-calibration-how-late-are-your-timestamps)).

On the synthetic bag described at the end of this page, the images and the IMU rows extracted from the `mcap` and the `sqlite3` bag were identical to the source data: the first 50 frames compared pixel by pixel, all 690 stamps matched, and the 5,000 IMU rows matched exactly.

### With mrgingham
mrgingham finds chessboard corners in images that are far from pinhole, which makes it a good default for wide-angle lenses. It has two limits to plan around: the board must be a square grid of N by N inner corners, and a board is reported only if all corners are found. Print the board with wider outer squares so the detector sees exactly N corners per row, and hold the board with a flat edge parallel to the camera's horizontal axis.

```bash
mrgingham --jobs 4 --gridn 10 'frame*.png' > corners.vnl
```

The result is a text table:

```
# filename x y level
frame00000.png 483.6652 201.0400 0
frame00000.png 517.3306 199.9046 0
...
frame00041.png - - -
```

A line with `- - -` marks an image where no complete board was found. The `level` column is the image decimation level at which the corner was found (0 is full resolution). Alternatively `mrcal-calibrate-cameras` runs mrgingham for you if the file passed to `--corners-cache` does not exist yet, and it writes the file so later runs reuse it.

### With another detector
Any detector can be used if it writes the same table. This is how you use rectangular boards, partial boards, or boards that mrgingham cannot detect. The FireSense team's board has 6 by 8 inner corners, so it used a custom detector that writes `filename x y weight` rows, and passed `--corners-cache-has-weights` to `mrcal-calibrate-cameras` so that the last column is read as a weight rather than a decimation level. A weight of 1 is a normal corner. In the level format the weight of a corner is 1 / 2^level, so level 0 counts fully and level 1 counts half. A level of `-` or a negative level excludes a point, and in the weight format a weight of `-` or zero or below excludes it.

Two cautions apply to custom detectors. First, the corner order must be identical in every image, and an order flip produces a very large residual that can look like a sync error. Second, the detector's corner locations must be unbiased. A detector that is subtly wrong in a consistent way produces a solid-looking solve with a wrong answer.

### Check the detections before solving
- **Count them.** How many frames produced a full board, and how many independent capture positions do they represent?
- **Plot the coverage.** Overlaying all detected corners on the image shows the edges and corners you still need. With the `vnlog` and `feedgnuplot` packages installed:

```bash
< corners.vnl vnl-filter -p x,y | feedgnuplot --domain --square \
  --set 'xrange [0:1280] noextend' --set 'yrange [720:0] noextend'
```

![Scatter plot of all detected board corners on a 1280 by 720 imager, forming a filled circle in the center and leaving the corners of the image empty](/assets/images/sensing/mrcal-coverage.png)
*Coverage of 10,000 detected corners from the 100 synthetic board observations used later on this page. The points fill a disk in the center and do not reach the image corners. That gap is why the uncertainty maps below are undefined at the edges, even though the RMS error of the solve is small.*

- **Look at a few overlays.** Draw the detections onto several images, especially tilted ones, and confirm the corners sit on the corners.

## Step 3: Choose a lens model
### Which model
- **`LENSMODEL_SPLINED_STEREOGRAPHIC_order=3_Nx=..._Ny=..._fov_x_deg=...`** is the model recommended by the mrcal documentation. It represents real lenses better than parametric models, including long, nearly-pinhole lenses, and, importantly, it is flexible enough that its uncertainty estimates are truthful. With a lean model, the reported confidence comes from the model rather than from the data.
- **`LENSMODEL_OPENCV4`, `OPENCV5`, `OPENCV8`** are compatible with many other tools and are fine for quick experiments, for lenses that follow them, and for baselines. `OPENCV8` often works acceptably for wide lenses.
- Parametric models are faster to solve, and splines need denser data to be constrained everywhere.

The spline model has three settings:

- `order=3` selects cubic splines.
- `Nx` and `Ny` are the number of knots horizontally and vertically. Keep `Ny / Nx` close to the image aspect ratio. Denser grids are more flexible and need more data.
- `fov_x_deg` is the horizontal field of view the knots span. It should roughly match what the lens sees. Too large wastes knots outside the visible area, and too small restricts the model at the image edge.

Example: `LENSMODEL_SPLINED_STEREOGRAPHIC_order=3_Nx=20_Ny=12_fov_x_deg=130` for a wide-angle 16:9 camera.

### The initial focal length
`--focal` needs only a rough value in pixels. For the stereographic family, which includes the spline model, and for wide lenses:

$$ f_{\mathrm{px}} \approx \frac{W}{4 \tan(\theta_h / 4)} $$

where $ W $ is the image width in pixels and $ \theta_h $ is the horizontal field of view. For a pinhole-like long lens, $ f_{\mathrm{px}} = f_{\mathrm{mm}} \cdot W / W_{\mathrm{mm}} $. For example, a 1280 px wide image with a 95 degree horizontal field of view gives about 727 px. Manufacturer field-of-view and focal-length numbers are loosely defined, especially for wide lenses, so treat them as a seed. After a first solve, the first two values of the `intrinsics` vector are the solved `fx` and `fy`, and either is a good `--focal` for the next run.

### Validate the spline settings
Run a test calibration, then look at where the spline is used:

```bash
mrcal-show-splined-model-correction --unset grid --set 'key opaque box' \
  --set 'xrange [:] noextend' --set 'yrange [:] noextend reverse' \
  test.cameramodel
```

![Spline correction heatmap in stereographic coordinates, with knot locations, a spline-in-bounds rectangle, and a smaller valid-intrinsics contour](/assets/images/sensing/mrcal-splined-correction.png)
*Spline correction for a cubic stereographic model (`Nx=20`, `Ny=12`, `fov_x_deg=130`) fitted to the synthetic data. Green crosses are knots, the outer rectangle is the spline-in-bounds region, and the inner contour is the valid-intrinsics region. The valid region sits inside the knots without running past them, so this field of view is a reasonable match. Corrections at knots well outside the valid region are unused and can be ignored.*

The valid-intrinsics region should cover most of the spline's in-bounds area without running out of it. Adjust `fov_x_deg`. The documentation advises not to spend much time perfecting it.

### Let the data choose
If you have enough data, compare candidates instead of guessing. The FireSense pipeline solves a fixed set of candidates, `LENSMODEL_OPENCV5` and `OPENCV8` as baselines and cubic splined-stereographic models with 8 by 6, 12 by 10, and 16 by 13 knots at a 95 degree field of view, and compares them on **held-out** data. It then recommends the *smallest spline that passes its validation policy*, and it does not promote an OpenCV baseline just because the baseline has a low RMS. If no candidate is supported by the evidence, the result is labeled provisional. The same policy is a good manual procedure: start with a model that is too lean to be believed, move to a richer one, and keep the simplest model that validates.

## Step 4: Run the calibration
### A mono example
```bash
mkdir -p out
mrcal-calibrate-cameras \
  --corners-cache corners.vnl \
  --lensmodel LENSMODEL_OPENCV8 \
  --focal 450 \
  --imagersize 1280 720 \
  --object-spacing 0.05 \
  --object-width-n 10 \
  --outdir out \
  'frame*.png'
```

| Option | Meaning |
| --- | --- |
| `--corners-cache` | The corners file. If it exists it is used and the images need not exist on disk. If not, mrgingham runs and the file is written. |
| `--corners-cache-has-weights` | The last column is a weight rather than a decimation level (custom detectors). |
| `--lensmodel` | The lens model string for all cameras. |
| `--focal` | The initial focal length estimate in pixels. |
| `--imagersize` | Width and height in pixels. Required only when the image files cannot be read. |
| `--object-spacing` | Distance in meters between neighboring inner corners. |
| `--object-width-n`, `--object-height-n` | Inner corners per row and column. If the height is omitted a square board is assumed. |
| `--outdir` | Output directory. It must already exist. |
| `--pairs` | For stereo pairs, changes the output names to `cameraPAIR-INDEXINPAIR.cameramodel`. |
| `--skip-calobject-warp-solve` | Assume the board is flat instead of estimating a small deformation. |
| `--skip-outlier-rejection` | Do not discard outliers. Use this when debugging a bad solve. |
| `--seed` | Start from existing camera models, to bootstrap or recompute part of a solve. |
| `--explore` | Open an interactive Python session on the finished solve. |

The positional arguments are quoted globs, one per camera. Quote them so the shell does not expand them. When a corners file is given, the globs are matched against the file names inside it.

### Read the solver output
```
RMS reprojection error: 0.3 pixels
Worst residual (by measurement): 1.2 pixels
Noutliers: 0 out of 10000 total points: 0.0% of the data
Wrote out/camera-0.cameramodel
```

- **RMS reprojection error** is the typical distance between the observed and predicted corners after outliers are removed. For well-captured data with a sharp detector it is around the detection noise, typically a fraction of a pixel to about a pixel. There is no universal threshold, because it depends on the camera and detector. Use it only to compare solves on the same data and detector.
- **Worst residual** is the largest remaining error. A worst residual several times the RMS marks an observation worth looking at.
- **Noutliers** shows how much data the model could not explain. More than about 3 percent should raise questions, unless the data are known to be unusual. Many outliers can also mean the model is too lean and is dropping the points it cannot fit, as in the OPENCV4 example above.

### Read the model file
`out/camera-0.cameramodel` is a text file that starts with the solver summary as comments, followed by the model:

```
{
    'lensmodel':  'LENSMODEL_OPENCV8',

    # intrinsics are fx,fy,cx,cy,distortion0,distortion1,....
    'intrinsics': [ 449.74, 449.75, 639.75, 359.70, -0.4426, 0.2051, 0.00046, -0.00056, -0.0542, 0.0362, 0.0257, 0.0188,],

    'valid_intrinsics_region': [ [ 529, 90 ], [ 397, 225 ], ... ],
    'imagersize': [ 1280, 720,],
    ...
}
```

The same data in Python: `lensmodel, intrinsics = mrcal.cameramodel("out/camera-0.cameramodel").intrinsics()`.

| Part | What it is |
| --- | --- |
| `intrinsics[0:2]` | `fx`, `fy`, the focal lengths in pixels. They should be close to each other for square pixels. |
| `intrinsics[2:4]` | `cx`, `cy`, the principal point in pixels. For most cameras it is near the image center. |
| `intrinsics[4:]` for OpenCV models | Distortion coefficients, in OpenCV order: `k1, k2, p1, p2, k3, k4, k5, k6` for `OPENCV8` (`OPENCV4` has the first four, `OPENCV5` the first five). |
| `intrinsics[4:]` for the spline model | The control values at the spline knots. These are not individually meaningful. |
| `valid_intrinsics_region` | A contour in the image outside which the intrinsics should not be trusted. |

**Do not judge a calibration by its coefficients.** Distortion terms trade off against each other and against the focal length and principal point. In the synthetic example the ground truth was `k1 = -0.38` and `k2 = 0.20`, and the calibration returned `-0.443` and `0.205`. The terms `k4, k5, k6` were `0.10, 0.05, 0.01` for the truth and `0.036, 0.026, 0.019` for the calibration. The coefficient lists look quite different, yet the two models project points to within about 0.3 px of each other inside the valid region. Compare **projections**, which is what the diff tools below do, and not parameters.

The same point can be made visually. `mrcal-show-distortion-off-pinhole --vectorfield` draws how the solved lens deviates from a pinhole projection. The plot is not a quality metric, and a wide lens will always show large arrows near the edges, but it is a useful check that the model you just read is the lens you think it is:

```bash
mrcal-show-distortion-off-pinhole --vectorfield --vectorscale 0.3 \
  out/camera-0.cameramodel
```

![Vector field of a wide-angle OPENCV8 model showing large inward arrows near the left and right edges of the image and almost no deviation in the center](/assets/images/sensing/mrcal-distortion-off-pinhole.png)
*Deviation from a pinhole projection for the synthetic `LENSMODEL_OPENCV8` calibration. The inward arrows are barrel distortion, growing quickly toward the sides of this wide-angle lens and nearly zero in the center. This is what the distortion coefficients in the model file represent, taken together.*

## Step 5: Know how good your calibration is
This is the step that decides whether the calibration can be used. The order below is the one recommended in the mrcal documentation: first check that there is enough data, then check that the model fits, and look at residuals only when something is wrong.

### 5.1 Projection uncertainty: is there enough data?
Projection uncertainty is the expected error of the projection due to noise in the calibration data, in pixels. It is a property of the dataset and the model together: if you recalibrated with a fresh set of images with the same noise, how much would the projection change?

```bash
mrcal-show-projection-uncertainty \
  --observations --valid-intrinsics-region \
  --cbmax 1 --unset key \
  out/camera-0.cameramodel
```

![Projection uncertainty heat map from a synthetic wide-angle calibration: low in the center where board corners were observed, undefined outside](/assets/images/sensing/mrcal-uncertainty-map.png)
*Projection uncertainty at infinity for the synthetic dataset. Black crosses are calibration observations, the green line is the valid-intrinsics region, and the yellow area is outside it. The coverage stops well short of the image edges, so nothing can be claimed there.*

The next figure uses the same color scale to compare that kind of capture with a poorer one, in which only the 27 boards that sat entirely in the central 40 percent of the imager were kept:

![Side-by-side projection uncertainty maps: 100 varied poses give a large dark low-uncertainty region, while 27 center-only poses give a smaller valid region and higher uncertainty](/assets/images/sensing/mrcal-uncertainty-good-vs-poor.png)
*Projection uncertainty at infinity for two calibrations of the same synthetic camera, on the same 0 to 1 px color scale. Left: 100 varied poses. Right: 27 center-only poses. The poor-coverage solve still reports a 0.3 px RMS error, but its valid region shrinks and the uncertainty inside that region is several times higher. More frames of the board in the same place would not close this gap; more positions would.*

How to read it:
- By default the plot shows the error at infinity, which is the usual worst case. Use `--distance METERS` to look at the range that matters for your robot, and `--vs-distance-at X,Y` (or `center`) to see how it changes with distance at one pixel.
- Low uncertainty follows the observations. Large uncertainty near the edges or corners means those regions need more data (`--observations` shows where you have it). More frames at the same positions do not help. More positions, closer views, and more tilt do.
- Decide what accuracy the application needs in pixels (or, through the focal length, in degrees) and compare. A 0.3 px uncertainty is irrelevant for a visual servoing task that tolerates 3 px and is a problem for a stereo system that needs 0.1 px.
- The uncertainty in a region is only meaningful where the model is rich enough. With a lean model it is **optimistic**, because the model constrains the answer where the data do not. This is why uncertainty alone is not enough, and why cross-validation comes next.

If you later recalibrate the same system with the same capture procedure, the uncertainty will be essentially the same, so it is common to look at it carefully once, and to rely on cross-validation afterwards.

### 5.2 Cross-validation: would a repeat calibration agree?
Cross-validation is the single most useful check. It calibrates the same camera twice with independent data and compares the two results with `mrcal-show-projection-diff`. If the model fits, then the only difference between the two calibrations is sampling noise, and the difference should be in line with what the uncertainty predicts. In the mrcal documentation this is roughly the sum of the two uncertainties at that point, and a difference clearly above about twice the uncertainty deserves a deeper look. If there is extra error from something the uncertainty model does not know about, such as blur, synchronization error, detector bias, a warped board, or a lens model that does not fit, the difference will be much larger than the uncertainty.

#### Getting two independent datasets
The best source is two separate capture sessions. The practical alternative is to split one session. The mrcal documentation uses odd and even frames. Note the caution from the documentation: if the board moves slowly, odd and even frames are nearly identical, and the split will look better than it should.

The FireSense team handles this by **grouping**. Its pipeline keeps all frames of a capture plateau together, runs five-fold validation on disjoint plateaus, and adds a chronological split (first half of the recording against the second half) to check for drift. The same idea, in a simpler form, is to treat consecutive frames as one capture position and to put alternate groups into two halves. With a group size of 1 this is a plain odd/even split. Write two corners files, `corners-A.vnl` and `corners-B.vnl`, that list only the frames of each half, then calibrate each half exactly as you calibrated the full dataset.

```bash
mkdir -p A B
mrcal-calibrate-cameras --corners-cache corners-A.vnl --lensmodel LENSMODEL_OPENCV8 \
  --focal 450 --imagersize 1280 720 --object-spacing 0.05 --object-width-n 10 \
  --outdir A 'frame*.png'
mrcal-calibrate-cameras --corners-cache corners-B.vnl --lensmodel LENSMODEL_OPENCV8 \
  --focal 450 --imagersize 1280 720 --object-spacing 0.05 --object-width-n 10 \
  --outdir B 'frame*.png'
```

Because the files named in the corners cache decide what is used, each half only sees its own frames. Check the observation counts in the output of each run, and use the same lens model, focal length, and options as the main solve. If the options differ, the diff measures that difference too.

#### Compare them
```bash
mrcal-show-projection-diff --cbmax 1 --unset key \
  A/camera-0.cameramodel B/camera-0.cameramodel
```

![Cross-validation diff between two OPENCV4 calibrations of the same synthetic camera, with a clear radial pattern that grows toward the edge of the observed area](/assets/images/sensing/mrcal-crossval-diff-opencv4.png)
![Cross-validation diff between two OPENCV8 calibrations of the same synthetic camera, mostly below 0.3 px with no structure](/assets/images/sensing/mrcal-crossval-diff-opencv8.png)
*Cross-validation diffs for the same synthetic data. Top: a lean model (`LENSMODEL_OPENCV4`). Bottom: `LENSMODEL_OPENCV8`, which matches the simulated lens. Both solves reported 0.3 px RMS. The color scale is the same, 0 to 1 px.*

By default the tool fits a small rotation between the two coordinate frames, because each calibration places the camera frame slightly differently. Keep that default for cross-validation. `--intrinsics-only` skips the fit and is meant for comparing two lenses that are known to be aligned. Add `--no-uncertainties` if one of the models has no optimization data, for instance one converted from another format. Use `--distance` to evaluate the diff at a finite range, `--vectorfield` to see the direction of the differences, and `--radius` or `--where` to control which part of the image dominates the alignment fit.

For a numeric summary, sample the projection difference and the two uncertainty maps over the part of the image that both calibrations consider valid, and print the ratio of the difference to the sum of the uncertainties. A ratio well above 1, together with a structured plot, means the two solves disagree by more than their claimed uncertainty.


On the synthetic data the results were:

| Lens model | RMS | Outliers | Diff p50 / p95 | Diff / (uA + uB) p50 / p95 |
| --- | --- | --- | --- | --- |
| `LENSMODEL_OPENCV4` | 0.3 px | 1.4 to 2.7 % | 0.41 / 0.60 px | 1.26 / 1.78 |
| `LENSMODEL_OPENCV8` | 0.3 px | 0 % | 0.20 / 0.30 px | 0.73 / 1.04 |

The ratios are a screening tool, not a pass/fail test: they are computed on a coarse grid with a simplified focus region. Judge them together with the plots. The lean model fails the cross-validation by a factor of two even though its RMS is identical. In the same simulation, the full `OPENCV8` calibration sits within about 0.3 px of the true lens inside its valid region, which agrees with the cross-validation, and is something you can only verify directly in a simulation.

Cross-validation does not catch everything. Any error that is the same in both halves, such as a systematically flexing board, a consistently biased detector, or a lens that changes between sessions, is invisible to it. That is why the next checks matter.

### 5.3 Residuals: why does it not fit?
When cross-validation fails, or when you do not trust the way the data were collected, look at the residuals. If the model fits and the noise is independent, residuals are random, equally spread everywhere, and without structure. **Patterns are evidence of a model error.**

```bash
mrcal-show-residuals --histogram out/camera-0.cameramodel   # overall distribution
mrcal-show-residuals --regional out/camera-0.cameramodel    # per image region
mrcal-show-residuals --directions --unset key out/camera-0.cameramodel
mrcal-show-residuals --magnitudes out/camera-0.cameramodel
mrcal-show-residuals-board-observation --from-worst --vectorscale 100 \
  out/camera-0.cameramodel 0-5
```

![Histogram of residual x and y components for an OPENCV4 solve, roughly matching a Gaussian of standard deviation 0.34 pixels with a small tail](/assets/images/sensing/mrcal-residual-histogram.png)
*Residual histogram for the lean `LENSMODEL_OPENCV4` solve of the synthetic data. The distribution is close to a Gaussian with a standard deviation of 0.34 px, near the 0.3 px of corner noise that was added. A long tail would have been a sign of outliers. A good-looking histogram does not rule out a model error: this same solve is the one whose cross-validation diff was structured and about twice as large as the richer model.*

![Worst board observation under OPENCV4, overlaid on a synthetic chessboard image, with long yellow residual arrows along the far edge of a tilted board](/assets/images/sensing/mrcal-residuals-worst.png)
*The worst board observation under `LENSMODEL_OPENCV4` (synthetic data). Arrows run from each detected corner to the model's prediction and are drawn at 80× for legibility. The long yellow arrows along the far edge of this tilted board are a systematic pattern, not random detection noise, and they are why a richer lens model is needed even though the RMS is only 0.66 px on this frame and 0.3 px overall.*

- `--histogram` compares the residual distribution with a Gaussian. A long tail means outliers.
- `--regional` splits the image into bins and shows the mean, standard deviation, and count of residuals per bin. Low counts mark missing coverage. A non-zero mean marks a bias, which usually means the lens model does not fit there. Uneven spread (heteroscedasticity) marks local trouble.
- `--directions` colors each residual by its direction. Random noise gives random colors. Clusters of similar color mean a systematic error, typically from a poorly fitting lens model.
- `--magnitudes` shows where the large errors are.
- `mrcal-show-residuals-board-observation --from-worst` shows individual board observations, worst first, as vector fields. The most informative view is usually the ten worst. Scale the arrows with `--vectorscale` until they are legible. The plot is interactive, so zoom in on the worst points and check that the detected corner is really on the board corner. Add `--image-directory` to overlay the images if they are available.

| What you see | Likely cause | What to do |
| --- | --- | --- |
| Large, smoothly varying residuals that grow toward the image edge | The lens model is too lean | Use a richer model, such as the splined model |
| Consistent residuals on the far edge of the most tilted boards | Board not flat, or deformation not modeled | Stiffen the board, or enable the deformation solve |
| A few observations with consistent, one-directional residuals on a diagonal or row | Corner detection error in a few frames | Remove or fix those frames |
| Residual vectors point along the direction of motion, or rows of the image have different offsets | Motion blur, rolling shutter | Capture with the board and camera stationary |
| In a stereo pair, one camera's residuals are large in the same frames | Cameras not synchronized | Fix synchronization, drop affected frames |
| Cross-validation fails even though residuals look random | Noncentral projection from very close views, or an unmodeled effect | Capture from further out |

mrcal can also simulate a flaw on perfect data and show what it does to the residuals and the cross-validation. `mrcal.make_perfect_observations()` and the `mrcal-reoptimize` tool support this. It is a good way to find out whether a suspected problem, for example 0.5 mm of board bow, is large enough to explain the diff you are seeing.

### 5.4 Count independent observations and hold some out
Residuals on the data used for the fit are optimistic. Two additions from the FireSense pipeline are worth copying:

- **Held-out error.** Fit on part of the data, then predict the rest. The FireSense workflow keeps the camera geometry fixed and estimates only the board poses of the held-out frames, and reports that held-out RMS beside the training RMS. A model that fits the training data much better than the held-out data is overfitting.
- **Independent observations.** Report raw frames, detected boards, selected observations, and capture positions separately. The first number is the one people quote. The last number is the one that matters for uncertainty.

Neither number is a guarantee of accuracy for the task. They qualify what the dataset supports.

### 5.5 Know where the calibration is valid
`mrcal-calibrate-cameras` stores a `valid_intrinsics_region`: the part of the image where the uncertainty is low enough, or the residuals are well-behaved, for the intrinsics to be trusted. Outside it, the model is extrapolating.

```bash
mrcal-show-valid-intrinsics-region --write-image --image frame00000.png out/camera-0.cameramodel
```

Use this in two ways. In the robot software, do not use pixels or rays outside the region for measurement. In planning, if the region is smaller than the field of view the robot needs, collect more data at the edges before relying on the calibration there. FireSense treats evidence outside the native valid region as unsupported and never uses a missing or empty region as permission to trust the whole image.

### 5.6 Check stability over time
A calibration is a measurement of a physical object, and the object changes. Lens mounts shift, temperature changes the focus and the housing, and cameras get bumped. A good calibration is repeatable across sessions, not only within one.

- Recalibrate after any mechanical change, such as refocusing, remounting, or a crash.
- Compare calibrations from different days with `mrcal-show-projection-diff`. Differences much larger than the uncertainty indicate drift. This measures intrinsics only. A multi-camera rig can have stable lenses on a flexing mount, in which case the extrinsics move.
- The FireSense reports run a chronological split inside a recording to flag drift, and state explicitly that a good result is internally validated for that recording and does not establish repeatability across recordings. Treat that caveat as part of the result.

### 5.7 Check the calibration against something you know
Every check above compares the calibration with itself. Add at least one that compares it with the world.

- **Known distances.** For a stereo or depth system, measure the range to a target at a known distance, or the length of a known object, and compare. The mrcal stereo tour does this against an estimated ground-truth range and converts the range error back to pixels using the sensitivity the tool reports (typical stereo matching errors are about a third to a half of a pixel).
- **The baseline.** The distance between the two camera origins in a stereo calibration should match the physical baseline to within a few millimeters.
- **Another calibration.** Compare against an independent calibration of the same camera, such as the manufacturer's or an OpenCV calibration. `mrcal-from-ros` converts a ROS `camera_info` YAML file, the format that the ROS camera calibrator and `mrcal_to_camera_info.py` write, to a `.cameramodel` so that `mrcal-show-projection-diff --no-uncertainties` can compare them.
- **Application metrics.** Track the real figure of merit, such as visual odometry drift, reprojection of fiducials, or tag pose error, before and after a recalibration.

### 5.8 Checklist
| Check | How | Looks good | If not |
| --- | --- | --- | --- |
| Solver summary | End of the solve output | Few outliers (under about 3 %), no warnings, RMS near detection noise | Debug with `--skip-outlier-rejection` and the residual plots |
| Independent positions | Count capture positions | Dozens, not just frames | Capture more distinct poses |
| Coverage | `--observations` on the uncertainty plot | Corners and edges are covered | Capture there |
| Projection uncertainty | `mrcal-show-projection-uncertainty` | Below the accuracy the application needs over the working region | More close-ups, more tilt, more positions |
| Cross-validation | `mrcal-show-projection-diff` on two independent solves | Diff roughly equals the uncertainties, no structure | Look at the residuals, try a richer model, capture from farther |
| Residual structure | `mrcal-show-residuals --directions`, `--regional` | Random, uniform | Fix the cause shown in the table above |
| Valid region | `mrcal-show-valid-intrinsics-region` | Covers the area you use | Capture more data, or limit use to the region |
| Stability | Diff between sessions | Within uncertainty | Recalibrate, find the mechanical cause |
| World check | Known distance, baseline, another calibration | Matches | Revisit spacing, sync, model |

## Common failure cases
| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Solve runs for a long time, prints `Threw out some outliers` repeatedly | Pervasive sync errors, wrong corner order, wrong board dimensions, or a lens model that does not fit | Run with `--skip-outlier-rejection`, look at the worst observations, simplify (one camera at a time, subset of frames) |
| `CHOLMOD warning: not positive definite` | A variable has no data, often every point of a frame was rejected, or no views jointly seen by two cameras | Same as above, and check that joint views exist for multi-camera rigs |
| RMS is small but cross-validation diff is large | Lens model too lean, board deformation, detector bias, or close-range noncentral effects | Richer model, stiffer board, capture from farther out |
| Cross-validation looks good, but the robot's measurements are wrong | Errors common to both datasets: wrong spacing, biased detector, focus change, working range far from the calibration range | Check spacing, compare to a known distance, calibrate at the working range |
| Very low uncertainty in the center, huge at the edges | Coverage | More positions at the edges and corners |
| High outlier fraction with a lean model, none with a richer one | The lean model is rejecting what it cannot fit | Use the richer model and treat the lean RMS as meaningless |
| Pooling data from several sessions gives high residuals or many outliers | Focus, zoom, or mounting changed between sessions | Calibrate each lens state separately, lock the lens, and recapture |
| Implausible extrinsics, such as a baseline far from the tape measure | Wrong `--object-spacing`, unsynchronized cameras, flipped corner order | Verify spacing and sync, inspect the joint residuals |
| Solve succeeds but the valid region is tiny | Not enough data or not enough close-ups | Collect more data with closer, tilted views |
| Results change a lot when a handful of frames are removed | Underconstrained solve, or too few independent positions | More positions, check the uncertainty |

## Stereo and multi-camera systems
Everything above applies per camera. A multi-camera calibration adds the extrinsics and a hard requirement on timing.

### Capture and solve
- Capture close-ups for each camera and joint views seen by all.
- Extract both streams from the bag. Pair every frame of camera 0 with the nearest `header.stamp` of camera 1, drop a frame that has no partner within a few milliseconds, and write the `frame*-camera0.png` and `frame*-camera1.png` names used below, plus a table of both stamps.
- Pass one glob per camera. With `--pairs`, consecutive cameras are paired and output files are named `camera0-0.cameramodel` and `camera0-1.cameramodel` (pair 0, cameras 0 and 1).

```bash
mkdir -p stereo-out
mrcal-calibrate-cameras \
  --corners-cache corners.vnl \
  --lensmodel LENSMODEL_OPENCV8 --focal 700 --imagersize 1280 720 \
  --object-spacing 0.05 --object-width-n 10 \
  --pairs --outdir stereo-out \
  'frame*-camera0.png' 'frame*-camera1.png'
```

### Verify synchronization
Time synchronization is the quietest way to ruin a stereo calibration. Residuals that are large in the same frames for both cameras, or an unreasonable baseline, point to it. Check it before solving. The FireSense stereo path verifies stream cadence, dropped-frame continuity, the fixed offset between camera timestamps, and the alignment of image motion, and only then pairs frames by hardware-trigger order. In one real recording the motion correlation at equal frame indices was 0.9517, but a shift of one frame scored 0.9477. The margin of 0.004 was below the pipeline's required margin, so it withheld the joint solve. A high correlation is not enough. The correlation at neighboring frames must clearly be lower. Matching header timestamps alone do not prove that the images were captured at the same instant. When pairing cannot be verified, each camera can still be calibrated on its own, but the result cannot provide a stereo baseline. The stamp table written during extraction lists both stamps of every pair, so the stamp differences can be plotted before solving. For hardware-triggered cameras they should be nearly constant. For free-running cameras, nearest-stamp pairing leaves differences spread over plus or minus half a frame period (about 17 ms at 30 Hz), which is not synchronization at all, and a solver cannot repair it. To measure how late each camera's stamps are, and not only whether they agree, see [Timing calibration](#timing-calibration-how-late-are-your-timestamps).

### Check the geometry
```bash
mrcal-show-geometry --show-calobjects stereo-out/camera0-0.cameramodel stereo-out/camera0-1.cameramodel
```

![3D plot of a two-camera stereo rig with camera frustums 0.12 m apart and a cloud of calibration boards in front of them](/assets/images/sensing/mrcal-stereo-geometry.png)
*Camera and board geometry from the synthetic stereo calibration. The two cameras sit 0.120 m apart (the simulated baseline was 0.120 m), and the orange grids are a subset of the board poses used in the solve. A lopsided cloud, boards seen by only one camera, or a baseline that does not match a tape measure would stand out here.*

shows the cameras and the board poses, which makes missing or lopsided board coverage obvious. The baseline from the extrinsics can be read in Python and compared with a tape measure:

```python
import numpy as np, mrcal
m0 = mrcal.cameramodel("stereo-out/camera0-0.cameramodel")
m1 = mrcal.cameramodel("stereo-out/camera0-1.cameramodel")
Rt_1_0 = mrcal.compose_Rt(m1.Rt_cam_ref(), m0.Rt_ref_cam())
print("baseline [m]:", np.linalg.norm(Rt_1_0[3, :]))
```

In the synthetic example the simulated baseline was 0.120 m and the calibration returned 0.11998 m.

Also compare the intrinsics of each camera from the joint solve with a monocular solve of the same camera, with `mrcal-show-projection-diff`. A large difference means the joint solve is trading intrinsics against extrinsics, which usually means a timing or coverage problem.

### Rectify and look at the epipolar geometry
```bash
mrcal-stereo --az-fov-deg 80 --el-fov-deg 50 --viz geometry \
  stereo-out/camera0-0.cameramodel stereo-out/camera0-1.cameramodel
mrcal-stereo --az-fov-deg 80 --el-fov-deg 50 --outdir rect \
  stereo-out/camera0-0.cameramodel stereo-out/camera0-1.cameramodel left.png right.png
```

The first command only draws the rectified geometry so you can check that the rectified field of view sits inside what the cameras see. The second writes rectified models, rectified images, a disparity image, and a range image. `--pixels-per-deg`, `--az0-deg`, and `--el0-deg` control the resolution and the center, and `--disparity-range` and the `--sgbm-...` options configure the OpenCV matcher, whose defaults are usually poor. With `--viz stereo` (needs pyFLTK and GL_image_display) you can click on a point and check epipolar alignment and the computed range. A calibrated pair should show features on the same image row in both rectified images. A persistent vertical offset means the extrinsics or intrinsics are wrong.

## Wide-angle cameras
- Use the splined model. Parametric models stop fitting toward the image edge on wide lenses, and this shows up as growing residuals and a cross-validation diff that is worst at the edges. In the mrcal tour, a lens like this is fit poorly by `LENSMODEL_OPENCV8` and much better by the splined model.
- Set `fov_x_deg` close to the lens' horizontal field of view and check it with `mrcal-show-splined-model-correction`.
- Use a larger board, and fill the corners of the image. Edge coverage is hardest, and it is what the wide lens needs most.
- For stereo with wide lenses, `mrcal-stereo` rectifies by default with the `LENSMODEL_LATLON` model, which samples azimuth and elevation uniformly. The alternative `--rectification LENSMODEL_PINHOLE` works badly for wide lenses, because it stretches the image corners.
- Be careful with close-ups. A physically large wide-angle lens viewing a board from very close can show noncentral behavior that mrcal cannot model. This appears as a high cross-validation diff that does not go away with a richer model. The remedy is to collect data from farther out and capture more frames.

## Timing calibration: how late are your timestamps?
Everything above assumes that an image is a snapshot of one instant, and that two sensors that both say "time t" mean the same instant. Timestamps often break that assumption. A `header.stamp` is usually written when software receives the frame, not when light reached the sensor, and the gap can be tens of milliseconds. A static board hides the problem completely, which is why a perfect intrinsic calibration can sit next to a timing error. It shows up when something moves: in stereo extrinsics, in a camera-IMU calibration, and in visual-inertial odometry. For scale, a camera with `f = 450 px` turning at 90 degrees per second and stamped 33 ms late sees 450 × 1.57 × 0.033 ≈ 23 px of apparent motion that never happened. That is far larger than any intrinsics error discussed on this page.

So the same rule applies as for the lens model: do not trust a number, measure it. This section shows how to measure how late a camera's stamps are, how to record the result, and how to check it independently with Kalibr in the next section.

![Timeline of a camera frame from exposure through readout, transfer and driver to the stamp, with the latency marked, an IMU sample row, and three ways to measure the latency](/assets/images/sensing/timing-latency-definition.png)
*The latency L is the gap between the true capture time and the time written into the header. The IMU stamps each sample when it is taken, on its own clock. The three green boxes are the measurement methods in this section and the next.*

### Vocabulary
| Term | Meaning |
| --- | --- |
| Latency `L` | `L = t_stamp - t_capture`. Positive means the stamp is later than the capture. It is set by exposure, on-camera processing (such as frame averaging), transport, and where in the driver the stamp is taken. It changes when you change the frame rate, exposure mode, or USB or network path. |
| Clock offset | The difference between two clocks, for example the camera computer and the IMU, or two computers. |
| Inter-camera offset | The stamp difference between two cameras for frames that were captured at the same instant, for example with a shared trigger. |
| Jitter | Frame-to-frame variation of the latency. It limits how well any constant correction can work. |
| Drift | A slowly growing offset between free-running clocks. A counter that drifts by -12 ppm, as one FireSense camera counter did, is 43 ms off after an hour. |

### ROS 2 timestamps and bag time
Every message in a ROS 2 bag carries two times, and they answer different questions.

| Time | Set by | What it is |
| --- | --- | --- |
| `header.stamp` | The publisher, usually the camera or IMU driver | The time the driver claims for the sample. Ideally the capture time. In practice it may be the time the driver built the message, a kernel buffer time, or a hardware counter converted to system time. |
| Bag time (`ros2 bag` message time, the `timestamp` column of a sqlite3 bag) | The recorder | The time the recorder received the message, on the recorder's clock. It includes transport, executor queueing, and the recorder's own queue. |

- **Calibrate with `header.stamp`.** The sensor's own time is the best available estimate of when the sample was taken. Bag time adds a variable delay that belongs to the recorder. On the synthetic bag used for this page, the images arrive 2 to 8 ms after their stamps and the IMU samples 0.2 to 1 ms after theirs. Fitting the latency from bag time instead of `header.stamp` gave 43.9 ms for stamps that were wrong by 39.5 ms, a bias of 4.4 ms, which is the difference of the two mean delays. Kalibr also orders its data by `header.stamp`.
- **Arrival minus stamp is a jitter diagnostic, not the latency.** Walking the bag for interval statistics, described next, shows it. On the synthetic bag it reads 5.1 ms with a standard deviation of 1.7 ms, although the stamps are about 40 ms later than the real capture. A driver that stamps frames when it publishes them looks perfect by this measure. What the number does show is a stamp that steps, drifts, or has bursts, which is how FireSense found a driver whose clock anchor moved between restarts (below). The shake fit in the next subsections measures the latency itself.
- **Use one clock.** The camera stamps and the IMU stamps must come from the same clock, or from clocks held together with `chrony` or PTP. An IMU on a microcontroller that stamps with its own clock needs a time-synchronization step before any of this makes sense.
- **Replay needs simulated time.** `ros2 topic delay /cam0/image_raw` prints the age of the stamps against the node's clock. During `ros2 bag play` it is only meaningful if the playback publishes `/clock` (`ros2 bag play --clock`) and the measuring node runs with `use_sim_time:=true`. Otherwise it reports the time since the bag was recorded.

### Cheap checks first
Look at the stamps before measuring anything. A burst of messages that were buffered and published together, dropped frames, and a different clock for each sensor all wreck a timing calibration, and none of them can be fitted away. The Kalibr documentation shows an IMU whose samples arrive in bursts, 1 ms apart with 6 ms gaps between them, and says that such hardware problems must be fixed first.

Walk the bag and, for each topic, collect `header.stamp` and the bag receive time. From the stamps, print the implied rate, the min, median and max interval, and the number of gaps (an interval larger than about 1.5 times the median) and of backward jumps. From the receive time minus the stamp, print the mean, standard deviation, min and max of arrival minus stamp. That spread is transport and recorder jitter; its mean is not the camera latency (see the previous subsection). The `rosbags` package does this with no ROS installation.

On the synthetic bag the output is:

```
/cam0/image_raw: 690 messages, 30.01 Hz by median interval
  interval  min 31.11  median 33.33  max 35.71 ms, gaps: 0, backwards: 0
  arrival - stamp  mean 5.10  std 1.72  min 2.00  max 8.00 ms
/imu0: 5000 messages, 200.00 Hz by median interval
  interval  min 5.00  median 5.00  max 5.00 ms, gaps: 0, backwards: 0
  arrival - stamp  mean 0.60  std 0.23  min 0.20  max 1.00 ms
```


The median interval should match the nominal rate, `min` and `max` should be close to it, and the gap and backwards counts should be zero. Run it for the camera and for the IMU. In a live system, `ros2 topic hz /cam0/image_raw` gives the same cadence check before you record. Gaps in the bag but not in the live rate usually mean the recorder dropped frames. Also check that all sensors are stamped by one clock, or by clocks held together with `chrony` or PTP. The FireSense payload computer follows the command station with `chrony` and waits at boot until its clock is synchronized.

### The shake trick: fit the image motion to the gyro
The IMU is a good timing reference, because it stamps each sample when it is taken, hundreds of times per second. When you rotate the camera by hand in front of a textured scene, the image moves by about the focal length times the rotation, and the gyro measures that same rotation on its own clock. If the camera stamps are late by `L`, the image motion lags the gyro by `L`. Find the `L` that makes them agree. FireSense used this method to measure the stamp latency of its cameras. The same idea is how Kalibr initializes its own time-offset estimate, which is described in the next section.

The method:

1. Mount the camera and the IMU rigidly together. Aim the camera at a static, richly textured scene. A flat, well-lit poster or a dot grid works. Keep the scene far enough away, and rotate the rig about the camera rather than swinging it around, so that rotation dominates the image motion. Translation adds parallax that the fit cannot explain.
2. Record images and gyro data for a minute or more while rotating by hand about all three axes, with both slow and quick motion. Use a short exposure so the image is sharp.
3. For each pair of consecutive frames, measure the global image translation, here with phase correlation.
4. For a candidate latency `L`, integrate the gyro over each frame interval, moved earlier by `L`, and fit `image shift ≈ A × rotation` by least squares. The matrix `A` absorbs the focal length and the mapping between the camera and IMU axes, so no calibration is needed.
5. Scan `L` over a range, such as -100 to +150 ms, and keep the value with the smallest residual. A parabola through the lowest three points refines it below the scan step.

The input is a folder of images named by their stamp in nanoseconds, `cam0/<stamp_ns>.png`, and an `imu0.csv` with columns `timestamp,omega_x,omega_y,omega_z,...` (the same layout that `kalibr_bagcreater` uses, and that the bag extraction above can write). The output is a single latency in milliseconds, the same value computed on the first and second halves of the recording, the unexplained image motion at the best lag and at lag 0, and the equivalent Kalibr-style timeshift (`t_imu = t_cam + shift`, which is about `-L`). A scan of latency against residual, written as a table, is the curve in the figure below.

![Left: the image motion measured by the camera, and the gyro-predicted motion with and without the fitted latency. Right: the unexplained image motion as a function of the candidate latency, with a sharp minimum](/assets/images/sensing/timing-shake-fit.png)
*The method on synthetic data, so the answer is known. A textured plane was rendered with a known rotation, and the frames were stamped 40 ms late. The fit returned 39.5 ms. A second run with a true latency of 33 ms returned 32.5 ms. Both runs reproduce the truth to within 0.5 ms. The unexplained motion fell from 5.6 percent at lag 0 to 0.2 percent at the best lag.*

The synthetic output was:

```
690 frames (30.0 Hz), 5000 IMU samples (200 Hz)
latency = +39.5 ms   (first half +39.3, second half +39.7)
unexplained image motion: 0.2% at the best lag vs 5.6% at lag 0   [689 frame pairs]
Kalibr-style timeshift (t_imu = t_cam + shift) is about -0.0395 s
```

The same data written to a ROS 2 bag (`mcap` or `sqlite3`) and extracted again by `header.stamp` gave the same answer, 39.5 ms. Extracting by bag time gave 43.9 ms, as explained in [ROS 2 timestamps](#ros-2-timestamps-and-bag-time).

#### How to know whether to believe the result
The result is itself a calibration, so the same question applies: how good is it?

| Check | What you want to see |
| --- | --- |
| Shape of the cost curve | A single, clear minimum. A flat or multi-minimum curve means too little motion, too little texture, or too much translation. |
| First half against second half | Agreement within about 1 ms. Report both halves. |
| Residual at the best lag against lag 0 | A large drop. If the fit barely improves, the model is wrong, not the stamps. |
| Repeated trials and driver restarts | The same latency within 1 to 2 ms. |
| Yaw-only and pitch-only motion | The same answer. In one FireSense measurement, a full-motion fit gave 32.9 to 34.2 ms, while yaw-only and pitch-only data gave 28.8 to 29.2 ms and 35.2 to 35.4 ms. The team therefore reported 33 ± 2 ms and not 33.0 ms. |
| A control camera | A camera that is known to be well stamped should come out near 0. FireSense ran the same fit on the images of its stereo camera, whose stamps are tied to the IMU, as a control, and got -0.5 to -0.6 ms. |
| A deliberate delay | Add a known delay, such as 50 ms, to the stamps and check that the result moves by exactly that amount. This checks the sign convention in your own code. |

The method has limits. It needs a gyro with a stamp you trust, and the IMU's own low-pass filter adds a delay of its own, so check its datasheet. A rolling-shutter camera exposes the rows at different times, so the result refers to some point in the readout. The latency you measure also refers to a particular stamp definition, such as the start of the frame, the end of the readout, or the arrival time in the driver. Say which one in the record.

#### What FireSense measured with it
- **A stamp that moved between runs.** An old driver stamped frames with a per-session clock anchor plus a hardware frame counter. Comparing arrival time with the stamp across driver restarts showed that the anchor varied by 0 to 57 ms. An earlier bag-wide estimate, optical flow correlated with the gyro, had given about -98 ms. That number probably contained the fixed hardware latency plus whatever offset that session's anchor happened to add. This is an inference, and it shows why a number from one session should not be reused.
- **A fix at the source.** Stamping each frame from the kernel's start-of-frame buffer time removed the anchor. The arrival-minus-stamp time then varied by only 0.17 ms across three driver restarts.
- **A latency that follows the camera settings.** With on-camera frame averaging on, the shake fit gave 65.9 ms. With it off, the latency dropped to 33 ms, about one trigger period. Each number came from repeated trials. The latency belongs to a configuration, not to a camera.
- **An independent confirmation.** After the 33 ms was removed from the stamps, a Kalibr camera-IMU solve found a residual time offset of only -1.8 to -2.6 ms (next section).

### Another way: film a clock
The second method does not need an IMU. It is a standard practice and is not part of the FireSense workflow. Show something that changes quickly and reads out its own time, film it, and compare what the image shows to the stamp.

- **A millisecond counter on a screen.** Display a running counter, from a program that reads the same clock as the camera stamps. Photograph the screen with the camera. The latency is the stamp minus the counter value in the image. A 60 Hz monitor updates every 16.7 ms and adds latency of its own, so the absolute number is only good to about one refresh period. A 144 Hz or faster monitor helps.
- **An LED counter.** A microcontroller that drives a row of LEDs as a binary counter of milliseconds reads out to 1 ms, without the display latency. The exposure must be shorter than a counter step, or the digits blur. For an absolute latency, the microcontroller should be tied to the same clock as the camera, for example through the trigger line.
- **The inter-camera offset does not need the absolute time.** Film the same screen with both cameras. The difference of the two readings, minus the difference of the two stamps, is the inter-camera offset, and the display's own latency cancels. This is the easiest way to measure a stereo offset to a few milliseconds without a trigger line.
- A rolling shutter shows up as a skew or a tear in the readout, because lower rows were exposed later. Use it to see the readout time directly.

### Cameras with a shared trigger
For a triggered stereo pair, run the shake fit on each camera against the same gyro. The difference of the two latencies is the inter-camera offset. Compare it with the stamp offset: FireSense required the right-minus-left stamp offset to be at most 0.32 ms, and the image-motion correlation to peak at zero frame lag, before it would pair frames by trigger order. See [Verify synchronization](#verify-synchronization) above. A fixed offset in the stamps is not enough: if the two cameras are exactly one trigger period apart, the offset is stable but wrong.

### Record the result, and apply it once
- **Fix it at the source if possible.** Stamp the frame at the earliest reliable point, for example the kernel's start-of-frame time or the hardware trigger, not the time at which a user program got around to reading it.
- **Keep the raw times and declare the correction.** FireSense recordings keep the raw receive times. The payload configuration declares each camera's latency, the stamp reference it applies to, the method, the date, and the trials it came from. The export subtracts it and records what it subtracted. An export refuses a declaration made for a different stamp reference. Applying a correction in two places, or in none, is a common source of errors.
- **Apply it in one place that you can name.** In a ROS 2 stack there are three natural places. The first is the driver, by stamping at the earliest reliable point. The second is the export, by subtracting the declared latency from `header.stamp` when the data are converted for another tool (shown [below](#convert-the-bag-for-kalibr), which is how FireSense prepares its Kalibr bags). The third is a consumer with a camera time-offset parameter, such as a visual-inertial odometry node. A node that republishes images with a shifted `header.stamp` also works, but then `header.stamp` and bag time disagree on purpose, so write that down. On the synthetic bag, exporting with a 39.5 ms correction and re-running the shake fit on the exported bag gave -0.0 ms, with the two halves of the recording at -0.2 and +0.2 ms.
- **Re-measure whenever the configuration changes.** A new frame rate, an exposure or averaging mode, a different cable or USB hub, or a new driver are all reasons to measure again. A declaration should say what it is valid for.
- **Verify the stamps downstream.** The next section gives an independent estimate.

## Camera-IMU calibration with Kalibr
A camera-IMU calibration finds two things: the rigid transform between the camera and the IMU, and the time offset between their stamps. [Kalibr](https://github.com/ethz-asl/kalibr) from ETH Zurich is the standard open-source tool for it. It fits a continuous-time spline to the motion while the rig moves in front of a fixed target, and compares what the camera sees with what the gyro and accelerometer measured. The existing [IMU-Camera Calibration using Kalibr](/wiki/sensing/camera-imu-calibration/) page has a walk-through with the older CDE package and a Pixhawk and ZED camera. This section adds how to bring in intrinsics from mrcal, how to prepare the other inputs, and, in keeping with this page, how to tell whether the answer is good. Kalibr itself is a ROS 1 program, so on a ROS 2 robot most of the work is plumbing: converting the bag, running the container, and carrying the result back into ROS 2. The tweaks below come from FireSense's setup, which runs Kalibr that way, and are marked where they come from reading the Kalibr sources instead of from a run.

![Workflow for a Kalibr camera-IMU calibration from a ROS 2 stack: camera intrinsics, IMU noise, target and stamps feed a recorded ROS 2 bag, which is exported to a ROS 1 bag and run through Kalibr in Docker, then residuals, repeat runs, time shift and CAD comparison judge the result, and the transform goes back into ROS 2](/assets/images/sensing/kalibr-camera-imu-workflow.png)
*From a ROS 2 recording to a transform on tf2. Blue is ROS 2, orange runs ROS 1 inside Docker, and the four yellow checks decide whether to accept the result.*

### Kalibr and ROS 2: what to expect
Upstream Kalibr ([ethz-asl/kalibr](https://github.com/ethz-asl/kalibr)) is a ROS 1 (Noetic) toolbox and reads only ROS 1 bag files. There are three ways to deal with that on a ROS 2 robot:

| Approach | Notes |
| --- | --- |
| Upstream Kalibr in Docker, with the bag converted to ROS 1 | What the [Kalibr wiki page for ROS 2 users](https://github.com/ethz-asl/kalibr/wiki/ROS2-Calibration-Using-Kalibr) recommends, and what FireSense does. ROS 1 stays out of the robot's environment. |
| A ROS 2 port of Kalibr | At the time of writing, the README of Kalibr2 (Toyota Research Institute) lists multi-camera calibration only, and a community Humble port, `kalibr_ros2`, lists a camera-IMU tool. Neither was run for this page. Check what a port supports before relying on it. |
| ROS 1 installed on the host | Works, but a shell that mixes ROS 1 and ROS 2 environments is a common source of confusing errors. |

**From FireSense's setup.** The team first considered a ROS 2 rewrite of Kalibr, found that it ported only the multi-camera calibration and had no camera-IMU solve, and chose upstream Kalibr on ROS 1 Noetic in a Docker image built from a pinned commit. The calibration project stays free of ROS. It converts a recording into a ROS 1 bag with `rosbags`, subtracts the declared camera latency from the stamps while doing so, and calls Kalibr in the container from the desktop, the same way it calls mrcal. The image ID and the Kalibr commit are stored with each result. Kalibr cannot represent the mrcal lens model, so it was given a compatibility model (pinhole with equidistant distortion) that it held fixed and never re-solved. The team ran one solve per recording and combined them with a robust mean. It deployed a transform composed from other calibrations and used Kalibr as an independent check on its rotation and time shift.

#### Build the image once
```bash
git clone https://github.com/ethz-asl/kalibr.git
cd kalibr
git rev-parse HEAD                                   # note the commit, and check out a fixed one
docker build -t kalibr -f Dockerfile_ros1_20_04 .
```

The Kalibr documentation then starts the container interactively. When you drive it from a script, one detail of the Dockerfile matters (inferred from reading it, because it was not built for this page): its `ENTRYPOINT` is a shell-form command that exports `KALIBR_MANUAL_FOCAL_LENGTH_INIT=1`, changes to the catkin workspace (`/catkin_ws`), and starts an interactive `bash`. Arguments after the image name are ignored. Use `docker run -it` for interactive work, or override the entrypoint and set the variable yourself for a one-shot run, as in [Run it](#run-it). Tag the image with the Kalibr commit, as FireSense does, so that a result can be traced to the exact tool.

### Input 1: camera intrinsics
Kalibr's camera-IMU tool does not fit the intrinsics. It takes them as given from a `camchain.yaml`, so an error in the intrinsics goes straight into the reprojection residuals and can bias the extrinsics. There are two ways to get one.

**Option A: let Kalibr fit them** with `kalibr_calibrate_cameras`, using the same target and a bag in which the camera is held still and the board is moved. Record at about 4 Hz, or pass `--bag-freq`, to avoid redundant images.

```bash
# inside the container (ROS 1)
rosrun kalibr kalibr_calibrate_cameras \
    --bag /data/cam_calib.bag --topics /cam0/image_raw \
    --models pinhole-equi --target /data/aprilgrid.yaml --bag-freq 4.0
```

It writes `<bag>-camchain.yaml`, a PDF report, and a text summary next to the bag. The `--models` argument takes a projection model and a distortion model, such as `pinhole-radtan`, `pinhole-equi`, `pinhole-fov`, `omni-none`, `omni-radtan`, `eucm-none`, or `ds-none`. The double sphere (`ds-none`) and the extended unified (`eucm-none`) models are the ones intended for wide fields of view.

**Option B: bring in your mrcal calibration.** Only part of mrcal's models map to Kalibr's.

| mrcal lens model | Kalibr equivalent |
| --- | --- |
| `LENSMODEL_PINHOLE` | `pinhole`, distortion `none` |
| `LENSMODEL_OPENCV4` | `pinhole`, distortion `radtan` (the coefficient order `k1 k2 p1 p2` is the same) |
| `LENSMODEL_OPENCV5` to `OPENCV12`, `SPLINED_STEREOGRAPHIC` | none |

A model with more terms must be refit to `LENSMODEL_OPENCV4`, which loses accuracy toward the image edge. Use the default mode of `mrcal-convert-lensmodel`, which re-runs the original optimization with the new lens model, and look at what the simpler model gives up:

```bash
mrcal-convert-lensmodel LENSMODEL_OPENCV4 cam.cameramodel      # writes cam-LENSMODEL_OPENCV4.cameramodel
```

mrcal has a converter, `mrcal-to-kalibr`, but the version used for this page (2.5.2) wrote a corrupted `distortion_coeffs` line. The coefficients came out as a string of characters. That is a good reminder to read every converted file. Write the camchain yourself from the OPENCV4 or pinhole parameters: the four focal and principal-point values, the four radtan coefficients in the order `k1 k2 p1 p2` (empty for pinhole), the resolution, and a `rostopic:` line for each camera. Then check the numbers. Re-project a grid of rays with OpenCV's radtan model, using the written parameters, and compare with mrcal's own projection. The difference should be a small fraction of a pixel. Also report how far the `OPENCV4` model is from the model it was fitted to, in rings around the image center.


On the synthetic 130-degree lens used for the figures on this page, the report was:

```
cam0: max |OpenCV radtan(written numbers) - mrcal| = 6.01e-08 px on 375 rays
cam0: OPENCV4 vs original within 25% of the half-diagonal: median 0.21 px, 95% 0.54 px, max 0.64 px
cam0: OPENCV4 vs original within 50% of the half-diagonal: median 0.53 px, 95% 23.09 px, max >1000 px
cam0: OPENCV4 vs original within 75% of the half-diagonal: median 0.67 px, 95% >1000 px, max >1000 px
```

The written numbers match mrcal exactly, but a four-term model represents only the center of a very wide lens. If the target is seen only in the central part of the image during the camera-IMU recording, the converted model is fine. If it is seen farther out, use Option A with a model for wide lenses. Either way, the report from Kalibr is the test: if the reprojection errors in the outer image look structured, the intrinsics are the problem.

If you use both options on the same camera, you have an extra check. Compare the two intrinsics by their projection, as in the cross-validation section, and not by their parameters.

### Input 2: IMU noise parameters
Kalibr weights the gyro and accelerometer errors by the noise parameters, so they matter. The IMU file holds four numbers and the rate:

```yaml
# imu.yaml
accelerometer_noise_density: 1.86e-03   # m/s^2/sqrt(Hz)
accelerometer_random_walk:   4.33e-04   # m/s^3/sqrt(Hz)
gyroscope_noise_density:     1.87e-04   # rad/s/sqrt(Hz)
gyroscope_random_walk:       2.66e-05   # rad/s^2/sqrt(Hz)
rostopic:                    /imu0
update_rate:                 200.0      # Hz, the real rate of the topic
```

(The values are the example from the Kalibr documentation.)

- **Measure them.** Datasheet values are often optimistic or given for different bandwidth. The Kalibr documentation recommends the Allan deviation, for example with the [allan_variance_ros](https://github.com/ori-drs/allan_variance_ros) package, which can write an `imu.yaml`. Record at least 3 hours with the IMU at rest on a damped surface, convert the bag, and in a ROS 1 container run `rosrun allan_variance_ros allan_variance <folder with bag> <config>`, and then `rosrun allan_variance_ros analysis.py --data allan_variance.csv`. Check that the recording is long enough to reach the random-walk region of the curve. `allan_variance_ros` is a ROS 1 package, so it needs the same bag conversion as Kalibr. FireSense instead computes the overlapping Allan deviation in its own Python code from a static recording, and writes the Kalibr IMU file with the inflation factor recorded next to it.
- **Inflate them for the calibration.** Real IMUs on real robots are noisier than their resting Allan deviation, because of vibration, bias drift with temperature, and the model's simplifications. FireSense keeps the measured values uninflated in its noise model, and writes a separate Kalibr file with an inflation factor, 10 by default, so that the factor is never mistaken for the IMU's true noise.
- **Say when a value is a stand-in.** FireSense's first camera-IMU solves used the factory values of the IMU's SDK, because the 3-hour session had not yet been recorded, and the report said so. A stand-in is fine for a first pass if the report is labeled that way.
- **Do not subsample the IMU stream** to change `update_rate`. The Kalibr noise-model page points out that the white-noise density scales with the sample rate only when an ideal low-pass filter was applied before decimation.

### Input 3: the target
An Aprilgrid is recommended for camera-IMU calibration, because it allows partial views and its pose has no flips, which a chessboard or circle grid can have. The YAML describes the printed target:

```yaml
# aprilgrid.yaml
target_type: 'aprilgrid'
tagCols: 6
tagRows: 6
tagSize: 0.088        # edge to edge of one tag [m]
tagSpacing: 0.3       # gap between tags as a ratio of tagSize
```

`kalibr_create_target_pdf --type apriltag --nx 6 --ny 6 --tsize 0.088 --tspace 0.3` creates a printable target. Measure the printed tags with a ruler, because printers scale the output. A wrong `tagSize` rescales the translation and the lever arm. Mount the target on a rigid plate, keep a white margin around it, and hide all other AprilTags in the scene.

### Record the bag
The camera-IMU calibration is the opposite of the intrinsics calibration. The target stays fixed and the sensor rig moves.

- Camera at about 20 Hz and IMU at 200 Hz or more worked well in the Kalibr documentation. Use grayscale images.
- Move the rig through all six degrees of freedom: rotate about all three axes and translate along all three, for about 60 seconds, keeping the target in view. Smooth, varied motion with some quick turns works better than a single sweep.
- Avoid shocks, especially when you pick up and put down the rig at the start and end.
- Use good, even light and a short exposure to avoid motion blur. A blurred image gives a corner position that lags the true position and looks like a time offset.
- Make sure that the stamps of all sensors are low-jitter and come from the same clock. Run the checks from the previous section.
- Record three or more separate bags. You will use them to measure repeatability below.

```bash
ros2 bag record --storage mcap -o calib_01 /cam0/image_raw /imu0
```

Record one bag per session and keep the original: the conversion below makes a ROS 1 copy and never modifies it. The topic names you record are the names Kalibr will look for. Kalibr finds its data through the `rostopic:` line in the camchain and IMU YAML files, so there is no need to rename topics in the bag if the YAML says `/cam0/image_raw` and `/imu0`.

### Convert the bag for Kalibr
Kalibr reads ROS 1 bags only, so convert the ROS 2 bag and keep just the camera and IMU topics:

```bash
pip install rosbags
rosbags-convert --src calib_01 --dst calib_01.bag --include-topic /cam0/image_raw /imu0
```

Details from the `rosbags` documentation and its `--help` (version 0.11), and from tests on the synthetic bag:

- **The syntax changed.** Current versions require `--src`. The older form on the Kalibr wiki, `rosbags-convert <folder> --dst ...`, fails with an error that `--src` is required. A `.bag` destination selects the ROS 1 format. `--include-topic`, `--exclude-topic`, `--include-msgtype`, and `--exclude-msgtype` filter what is converted, and exclusions win over inclusions.
- **Standard messages convert.** `sensor_msgs/Image` and `sensor_msgs/Imu` exist in both ROS versions. The converted bag was read back with `rosbags`, which showed that the bag time, `header.stamp`, and data of all 5,690 messages were unchanged, and with the ROS 1 `rosbag` Python library, which showed the standard ROS 1 types and checksums for both topics.
- **Custom messages are the usual problem.** Messages that exist only in ROS 2, or in your own message packages, cannot be converted without their definitions. Leave those topics out with `--include-topic`. mcap bags carry their message definitions. sqlite3 bags do not, so name the distribution with `--src-typestore ros2_humble` (or `ros2_jazzy`, and so on). Custom messages were not tested for this page.
- **`header.seq` does not exist in ROS 2.** The ROS 1 header has a sequence number, and the converter writes zeros. Kalibr's Python readers do not use it (checked by reading them).
- **Image encodings.** Prefer `mono8`. Kalibr's reader also accepts `mono16`, `16UC1`, `8UC1`, `8UC3`, `bgr8`, `rgb8`, `bgra8`, and the Bayer encodings. Compressed images (`image_raw/compressed`) are a different message type and are not what these tools read, so record the raw topic.

`rosbags-convert` copies stamps as they are. When you need more control, write the ROS 1 bag yourself with `rosbags`: keep only the Image and Imu topics you name, optionally rename them, fill the ROS 1 `header.seq` field (ROS 2 messages do not have it), and optionally subtract a measured camera stamp latency from `header.stamp` while exporting, so the correction is applied once and in one place (see [Record the result, and apply it once](#record-the-result-and-apply-it-once)). Keep the original bag untouched, and keep the ROS 1 record time of each message as the original receive time. Kalibr orders its data by `header.stamp`.


**Image rate.** The Kalibr documentation recommends a camera at about 20 Hz and an IMU at 200 Hz or more. If the camera runs faster, there is no need to drop frames in the bag. `--bag-freq 20` in `kalibr_calibrate_imu_camera` limits how often it extracts the target, and the IMU is always read at its full rate. Do not decimate the IMU.

**If the bag cannot be converted.** Extract the frames and the IMU samples as plain files and let Kalibr build the bag. Write `dataset-dir/cam0/<stamp_ns>.png` and `dataset-dir/imu0.csv` with the columns `timestamp,omega_x,omega_y,omega_z,alpha_x,alpha_y,alpha_z` (nanoseconds, rad/s, m/s²). Run the bag creator inside the container:

```bash
# inside the container (ROS 1)
kalibr_bagcreater --folder /data/dataset-dir/. --output-bag /data/calib_01.bag
```

The bag creator writes the topics `/cam0/image_raw` and `/imu0`, named after the folder and the CSV file. It reads every image as 8-bit grayscale, and it uses the file stamp as both the header stamp and the bag time. `--layout stamp` names the files by `header.stamp`, so a declared latency is not applied on this path. Subtract it from the file names and the CSV first if you have one.

**Timestamp gotchas after conversion.**

- Kalibr orders and uses `header.stamp`. The bag record time is read only when `--perform-synchronization` is given. That option runs a clock-synchronization estimate (Zhang et al.) that maps each sensor's header stamps onto the bag's receive-time clock, which can help when a sensor stamps with its own drifting clock. It is off by default. From reading the reader code, it also pulls the stamps back toward the receive clock, so it would undo a latency correction applied at export. Do not combine the two (inferred, not run).
- Camera and IMU stamps must be on one clock before they get to Kalibr. Its time offset starts from a gyro cross-correlation prior and the optimization may then move it by at most `--timeoffset-padding` (0.03 s by default), so remove any large constant offset between the clocks first.
- `timeshift_cam_imu` is what remains after the stamps you gave Kalibr. If you subtracted a declared latency at export, the shift should come out near zero, and the total camera delay is the declared latency plus the shift.


### Run it
The Kalibr documentation uses an interactive container with X forwarding, which is needed to see the target extraction and the report on screen:

```bash
FOLDER=/path/to/your/data/on/host        # calib_01.bag, camchain.yaml, imu.yaml, aprilgrid.yaml
xhost +local:root
docker run -it -e "DISPLAY" -e "QT_X11_NO_MITSHM=1" \
    -v "/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    -v "$FOLDER:/data" kalibr
# inside the container (ROS 1)
source devel/setup.bash
rosrun kalibr kalibr_calibrate_imu_camera \
    --bag /data/calib_01.bag \
    --cam /data/camchain.yaml \
    --imu /data/imu.yaml \
    --target /data/aprilgrid.yaml \
    --imu-models calibrated
```

On a computer without a display, or from a script, run it as one command. This form was composed from the Dockerfile and the option list of `kalibr_calibrate_imu_camera`, and was not run for this page:

```bash
docker run --rm -v "$FOLDER:/data" -e KALIBR_MANUAL_FOCAL_LENGTH_INIT=1 \
    --entrypoint /bin/bash kalibr -c '
  source /catkin_ws/devel/setup.bash &&
  rosrun kalibr kalibr_calibrate_imu_camera \
    --bag /data/calib_01.bag --cam /data/camchain.yaml --imu /data/imu.yaml \
    --target /data/aprilgrid.yaml --imu-models calibrated \
    --bag-freq 20 --dont-show-report'
```

- `--dont-show-report` writes the PDF without opening it, so no display is needed. `--show-extraction` opens image windows, so it needs the X forwarding above.
- The container runs as root, so the output files in `$FOLDER` are owned by root. Change their owner before editing them.
- `rosrun`, `catkin`, and `/catkin_ws` appear only inside the container. Nothing on the robot needs them.

Time calibration is on by default. `--no-time-calibration` turns it off. Useful options, all listed by `--help`, are `--bag-from-to START END` to skip the first and last seconds of the bag, `--show-extraction` to look at the target detection, `--timeoffset-padding` (default 0.03 s) for the range in which the offset may move during the optimization, `--max-iter`, `--recover-covariance`, and `--dont-show-report`. Run once with `--show-extraction` first, to confirm that the tags are detected and that the sizes are right.

Kalibr first estimates a time-shift prior with the same idea as the shake trick above: it fits a spline to the camera poses, computes the angular-rate magnitude, and cross-correlates it with the gyro magnitude. This prior has the resolution of one IMU sample. The batch optimization then refines it. The calibration writes these files:

- `<bag>-report-imucam.pdf` with all of the plots,
- `<bag>-results-imucam.txt`, a summary with the reprojection, gyroscope and accelerometer errors and the result,
- `<bag>-camchain-imucam.yaml`, your input camchain with `T_cam_imu` (the transform from the IMU to the camera coordinates) and `timeshift_cam_imu` added, and `<bag>-imu.yaml`, the IMU file as the solver left it,

The files are written next to the bag, with the bag's path, minus the extension, as the prefix: `/data/calib_01-camchain-imucam.yaml` for `--bag /data/calib_01.bag`. This is the naming in the current Kalibr source. Older documentation shows `camchain-imucam-<bag>.yaml`, so check the names your version writes.

The shift is defined as `t_imu = t_cam + timeshift_cam_imu`, in seconds. If the camera stamps are late by `L` and nothing has been corrected, the shift is about `-L`. If you have already removed a measured latency from the stamps, the shift should be near zero. Compare the sign with the shake-fit output, which prints the same value as `Kalibr-style timeshift`.

### Judge the result
Like every other calibration on this page, the Kalibr solve prints numbers whether or not they are trustworthy. These are the checks to run.

- **Look at the IMU timestamps in the report.** The report plots the sample interval of the IMU. Bursts or large gaps mean the stamps are bad. Fix this first.
- **Reprojection errors.** In the report, the corner reprojection errors should be centered on zero, with no pattern or large clusters toward one side of the image, and an RMS of about a pixel or less. Structure here means intrinsics or target-size errors. Compare it with the residuals from the intrinsics calibration.
- **Gyroscope and accelerometer errors.** The error plots show the IMU residuals together with dashed 3-sigma bounds, which come from your noise densities. Most samples should be inside the bounds. A gyro error that is mostly outside means the noise values are too small, the IMU data and images are not aligned in time, or the IMU model is wrong. An accelerometer error that is much too large can mean a bad gravity direction estimate from too little rotation.
- **Repeatability.** Run the calibration on three or more separate bags and compare the results. This is the cross-validation of this section. For each run, read `T_cam_imu` and `timeshift_cam_imu` from the result YAML, compute the rotation and translation of each run from the average of all runs, and print the time shift. Optionally compare the average with a 4-by-4 `T_cam_imu` from CAD.

- **A plausible time shift.** After the known latency is removed, the shift should be small and the same from run to run. FireSense measured -1.8 to -2.6 ms after removing 33 ms. Compare it with the shake fit above. Two independent methods that agree within a couple of milliseconds are much stronger evidence than either alone. A shift that sits at the `--timeoffset-padding` limit is a failed fit, not a measurement.
- **Compare with something you know.** Rotation is usually the more reliable part of the extrinsic: compare it with CAD. Compare the translation too, but trust it less. FireSense found that with hand-held excitation, the Kalibr translation was off by 23 to 30 mm from the IMU position given in the IMU's factory calibration, even though its rotation agreed with the assembly chain to 0.57 degrees. Hand-held motion does not excite the lever arm strongly. The team deployed the rotation, kept the translation from the assembly chain, and reported Kalibr's translation as a check only. If you need the lever arm, add sharp rotations about all axes, and ask Kalibr for the covariance with `--recover-covariance`.
- **Check the end result.** Run your visual-inertial odometry or a short test with the new extrinsics and time offset, and compare it with a run without them.

For reference, FireSense gated its camera-IMU result on three recordings, with a rotation spread of at most 0.3 degrees and a robustly averaged time shift within ±5 ms. Its measured spread was 0.14 degrees. These thresholds were chosen for that rig and use case, so pick your own from what your application needs, and write them down before the run.

Common symptoms and their usual causes:

| Symptom | Likely cause |
| --- | --- |
| Optimization fails or ends in a large error right away | Wrong tag size or spacing, wrong topic names, swapped camera and IMU frames, or the images and IMU do not overlap in time |
| Large time shift, different in every run | Variable latency in the driver, jitter, or a different clock for each sensor |
| Time shift at the padding limit | Latency larger than expected, or too little rotation in the recording |
| `T_cam_imu` differs a lot between runs | Too little excitation, motion blur, noise values that are too small, or intrinsics that are wrong in the region the target visits |
| Gyro errors mostly outside the bounds | Noise parameters too optimistic, IMU stream subsampled or filtered, or a timing problem |
| Translation does not match CAD but rotation does | Not enough rotation about all axes to observe the lever arm |

### Bring the result back into ROS 2
Kalibr's answer is a YAML file, and the robot needs transforms. Two details are easy to get wrong.

- **Publish the inverse.** Kalibr's `T_cam_imu` maps points from IMU coordinates into camera coordinates, `p_cam = T_cam_imu p_imu`. A tf2 transform from a parent to a child frame is the pose of the child in the parent, so with the IMU as parent and the camera as child, the transform to publish is the inverse of `T_cam_imu`. Publishing `T_cam_imu` directly puts the camera at the wrong position with the wrong rotation, which is why the lever-arm check below matters. Check that `T_cam_imu` times its inverse is the identity, and that the quaternion reproduces the rotation matrix, then publish:

```bash
ros2 run tf2_ros static_transform_publisher --x 0.005759 --y 0.054516 --z -0.008678 \
  --qx -0.0093909 --qy 0.0215806 --qz -0.7070332 --qw 0.7067886 \
  --frame-id imu_link --child-frame-id cam0_optical_frame
```

The same arguments go into a launch file as a `tf2_ros` `static_transform_publisher` node, or into a URDF fixed joint (`origin xyz` and `rpy`). The numbers above came from the synthetic result file used on this page: a lever arm of 55.5 mm and a rotation of 90.05 degrees, and the quaternion matched an independent computation with SciPy.

- **Use the optical frame.** Kalibr's camera frame has z forward, x right, and y down. That is the ROS optical-frame convention, not the `camera_link` convention (x forward). If your robot description has both frames, attach the result to the optical frame or compose it with the fixed optical-to-link rotation.
- **Check it on the robot.** After publishing, `ros2 run tf2_ros tf2_echo imu_link cam0_optical_frame` should print the lever arm in the IMU frame. Compare its length with a tape measure and its rotation with CAD. Rotation is the more reliable part, as discussed above.
- **The time shift is not a transform.** `timeshift_cam_imu` follows `t_imu = t_cam + shift`. Apply it to the camera stamps, or to the time-offset parameter of the consumer, and expect the sign convention of that consumer to differ. The way to be sure is to apply it and run Kalibr again: the new shift should be near zero. FireSense used the shift as a check against a bound of plus or minus 5 ms.

FireSense publishes its rig transforms from a launch file that reads the deployed calibration files at start-up, and not from numbers typed into the source tree.

## Using the calibration downstream
- **Export a ROS 2 `camera_info` file.** Image-pipeline nodes (`camera_info_manager`, `image_proc`, AprilTag and odometry nodes) read a `camera_calibration_parsers` YAML file, and not a `.cameramodel`. Write one for the lens models that ROS can represent, and refuse the others:

  | mrcal lens model | ROS `distortion_model` and coefficients |
  | --- | --- |
  | `LENSMODEL_PINHOLE` | `plumb_bob`, five zeros |
  | `LENSMODEL_OPENCV4` (`k1 k2 p1 p2`) | `plumb_bob`, with `k3 = 0` appended |
  | `LENSMODEL_OPENCV5` | `plumb_bob` |
  | `LENSMODEL_OPENCV8` (`k1 k2 p1 p2 k3 k4 k5 k6`) | `rational_polynomial`, eight coefficients |
  | splined models | none. Refit with `mrcal-convert-lensmodel` and look at what the simpler model gives up |

  The file has `image_width`, `image_height`, `camera_name`, `camera_matrix`, `distortion_model`, `distortion_coefficients`, an identity `rectification_matrix`, and a 3-by-4 `projection_matrix`. Give it to the driver (`camera_info_url: file:///home/user/calib/cam0_info.yaml`, for drivers that use `camera_info_manager`) and the same numbers reach `image_proc`. Check the numbers by re-projecting a grid of rays with OpenCV, which is what the image pipeline uses, from the written values, and comparing with mrcal: the difference was 6e-8 px for `OPENCV4` and 9e-9 px for `OPENCV8` on the synthetic models. `mrcal-from-ros` reads the file back: `OPENCV4` returns as `OPENCV5` with `k3 = 0`, because `plumb_bob` has five coefficients, and `OPENCV8` returns unchanged. `mrcal-from-ros` reads this file format, and not the output of `ros2 topic echo`, which prints the message fields (`k`, `d`, `p`) in a different layout.

- **Converting between models is always approximate.** mrcal also provides `mrcal-from-kalibr`, `mrcal-from-cahvor`, and `mrcal-to-cahvor`, and `mrcal-to-kalibr` (read its output, see the [Kalibr section](#input-1-camera-intrinsics)). `mrcal-convert-lensmodel` can refit a model with a different lens model. For example, `mrcal-convert-lensmodel LENSMODEL_OPENCV8 cam.cameramodel` re-runs the original optimization with an OpenCV model and reports the RMS of the new fit, which is the preferred mode because it reuses the original data and therefore respects where the data are reliable. The `--sampled` mode fits a new model to the old model's projections instead, which works for models that mrcal did not produce, but it needs care (`--radius`, `--where`, two `--distance` values when extrinsics are fitted) and can fail outright for models with a small valid region, so read its console output and use `--viz`. Judge any conversion against the **native uncertainty**, not against zero. The FireSense pipeline, for instance, uses the simpler ROS `plumb_bob` model only if its difference from the native model stays within 25 percent of the native uncertainty over at least 95 percent of the valid region at 1 m, 3 m, and 10 m, and otherwise falls back to `rational_polynomial`.
- **Publish the camera-IMU transform from the calibration** and not from numbers typed into a launch file, as described in [Bring the result back into ROS 2](#bring-the-result-back-into-ros-2).
- **Publish camera info that describes the images you publish.** FireSense found that a live node was publishing the raw camera's intrinsic matrix together with rectified images, which gave a focal length of 417 px against a rectified-image focal length of 356 px, a 17 percent error that a downstream visual odometry system would have used. After rectification, the published matrix must be the rectified one, with zero distortion.
- **Check the whole path.** The FireSense team compared OpenCV's undistortion maps, computed from its exported files, with mrcal's own maps and found a 95th-percentile difference of 0.004 px on the left camera and 0.007 px on the right. This kind of end-to-end comparison finds bugs in the glue code, which is where many calibrations are actually broken.
- **Version and deploy deliberately.** Keep the calibration files, the corners file, the images or their hashes, and the command line together, and record checksums when you copy the files to the robot.

## A reproducible workflow
### Repository layout
```
calibration/
  data/<session>/        the ROS 2 bag as recorded (mcap), never edited
  runs/<timestamp>/      one folder per run, never overwritten
    corners.vnl  full/  A/  B/  plots/  crossval.txt  versions.txt
```

Never overwrite a run. Make a new directory for every calibration, so that any deployed calibration can be traced back to its data, command, and validation evidence.

### A one-command run
A short shell driver is enough to make the validation habitual. For each run it should: copy the corners file into a new `runs/<timestamp>/` directory, run `mrcal-calibrate-cameras` on the full set, split the corners into two independent halves as in [Cross-validation](#52-cross-validation-would-a-repeat-calibration-agree), calibrate each half into `A/` and `B/`, write a short numeric summary of the projection difference against the two uncertainties, and write the three standard plots (`mrcal-show-projection-uncertainty`, `mrcal-show-projection-diff`, `mrcal-show-residuals --directions`) with `--hardcopy`. Record the mrcal version and a checksum of the corners file in `versions.txt`. Parameterize the lens model, focal length, image size, and board settings, and never overwrite a previous run.

### Try it without hardware
The figures and the numeric examples on this page come from two synthetic datasets, so every command can be tried without a camera, and the ground truth is known.

The first is a 10 by 10 chessboard observed 100 times by a wide-angle `LENSMODEL_OPENCV8` camera (1280 by 720, f about 450 px) with 0.3 px of Gaussian corner noise. The corners are written in mrgingham's `filename x y level` format. Running `mrcal-calibrate-cameras` and the validation steps of this page on that file, once with `LENSMODEL_OPENCV4` and once with `LENSMODEL_OPENCV8`, reproduces the cross-validation table and the uncertainty and residual figures. Both solves report an RMS of 0.3 px. The numbers on this page came from one random seed, so yours will differ slightly.

The second is a hand-shake recording: 690 frames of a textured plane at 30 Hz and 5,000 IMU samples at 200 Hz, with the camera stamps 40 ms late. Written as a ROS 2 bag (`mcap` or `sqlite3`), it has a recorder delay of 2 to 8 ms for images and 0.2 to 1 ms for IMU samples added to the bag time, as a real system would. Walking that bag for stamp statistics reproduces the interval table above. Extracting the images and IMU by `header.stamp` and running the shake fit recovers about 39.5 ms. Extracting by bag time recovers 43.9 ms. Converting to a ROS 1 bag with `rosbags-convert` keeps every stamp and payload, and subtracting the 39.5 ms at export, then running the shake fit again, gives a latency of about 0 ms. Kalibr itself was not run on these bags, because it needs the ROS 1 Docker image.

## Summary
- A small RMS reprojection error does not mean that a calibration is good. It can be improved by discarding data, hides model errors behind outlier rejection, and says nothing about regions without data.
- Plan the data capture around the uncertainty plots: rigid chessboard, locked lens, still and synchronized capture, close-ups, tilt, and coverage of the image edges. Count capture positions, not frames.
- Prefer a rich lens model, and choose the simplest one that validates on held-out data. Check the spline settings with `mrcal-show-splined-model-correction`.
- Always run three checks: projection uncertainty (do we have enough data where it matters), cross-validation of independent solves (does a repeat agree within the uncertainty), and residuals (any pattern is a model error).
- Compare projections, not parameters, and compare with something outside the solve: a known distance, the physical baseline, or another calibration.
- For stereo, verify synchronization first and check the baseline, the rectified geometry, and the epipolar alignment.
- Measure timestamp latency, do not assume it. Shake the camera in front of a textured scene, fit the image motion to the gyro, and scan the latency for the smallest residual. Check that the minimum is sharp, that the two halves of the recording agree, and that repeated trials agree to a millisecond or two. Declare the latency with the stamp reference and the configuration it is valid for, and apply it once.
- For camera-IMU calibration with Kalibr, feed it good intrinsics, measured IMU noise, and a measured target size, record three or more bags that excite all axes, and judge the result by its residuals, the repeatability of `T_cam_imu`, a small and stable time shift, and a comparison with CAD. Treat the rotation as more reliable than the translation.
- Record the raw image topic in ROS 2 (`ros2 bag record --storage mcap`), extract frames with a script that reads the bag, and calibrate with `header.stamp`, which is the driver's time. Bag time is when the recorder received the message, and using it biases a latency fit by the recorder's delay. Export the result as a `camera_info` file for the image pipeline.
- Kalibr is ROS 1. Convert the ROS 2 bag with `rosbags`, run Kalibr in a Docker image, and bring the result back as a static transform. Publish the inverse of `T_cam_imu`, and treat the time shift as a stamp correction, not as part of the transform.
- Keep the evidence with the calibration: data, commands, versions, and the validation output.

## See Also:
- [Camera Calibration](/wiki/sensing/camera-calibration/) - overview of intrinsic and extrinsic calibration and other tools.
- [IMU-Camera Calibration using Kalibr](/wiki/sensing/camera-imu-calibration/) - a walk-through of Kalibr with a Pixhawk and a ZED camera, using the older CDE package.
- [Stereo Vision in OpenCV](/wiki/sensing/opencv-stereo/) - stereo processing with OpenCV.
- [Fiducial Markers](/wiki/sensing/fiducial-markers/) - markers that can serve as calibration targets, with their limits.
- [Perception via Thermal Imaging](/wiki/sensing/thermal-perception/) - calibration considerations for thermal cameras.
- [Reducing Sensor Noise in Thermal or Visual Imaging sensors](/wiki/sensing/sensor-noise/) - noise sources that affect corner detection.
- [ROS2 Humble Intra-Process Communication Bag Recorder](/wiki/tools/ros2-humble-ipc-recorder/) - recording high-bandwidth camera data in ROS 2 without dropping frames.
- [Docker for Robotics](/wiki/tools/docker-for-robotics/) - background on running tools such as Kalibr in containers.

## Further Reading
- [mrcal documentation](https://mrcal.secretsauce.net/) - the full reference, including the tour of mrcal, which works through a real calibration with every diagnostic.
- [How to run a calibration](https://mrcal.secretsauce.net/how-to-calibrate.html) - the procedure this page follows.
- [Projection uncertainty](https://mrcal.secretsauce.net/uncertainty.html) - the derivation of the uncertainty estimate.
- [Differencing](https://mrcal.secretsauce.net/differencing.html) - how projection differences are computed, and why parameters should not be compared.
- [Lens models](https://mrcal.secretsauce.net/lensmodels.html) - details of the OpenCV and splined models.
- [Dense stereo processing](https://mrcal.secretsauce.net/stereo.html) - rectification and matching with `mrcal-stereo`.
- [mrgingham](https://github.com/dkogan/mrgingham) - the chessboard corner detector, with printable boards.
- [Kalibr wiki: Camera-IMU calibration](https://github.com/ethz-asl/kalibr/wiki/camera-imu-calibration) - inputs, options and outputs of `kalibr_calibrate_imu_camera`.
- [Kalibr wiki: Multiple camera calibration](https://github.com/ethz-asl/kalibr/wiki/multiple-camera-calibration), [YAML formats](https://github.com/ethz-asl/kalibr/wiki/yaml-formats), [supported camera models](https://github.com/ethz-asl/kalibr/wiki/supported-models), [calibration targets](https://github.com/ethz-asl/kalibr/wiki/calibration-targets) and [bag format](https://github.com/ethz-asl/kalibr/wiki/bag-format).
- [Kalibr wiki: IMU noise model](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model) - what the noise parameters mean and how to get them.
- [allan_variance_ros](https://github.com/ori-drs/allan_variance_ros) - computes the IMU noise parameters and writes a Kalibr `imu.yaml`.
- [rosbags documentation](https://ternaris.gitlab.io/rosbags/) - the pure-Python reader and writer for ROS 1 and ROS 2 bags, and `rosbags-convert`.
- [rosbag2 README](https://github.com/ros2/rosbag2) - `ros2 bag record` options, storage plugins, and QoS overrides, and the [MCAP guide for ROS 2](https://mcap.dev/guides/getting-started/ros-2).
- [Kalibr wiki: ROS2 Calibration Using Kalibr](https://github.com/ethz-asl/kalibr/wiki/ROS2-Calibration-Using-Kalibr) - the Docker and `rosbags` route for ROS 2 users.
- [Kalibr2](https://github.com/ToyotaResearchInstitute/kalibr) - a ROS 2 port of Kalibr's multi-camera calibration.

## References
- D. Kogan, "mrcal: How to run a calibration," mrcal documentation. [Online]. Available: https://mrcal.secretsauce.net/how-to-calibrate.html
- D. Kogan, "mrcal: Differencing," mrcal documentation. [Online]. Available: https://mrcal.secretsauce.net/differencing.html
- D. Kogan, "mrcal: Lens models," mrcal documentation. [Online]. Available: https://mrcal.secretsauce.net/lensmodels.html
- D. Kogan, "mrcal: Projection uncertainty," mrcal documentation. [Online]. Available: https://mrcal.secretsauce.net/uncertainty.html
- D. Kogan, "mrcal: A tour of mrcal," mrcal documentation. [Online]. Available: https://mrcal.secretsauce.net/tour.html
- D. Kogan, "mrgingham: chessboard corner detector." [Online]. Available: https://github.com/dkogan/mrgingham
- P. Furgale, J. Rehder, and R. Siegwart, "Unified temporal and spatial calibration for multi-sensor systems," in *Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*, Tokyo, Japan, 2013.
- P. Furgale, T. D. Barfoot, and G. Sibley, "Continuous-time batch estimation using temporal basis functions," in *Proc. IEEE Int. Conf. Robotics and Automation (ICRA)*, St. Paul, MN, 2012, pp. 2088-2095.
- ETH Zurich Autonomous Systems Lab, "Kalibr," project repository and wiki. [Online]. Available: https://github.com/ethz-asl/kalibr
- Ternaris, "rosbags: pure-Python rosbag reader and writer," project documentation. [Online]. Available: https://ternaris.gitlab.io/rosbags/
- Open Robotics, "rosbag2: record and replay for ROS 2," project repository. [Online]. Available: https://github.com/ros2/rosbag2
- Toyota Research Institute, "Kalibr2: multi-camera calibration for ROS 2," project repository. [Online]. Available: https://github.com/ToyotaResearchInstitute/kalibr
- FireSense team, "Camera calibration with the mrcal toolchain: README and verification documents," project repository, Carnegie Mellon University, 2026.
