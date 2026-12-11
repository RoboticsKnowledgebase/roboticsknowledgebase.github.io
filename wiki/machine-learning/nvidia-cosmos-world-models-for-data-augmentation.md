---
date: 2026-12-01
title: NVIDIA Cosmos World Models for Perception Data Augmentation
---
NVIDIA Cosmos is a family of openly available world foundation models: video generation models trained to predict how a scene evolves, plus companion models for relighting, controlled style transfer and physical reasoning. This tutorial covers one robotics use of them: generating new lighting for a small, real, labeled image set so that a perception model keeps working under light it never saw. It covers model choice, running the relighting model on one 40 GB GPU, keeping labels valid, and testing the result against classical augmentation.

The worked example comes from a bone-tracking perception project for a surgical robot, where a YOLO11 segmentation model finds plastic knee bone models in [Intel RealSense D405](/wiki/sensing/realsense/) frames. In an offline test with synthetic overexposure (three-seed means at the robot's 0.8 confidence gate), the model trained on real frames found 42% of bones, and adding Cosmos relit frames raised that to 83%, while adding as many classical augmentation variants raised it to 91%. Classical augmentation scored highest, within seed noise of Cosmos.

**When to use this guide:** you already have real, labeled images and need more lighting variety than you captured. First try wide classical photometric augmentation ([Comprehensive guide to albumentations](/wiki/machine-learning/comprehensive-guide-to-albumentations/)). It beat Cosmos in the test below. Consider the Cosmos relighting model for directional or spatially structured light, and budget a 40 GB GPU, about 70 GB of disk, roughly 70 s per frame for five lights, and a check on every output. If you can build the scene in a simulator, start with domain randomization instead (see [Choose a Simulator](/wiki/robotics-project-guide/choose-a-sim/)).
{: .notice--info}

**Scope and last verified: November 2026.** Cosmos 3, released on May 31, 2026 [10], is the current generation. On June 1, 2026, development moved to NVIDIA/Cosmos, and the older nvidia-cosmos repositories now get only limited maintenance [8]. Facts were checked in November 2026, and the experiment ran in September 2026.
{: .notice--warning}

## What "World Model" Means Here
The Cosmos platform paper defines a world foundation model (WFM) as a model that predicts the next video observation of a scene from past observations plus a perturbation, such as a robot action or a text prompt [5]. This differs from model-based reinforcement learning, where a world model is a learned dynamics model that an agent plans with or trains inside (see [A Taxonomy of Reinforcement Learning Algorithms](/wiki/reinforcement-learning/reinforcement-learning-algorithms/)).

Relighting a still frame uses only a narrow part of this: nothing is predicted forward in time, and the model acts as a renderer that keeps geometry and changes lighting, so the original label still fits. The same paper states that current WFMs are not yet dependable simulators of physics, including light interactions [5]. Plausible variety is enough for augmentation, but every generated image needs a check.

## Where Augmentation Fits Among World-Model Uses
The platform paper lists five intended WFM uses, from policy evaluation and planning to synthetic data generation, but includes no empirical results on them [5]. Augmenting real data is the least demanding, since appearance changes while structure stays fixed, and a bad sample can be discarded. Policy evaluation and planning need physically consistent, action-conditioned rollouts.

| Job | Model (checked Nov 2026) | Input to output | GPU memory, as documented | License |
|---|---|---|---|---|
| Relight images or short clips under chosen HDR lighting | Cosmos-Transfer1-DiffusionRenderer (7B inverse + 7B forward) | image or video to G-buffers (per-pixel geometry and material maps) to relit image or video | 16 GB minimum, 48 GB or more recommended [15] | NVIDIA Open Model License, Apache 2.0 code |
| Restyle video under edge, blur, depth or segmentation control | Cosmos-Transfer2.5-2B | text plus up to 4 control videos to video; image mode added Dec 2025 | 65.4 GB [9] | NVIDIA Open Model License |
| Generate a short future clip from an image or video | Cosmos-Predict2.5-2B | text plus image or 5-frame video to about 5 s of 720p video | 32.54 GB [7] | NVIDIA Open Model License |
| Caption and reason about video, for example to screen generated frames | Cosmos-Reason2 (2B, 8B; 32B also released) | text and video to text | 24 GB for 2B, 32 GB for 8B [8] | NVIDIA Open Model License |
| Unified current model: transfer, prediction, forward and inverse dynamics, action policy | Cosmos3-Nano (16B) | text, image, video, audio and actions to image, video, audio, actions or text | 58 GiB BF16; 31 GiB with layer offload and 64 GiB system RAM; 44 GiB FP8 [11] | OpenMDW-1.1 [4], [10] |

Of the models that edit an existing frame while keeping its layout, DiffusionRenderer is the only one built for relighting, and it is the one this guide runs even though Cosmos 3 is newer. Cosmos 3 documents transfer with an MP4 control video as input [4], and still-image input was not verified here.

Published evidence is thin. In simulation, an Isaac Lab [imitation learning](/wiki/machine-learning/imitation-learning/) tutorial reports success under changed light intensity rising from 20% to 62.2% when half of 2,000 demonstrations were Cosmos-Transfer1 variants, while success in the unchanged setting fell from 96.6% to 86.6% [1]. In NVIDIA's own real-robot test, a policy trained on Transfer2.5-augmented images succeeded in 24 of 30 trials, against 5 of 30 with classical photometric augmentation, over 10 scenarios with 3 trials each [14]. Neither tests a perception model, and only [14] has a classical baseline, so the worked example below adds one.

## Practicalities: GPUs, Runtime and Licenses
GPU memory is usually the binding constraint. Transfer2.5 documents 65.4 GB [9], so it needs an 80 GB GPU. Cosmos 3 Nano has a 31 GiB layer-offload profile on paper, but NVIDIA lists no verified GPU for it and warns that transfer needs extra memory [11], and the Cosmos 3 repository lists Nano for RTX Pro 6000, H100 or B200 [4]. Nano on a 40 GB A100 is untested.

DiffusionRenderer also needs about 70 GB of free disk for roughly 56 GB of weights [15]. On a rented A100 40 GB, inverse rendering took about 40 s per frame and each forward render about 6 s, so one GPU covers five lights in about 70 s per frame. The 83 training frames were split across three such machines only for speed, and after about 25 minutes of scripted setup each, rendering took about half an hour. Cost was not metered, but three machines for about an hour each at roughly USD 3.70 per A100-hour (September 2026) suggest USD 10 to 15. Hosted Cosmos 3 options [12] were not tested.

Licenses differ by generation. The older models in the table use the NVIDIA Open Model License, which allows commercial use, lets you own derivative models, and gives NVIDIA no ownership of outputs [13]. Redistributed derivatives must carry a "Built on NVIDIA Cosmos" notice, and bypassing a safety guardrail without a similar replacement ends your rights. Transfer2.5 requires the gated Cosmos-Guardrail1, whose filter pixelates faces larger than 20x20 pixels [6], which alters frames that show people. Cosmos 3 uses OpenMDW-1.1 [4], [10], which the Linux Foundation calls permissive [3], but still needs approved guardrail access [4].

## Worked Example: Relighting a Small Segmentation Set
The dataset had 111 annotated frames, mostly 848x480, with 220 bone masks in a single class. To keep near-duplicate consecutive frames out of both splits, it was split by scan session: 83 training frames, and 28 test frames containing 54 bones from sessions never used in training.

The model is Cosmos-Transfer1-DiffusionRenderer. Its inverse renderer estimates the G-buffers. Its forward renderer draws a new image from them under an equirectangular HDR environment map: a 360-degree panorama of incoming light, like a light probe. The pipeline had six steps:

1. Build the environment with conda, compile nvdiffrast, and download the checkpoints in parallel with the build.
2. Run the inverse renderer once per frame to estimate the G-buffers.
3. Write the target lighting as HDR environment maps.
4. Run the forward renderer on the cached G-buffers once per map.
5. Correct color drift in the relit images.
6. Resize the outputs to camera resolution and copy the original labels.

Inputs are a plain folder of frames. In this run the forward renderer wrote files named `<frame>__0000.relit_<index>.jpg`, so the stem maps back to the label file and the index to the lighting map. The commands are adapted from the README [15] and run from the repository root.

```bash
# upstream tested: Ubuntu 20.04, Python 3.10; see the README [15] for its Transformer Engine and nvdiffrast linking patches
conda env create --file cosmos-predict1.yaml
conda activate cosmos-predict1
pip install -r requirements.txt
pip install transformer-engine[pytorch]==1.12.0
pip install git+https://github.com/NVlabs/nvdiffrast.git

export CUDA_HOME=/path/to/conda/envs/cosmos-predict1   # prefix of the conda env
export PYTHONPATH=.
huggingface-cli login
python scripts/download_diffusion_renderer_checkpoints.py --checkpoint_dir checkpoints

# Inverse pass: one G-buffer set per input image.
# On out-of-memory errors, add --offload_diffusion_transformer --offload_tokenizer
python cosmos_predict1/diffusion/inference/inference_inverse_renderer.py \
    --checkpoint_dir checkpoints --diffusion_transformer_dir Diffusion_Renderer_Inverse_Cosmos_7B \
    --dataset_path=asset/lab_in/ --num_video_frames 1 --group_mode webdataset \
    --video_save_folder=asset/results/delight/ --save_video=False

# Forward pass: one relit image per G-buffer set and map index (4-8 are the custom maps below).
python cosmos_predict1/diffusion/inference/inference_forward_renderer.py \
    --checkpoint_dir checkpoints --diffusion_transformer_dir Diffusion_Renderer_Forward_Cosmos_7B \
    --dataset_path=asset/results/delight/gbuffer_frames --num_video_frames 1 \
    --envlight_ind 4 5 6 7 8 --use_custom_envmap=True \
    --video_save_folder=asset/results/relight/
```

![A lab camera frame of a knee bone model on a table, followed by the five G-buffers the Cosmos inverse renderer estimated from it: base color, normal, depth, roughness and metallic](/assets/images/machine-learning/cosmos-gbuffers-lab.jpg)

Because the forward model generates the image from these per-pixel maps and an environment map, not from a text prompt [2], object outlines tend to stay in place. The maps can be coarse, as the stray patches in the metallic map show.

### Setup Gotchas
- Use conda, not Docker. The NGC PyTorch 24.10 image's Transformer Engine targets torch 2.5, but the repository pins torch 2.6, and the mismatch causes an ABI symbol error.
- Compile nvdiffrast against your CUDA and torch versions, because the forward renderer always imports it.
- Install libGL, which fresh cloud images may lack.
- Script the setup so it can rerun in another zone when A100 capacity runs out.
- Cache the G-buffers. Inverse rendering is the slow step, and its outputs are plain files that can move to any idle machine.

### Writing Target Lighting Maps

With `--use_custom_envmap=False` the forward renderer randomizes lighting per seed, which needs no maps but cannot target a known failure [15]. To target one, write the maps. Here five 1024x512 maps were built in numpy from weak ambient light plus Gaussian lights. Paths appended to `ENV_LIGHT_PATH_LIST` in the forward-renderer script become indices 4 to 8.

```python
import numpy as np, imageio.v3 as iio

H, W = 512, 1024                                   # rows span elevation, columns span azimuth
yy, xx = np.mgrid[0:H, 0:W]
theta, phi = (yy + 0.5) / H * np.pi, (xx + 0.5) / W * 2 * np.pi

def blob(az, el, size, rgb, power):                # Gaussian light; angles in degrees
    t0, p0 = np.deg2rad(90 - el), np.deg2rad(az % 360)
    d = np.arccos(np.clip(np.cos(theta) * np.cos(t0) + np.sin(theta) * np.sin(t0) * np.cos(phi - p0), -1, 1))
    return np.exp(-d**2 / (2 * np.deg2rad(size)**2))[..., None] * np.array(rgb, np.float32) * power

def ambient(rgb, power):                           # weak fill, brighter overhead
    return (0.35 + 0.65 * np.cos(theta).clip(0, 1))[..., None] * np.array(rgb, np.float32) * power

SCENARIOS = {   # blob(azimuth, elevation, size_deg, rgb, power)
    "surgical_flare": ambient((1, 1, 1), 0.04) + blob(15, 55, 3.5, (1, 0.99, 0.96), 220.0)
                      + blob(15, 55, 14, (1, 0.98, 0.94), 12.0),            # tight key + halo, near-black fill
    "disco":          ambient((0.08, 0.05, 0.12), 0.06)
                      + blob(-65, 25, 10, (1.0, 0.03, 0.45), 16.0) + blob(65, 22, 10, (0.05, 0.45, 1.0), 16.0)
                      + blob(175, 40, 12, (0.15, 1.0, 0.35), 9.0) + blob(100, 5, 9, (1.0, 0.55, 0.0), 8.0),
    "side_light":     ambient((0.6, 0.65, 0.8), 0.015) + blob(-95, 6, 4.5, (1.0, 0.96, 0.90), 90.0),  # raking key
    "dim_room":       ambient((0.55, 0.60, 0.75), 0.05) + blob(0, 78, 35, (1, 1, 1), 0.30),
    "warm_tungsten":  ambient((1.0, 0.70, 0.40), 0.40) + blob(-25, 50, 26, (1.0, 0.76, 0.45), 4.0),
}
for name, env in SCENARIOS.items():
    iio.imwrite(f"asset/hdris/{name}.hdr", env.astype(np.float32))      # create asset/hdris/ first
    print(name, "peak-to-mean:", round(float(env.max() / env.mean())))

# Then, in cosmos_predict1/diffusion/inference/inference_forward_renderer.py,
# after the four built-in entries (indices 0-3), append the five files in the order above:
# ENV_LIGHT_PATH_LIST += [f"asset/hdris/{n}.hdr" for n in SCENARIOS]       # indices 4-8
```

The maps took iteration, since a broad, high key light washed the renders out, and the final flare and side-light maps had peak-to-mean ratios near 257:1 and 513:1.

![Two lab viewpoints, a close-up and a wider view, each shown as the original frame and relit under surgical flare, disco, side light, dim room and warm tungsten maps](/assets/images/machine-learning/cosmos-relit-grid.jpg)

Shadows and color casts look physically placed, but the renders are darker overall than the originals, and the flare map does not blow out the bone the way real glare does.

### Correcting Color Drift and Resolution

The forward renderer re-estimates surface color, so it turned the cream bone olive-green under dim or raking light. The fix below keeps the relit CIELAB lightness, which carries the shading, and pulls chroma back toward the original by a hand-set weight per map, zero where a colored tint is intended. The lighting change survives, and only the drift in the object's own color is undone. DiffusionRenderer also outputs 1280x704 even for 848x480 input, so every image has to be resized before its label is copied. Resolution limits quality as well, and in an earlier DiffusionRenderer test on lower-resolution video frames, a 524x360 source came out as mush, while sources 1280 pixels wide held up.

```python
import cv2, numpy as np

CHROMA_KEEP = {"surgical_flare": 0.65, "side_light": 0.70, "dim_room": 0.60, "warm_tungsten": 0.20, "disco": 0.0}

def fix(orig_bgr, relit_bgr, keep):                # keep relit lightness, restore original chroma
    if keep <= 0:
        return relit_bgr
    size = (relit_bgr.shape[1], relit_bgr.shape[0])
    o = cv2.cvtColor(cv2.resize(orig_bgr, size), cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(relit_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r[..., 1:] = (1 - keep) * r[..., 1:] + keep * o[..., 1:]
    return cv2.cvtColor(np.clip(r, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
```

## Keeping Labels Valid
Reusing the original mask is only safe if the object did not move and the frame was not cropped or padded. YOLO labels are normalized, so a resize round trip keeps them valid, including the small aspect change from 848x480 to 1280x704 and back. A crop or pad does not. In an earlier pilot with IC-Light [17], a lighter 2D diffusion relighter, on 150 frames, its demo center-cropped inputs, which cut mean mask IoU to about 0.86 until inputs were pre-resized to its working size.

In this experiment the Cosmos outputs were checked only by eye, with the original masks overlaid on about ten frames. Neither gate below was run on them, which is the main weakness of the result. Both are cheap to add:

- The geometric gate re-segments each generated image with SAM 2, prompted with the original box, and rejects it if the mask IoU against the label falls below about 0.85, the pilot's threshold for these large, rigid bones. Tune it per object.
- The semantic gate asks a vision-language model (VLM) whether the image shows the requested lighting and whether anything was added, removed or distorted. Cosmos-Reason2 could play this role, though it was not tried here [8]. The IC-Light pilot shows why geometry alone is not enough: 90% of "side shadow" relights passed the IoU gate, yet a VLM judge said only 38% showed the requested lighting.

## Results: Classical Augmentation Beat Cosmos on This Test
Three training sets were compared, each trained with seeds 0, 1 and 2: the 83 real frames alone, the real frames plus 415 classical variants, and the real frames plus 415 Cosmos relit images (five per frame). The classical arm ran this Albumentations pipeline five times per training frame and copied each label unchanged:

```python
import albumentations as A

aug = A.Compose([
    A.RandomBrightnessContrast((-0.6, 0.4), (-0.3, 0.3), p=1),
    A.RandomGamma((60, 220), p=0.8),
    A.RGBShift(40, 30, 40, p=0.8),
    A.HueSaturationValue(10, 30, 20, p=0.5),
])
img = cv2.imread("frame.png")                      # one training frame (import cv2)
variants = [aug(image=img)["image"] for _ in range(5)]
```

All arms used the same YOLO11n-seg recipe (640 px, batch 16, 80 epochs, last-epoch weights) with Ultralytics default augmentation on, so the real-only baseline is not augmentation-free [16].

The test frames were shifted with simple numpy operations: a dim gamma curve with noise, a warm channel gain near 2700 K, an off-center spotlight with a dark surround, and a 1.6x overexposure gain with a bright hotspot near the bones. No real hard-lighting test set was captured.

![One held-out test frame under the five synthetic test conditions: clean, dim, warm, spotlight and overexposed](/assets/images/machine-learning/cosmos-test-conditions.jpg)

A held-out bone counted as found if a predicted mask with confidence of at least 0.8, the gate the robot pipeline uses, overlapped it with mask IoU of at least 0.5.

| Training data | Clean | Dim | Warm | Spotlight | Overexposed |
|---|---|---|---|---|---|
| Real only (83 frames) | 100% / 0.987 | 97% / 0.986 | 98% / 0.989 | 99% / 0.988 | 42% / 0.796 |
| Real + 415 classical variants | 100% / 0.980 | 100% / 0.986 | 100% / 0.980 | 100% / 0.982 | 91% / 0.981 |
| Real + 415 Cosmos relit | 100% / 0.989 | 99% / 0.987 | 100% / 0.986 | 100% / 0.987 | 83% / 0.938 |

Each cell gives bones found at confidence 0.8 or above, then mask mAP50, as the mean of three seeds. All results are offline, on synthetic test lighting, from the experiment described above.

![Bar chart of bones found per test condition for the three training sets, with min-max whiskers over three seeds. All arms are near 100% except overexposed, where real only is 42%, classical 91% and Cosmos 83%](/assets/images/machine-learning/cosmos-recall-by-condition.png)

All arms found 97% to 100% of bones except under overexposure. Per-seed ranges under overexposure were 39% to 48% for real only, 87% to 94% for classical and 74% to 91% for Cosmos, where one bone is about 2 points. Per seed, classical scored 94, 87 and 93 and Cosmos 85, 74 and 91, but three seeds and 54 test bones are too few to call the gap significant. Cosmos did not beat a classical arm matched in source frames and image count, at far higher cost. It did not hurt clean accuracy, and it roughly doubled the real-only overexposed score.

Two explanations remain untested. The darker renders never reproduce glare, as the relit grid shows, and glare is the failure the test probes. The test shifts also use the same gain and gamma operations the classical arm trains on, so the test favors that arm. The default value jitter in every arm, which scales brightness by 0.6 to 1.4, never reached the test's 1.6x gain, while the classical ranges above plausibly did. A real glare test set could rank the arms differently.

Mask mAP50 hid the failure, since the real-only model's overexposed mask mAP50 was 0.796, a moderate-looking drop, while it found only 42% of bones at the deployment gate. Average precision integrates over thresholds and can hide a collapse at the single threshold the robot uses.

## When Cosmos Is Worth It, and When Not to Use It
Generative relighting is most likely to pay off, though untested here, when the failure has spatial structure that global operations cannot fake, such as a cast shadow or a highlight that follows surface curvature, because a G-buffer renderer conditions on each pixel's normal and material, while gain or gamma treats every pixel alike. This test's spotlight, a smooth radial pattern, was handled at 99% to 100% by every arm. The closest published support is a light-on scenario in [14]: 2 of 3 trials with Transfer2.5 augmentation, 0 of 3 with classical. Cosmos fits when a classical arm has plateaued on a real test set, or a policy needs temporally consistent video.

Skip or postpone it when:

- the failure is a global exposure or color shift that gain or gamma jitter already covers,
- the GPU has less than the documented 16 GB minimum (only 40 GB was tested here), or the schedule cannot absorb a few hours of first-time environment debugging,
- source images are small or blurry, or labels on the outputs cannot be validated,
- you need physically accurate light transport, for example to calibrate exposure.

## Evaluation Protocol Worth Copying
- Split by capture session, and build the classical control from the same frames with the same image count.
- Keep every real frame in each arm and report the clean condition beside the target one. Here a 5:1 ratio of relit to real images left clean recall at 100%.
- Score at the robot's confidence threshold, and report every seed with its range.
- Match exposure when comparing photometric baselines, or the darker arm can look better or worse than it is.
- Test on real target lighting before trusting synthetic shifts. A combined classical plus Cosmos arm is the next comparison worth running.

## Summary
DiffusionRenderer relights a small labeled dataset through estimated geometry and materials, so labels carry over. Offline, relit data raised overexposed recall from 42% to 83%, but matched classical augmentation reached 91% (three-seed means). Run a classical arm with wide ranges first, gate every generated image (this experiment did not), test on real lighting, and reserve Cosmos for directional or spatially structured light, which this test did not cover.

## See Also:
- [Generative modeling](/wiki/machine-learning/generative-modeling/): background on generative model families.
- [Introduction to Diffusion Models and Diffusion Policy](/wiki/machine-learning/intro-to-diffusion/): the denoising backbone.
- [Comprehensive guide to albumentations](/wiki/machine-learning/comprehensive-guide-to-albumentations/): the classical control arm.
- [Guide to Implement YOLOv8 with Roboflow and ROS2](/wiki/machine-learning/guide-to-implement-yolov8-with-roboflow-and-ros2/): segmentation training and labeling, which carry over to YOLO11.
- [Choose a Simulator](/wiki/robotics-project-guide/choose-a-sim/): domain randomization and simulated data.
- [Realsense RGB-D camera](/wiki/sensing/realsense/): the D400-series camera family.

## Further Reading
- [DiffusionRenderer project page](https://research.nvidia.com/labs/toronto-ai/DiffusionRenderer/): side-by-side de-lighting and relighting examples. Look at them before renting a GPU to judge whether the effect matches your lighting failure.
- [Cosmos Cookbook: real-data augmentation with Transfer2.5](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/inference/transfer2_5/inference-real-augmentation/inference.html): control-weight recipes, such as edge 1.0 with blurred RGB 0.2 for a lighting change, plus known failure modes like color shifts outside the edited region and trouble rendering white objects.
- [Cosmos 3 technical report](https://arxiv.org/abs/2606.02800): the design of the current generation. Read it to judge whether Cosmos 3 could replace the older relighting model for your inputs, treating its benchmark rankings as NVIDIA's own reporting.
- [SAM 2 (Segment Anything 2)](https://github.com/facebookresearch/sam2): the promptable segmenter behind the geometric label gate. Prompting it with the original box quickly rejects generated images whose objects moved.
- [Poly Haven HDRI library](https://polyhaven.com/hdris): free CC0 high-dynamic-range maps of real rooms and outdoor scenes, a ready alternative to procedural maps. They were not used in this experiment.
- [Domain randomization for sim-to-real transfer (Tobin et al., 2017)](https://arxiv.org/abs/1703.06907): a detector trained only on randomly textured simulated images worked on real ones, which makes cheap randomization the bar any generative method must clear.

## References
- [1] Isaac Lab Project Developers, "Augmented imitation learning," Isaac Lab Documentation. Accessed: Nov. 30, 2026. [Online]. Available: https://isaac-sim.github.io/IsaacLab/main/source/features/imitation-learning/augmented_imitation.html
- [2] R. Liang et al., "DiffusionRenderer: Neural inverse and forward rendering with video diffusion models," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2025. [Online]. Available: https://arxiv.org/abs/2501.18590
- [3] Linux Foundation, "Linux Foundation releases OpenMDW-1.1; NVIDIA adopts OpenMDW for Cosmos, Isaac GR00T, Ising and Nemotron AI model families," press release, May 28, 2026. Accessed: Nov. 30, 2026. [Online]. Available: https://www.linuxfoundation.org/press/linux-foundation-releases-openmdw-1.1-nvidia-adopts-openmdw-for-cosmos-isaac-gr00t-ising-and-nemotron-ai-model-families
- [4] NVIDIA, "Cosmos 3 repository and model reference," NVIDIA/Cosmos GitHub repository, incl. docs/reference/models.md. Accessed: Nov. 30, 2026. [Online]. Available: https://github.com/NVIDIA/Cosmos
- [5] NVIDIA, "Cosmos world foundation model platform for physical AI," arXiv preprint arXiv:2501.03575, 2025. [Online]. Available: https://arxiv.org/abs/2501.03575
- [6] NVIDIA, "Cosmos-Guardrail1," Hugging Face model card. Accessed: Nov. 30, 2026. [Online]. Available: https://huggingface.co/nvidia/Cosmos-Guardrail1
- [7] NVIDIA, "Cosmos-Predict2.5-2B," Hugging Face model card. Accessed: Nov. 30, 2026. [Online]. Available: https://huggingface.co/nvidia/Cosmos-Predict2.5-2B
- [8] NVIDIA, "Cosmos-Reason2," GitHub repository. Accessed: Nov. 30, 2026. [Online]. Available: https://github.com/nvidia-cosmos/cosmos-reason2
- [9] NVIDIA, "Cosmos-Transfer2.5 inference guide," GitHub repository, docs/inference.md. Accessed: Nov. 30, 2026. [Online]. Available: https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/inference.md
- [10] NVIDIA, "Cosmos3-Nano," Hugging Face model card. Accessed: Nov. 30, 2026. [Online]. Available: https://huggingface.co/nvidia/Cosmos3-Nano
- [11] NVIDIA, "NIM for Cosmos: Support matrix," NVIDIA Documentation, Nov. 5, 2026. Accessed: Nov. 30, 2026. [Online]. Available: https://docs.nvidia.com/nim/cosmos/latest/support-matrix.html
- [12] NVIDIA, "NVIDIA Cosmos: Physical AI development platform." Accessed: Nov. 30, 2026. [Online]. Available: https://www.nvidia.com/en-us/ai/cosmos/
- [13] NVIDIA, "NVIDIA Open Model License Agreement," Oct. 24, 2025. Accessed: Nov. 30, 2026. [Online]. Available: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
- [14] NVIDIA, "World simulation with video foundation models for physical AI," arXiv preprint arXiv:2511.00062, 2025. [Online]. Available: https://arxiv.org/abs/2511.00062
- [15] NVIDIA Toronto AI Lab, "Cosmos-Transfer1-DiffusionRenderer," GitHub repository. Accessed: Nov. 30, 2026. [Online]. Available: https://github.com/nv-tlabs/cosmos-transfer1-diffusion-renderer
- [16] Ultralytics, "Instance segmentation," Ultralytics YOLO Docs. Accessed: Nov. 30, 2026. [Online]. Available: https://docs.ultralytics.com/tasks/segment/
- [17] L. Zhang, "IC-Light: Imposing consistent light," GitHub repository. Accessed: Nov. 30, 2026. [Online]. Available: https://github.com/lllyasviel/IC-Light
