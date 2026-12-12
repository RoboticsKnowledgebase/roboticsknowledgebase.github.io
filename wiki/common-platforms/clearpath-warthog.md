---
date: 2026-12-06
title: "Clearpath Warthog: Setup, Integration, and Troubleshooting"
---
The Clearpath Robotics Warthog (W200) is a large, rugged, skid-steer UGV for outdoor field robotics. This guide takes a freshly delivered Warthog to a robot that drives under your own autonomy stack. It is based on the MRSD 2026 Canopy project (Team J), a tree-planting Warthog with an NVIDIA Jetson, a Velodyne VLP-16, RTK GNSS, and an xArm 7.

## Contents
1. [Platform Overview](#platform-overview)
2. [Powering On and Off](#powering-on-and-off)
3. [Battery Management](#battery-management)
4. [Connecting to the Onboard Computer](#connecting-to-the-onboard-computer)
5. [ROS 2 Software](#ros-2-software)
6. [Teleoperation](#teleoperation)
7. [Mounting Sensors and Payloads](#mounting-sensors-and-payloads)
8. [Troubleshooting](#troubleshooting)
9. [Summary](#summary)

## Platform Overview

![Clearpath Warthog UGV](/assets/images/common-platforms/warthog.JPG)

| Property | Value |
|---|---|
| Dimensions (L x W x H) | 1.52 x 1.38 x 0.83 m |
| Base weight / max payload | 280 kg / 272 kg |
| Ground clearance | 254 mm |
| Maximum speed | 18 km/h (5 m/s) |
| Drive | 4x4 skid steer, passive articulated suspension |
| Battery | 48 V AGM lead-acid (105 Ah), or optional LiFePO4 (up to 118 Ah at 51.2 V) |
| Runtime | About 2.5 h (lead-acid), about 6 h (LiFePO4); about 4 h to charge |
| User power | 12 V, 24 V, 48 V rails (10 A fuse each) plus raw VBAT (48 to 62 V) |
| Computer I/O | Ethernet, USB 3.0, RS232 on the User Breakout Panel |

Each side has one motor driving two wheels, so the robot is modeled as a differential drive (wheel separation about 1.5 m, wheel radius 0.3 m). Point turns scrub the tires and draw high current, especially on grass and soft soil.

> Default Clearpath velocity limits are 5 m/s and 4 rad/s. Enforce much lower limits in your own planner during development. A bug that sends `linear.x: 5.0` moves 280 kg at highway-shoulder speed.

**Software generations.** Older Warthogs run Ubuntu 20.04 / ROS Noetic (`warthog_*` packages). Newer or upgraded ones run Ubuntu 22.04 / ROS 2 Humble with the unified Clearpath packages (`clearpath_common`, `clearpath_robot`, `clearpath_config`), and all topics live under a serial-number namespace such as `/w200_0120/`. This guide assumes ROS 2 Humble. For Noetic, see the [ROS 1 - ROS 2 bridge](/wiki/interfacing/ros1-ros2-bridge/) entry or reflash following Clearpath's ROS 2 guide.

## Powering On and Off
1. Release all four corner stop buttons (twist until they pop out). Leave any external computer's Ethernet unplugged until step 3 finishes (see [Troubleshooting](#troubleshooting), issue 1).
2. Turn on the wireless stop remote (hold power for 1 s). Keep it on your person, never on the robot.
3. Twist the red main power button on the back. Lights flash red while the computer and MCU boot.
4. Release the stop with the remote (see [below](#releasing-the-stop-with-the-wireless-remote)). You should hear a relay click.

**Body lights:**

| Front | Rear | Meaning |
|---|---|---|
| Solid red | Solid red | No computer-MCU link (normal briefly at boot) |
| Flashing red | Flashing red | A stop is engaged |
| Flashing orange | Flashing orange | Motor drivers initializing after a stop clears |
| Pulsing orange | Pulsing orange | Battery low |
| Solid white | Solid red | Ready to drive |

**Power down:** stop all motion software, engage a stop, then turn off main power. Power off for long transport. To push the robot, put the four drivetrain levers in neutral and stay under 0.5 m/s.

> The robot also stops if the remote loses its link. At the edge of its range this causes intermittent stops that look like software bugs. Check the lights before you debug code.

### Releasing the stop with the wireless remote

![Warthog wireless stop remote](/assets/images/common-platforms/wireless-stop-remote.png)

1. Make sure the red stop button on the remote is released (twist and pull it out).
2. Make sure the remote's battery is charged.
3. Press the green button, then the **Release** button, then press and hold the green button until the light flashes.

## Battery Management
Battery state is published as `sensor_msgs/msg/BatteryState`:

```bash
ros2 topic echo /w200_0120/platform/bms/state --once
```

`percentage` may be 0 to 1 or 0 to 100 depending on driver version, so normalize it. Put a battery gauge on your operator dashboard; it ends the "bug or battery?" question in the field.

Real runtime depends on terrain (grass, mud, slopes, and point turns are expensive), payload power (everything on the breakout panel shares the pack), and duty cycle. Log battery percentage and drive time for each test run to build your own percent-per-hour figure.

- Get back on the charger well before the low-battery lights. Lead-acid packs lose capacity when deeply discharged.
- Power compute separately for bench work when possible (Canopy used an Anker portable power station for the Jetson).
- Use only the Clearpath charger, don't move the robot while charging, and use the main disconnect before opening electrical bays.

## Connecting to the Onboard Computer
The robot computer bridges its Ethernet ports into `br0` at `192.168.131.1/24`. Clearpath reserves this subnet for the robot and sensors (lidars at `.20` to `.25`, GPS at `.30`), so use a high address such as `.100` for your machine.

```bash
sudo ip addr add 192.168.131.100/24 dev <your-interface>
sudo ip link set <your-interface> up
ping -c 2 192.168.131.1
ssh administrator@192.168.131.1    # default password: clearpath
```

Robot configuration lives in `/etc/clearpath/robot.yaml` (serial, namespace, `ROS_DOMAIN_ID` default `0`, RMW default `rmw_fastrtps_cpp`, controller, attachments, sensors). After editing:

```bash
sudo systemctl restart clearpath-robot.service
journalctl -u clearpath-platform.service -f
```

For Wi-Fi on the robot, add a separate netplan file (don't edit the bridge file) and run `sudo netplan apply`.

### Payload computers with several interfaces
A payload computer usually has Wi-Fi, a robot link, and sensor networks at once. Canopy's Jetson used a USB Ethernet adapter for the Warthog and the built-in port for GNSS (`192.168.0.x`), xArm, and Velodyne (`192.168.1.x`):

```bash
# Warthog link
sudo ip link set enx0050b6e57539 up
sudo ip addr replace 192.168.131.100/24 dev enx0050b6e57539
sudo ip route del default via 192.168.131.1   # keep internet on Wi-Fi

# Sensor networks
sudo ip addr add 192.168.0.10/24 dev enP8p1s0    # GNSS
sudo ip addr add 192.168.1.100/24 dev enP8p1s0   # xArm, Velodyne
sudo ip link set enP8p1s0 up
```

Make these permanent with netplan/NetworkManager or a pre-test script. A dedicated adapter for the robot link makes DDS configuration much simpler (see [Troubleshooting](#troubleshooting)).

## ROS 2 Software
Clearpath services start at boot, so you normally build nothing on the robot. Key topics under `/<namespace>/`:

| Topic | Type | Purpose |
|---|---|---|
| `cmd_vel` | `geometry_msgs/Twist` | Input for your software (lowest priority) |
| `joy_teleop/cmd_vel` | `geometry_msgs/Twist` | Gamepad |
| `rc_teleop/cmd_vel` | `geometry_msgs/Twist` | Futaba RC transmitter |
| `platform/cmd_vel_unstamped` | `geometry_msgs/Twist` | `twist_mux` output (do not publish here) |
| `platform/odom` | `nav_msgs/Odometry` | Wheel odometry |
| `sensors/imu_0/data` | `sensor_msgs/Imu` | Internal IMU |
| `platform/emergency_stop` | `std_msgs/Bool` | Stop state |
| `platform/bms/state` | `sensor_msgs/BatteryState` | Battery |
| `tf`, `tf_static` | `tf2_msgs/TFMessage` | Transform tree (namespaced) |
| `diagnostics` | `diagnostic_msgs/DiagnosticArray` | Hardware health |

Two things catch almost every team:
1. **TF is namespaced** (`/w200_0120/tf`, not `/tf`). Remap your nodes or relay it to `/tf` (use `TRANSIENT_LOCAL` for the static topic).
2. **Commands go to `/<namespace>/cmd_vel`**, e.g. `remappings=[("/cmd_vel", "/w200_0120/cmd_vel")]`.

### Velocity multiplexing
`twist_mux` picks the command source. Higher priority wins while that source is within its timeout:

| Source | Topic | Priority | Timeout |
|---|---|---|---|
| RC transmitter | `rc_teleop/cmd_vel` | 12 | 0.5 s |
| Gamepad | `joy_teleop/cmd_vel` | 10 | 0.5 s |
| RViz markers | `twist_marker_server/cmd_vel` | 8 | 0.5 s |
| Your software | `cmd_vel` | 1 | 0.5 s |
| E-stop lock | `platform/emergency_stop` | 255 | (lock) |

The velocity controller also has a 0.25 s `cmd_vel_timeout`. Publish at 10 Hz or more, including zeros when stopping, or the robot will stutter.

## Teleoperation
Drive by hand before any autonomy to confirm stops, drivetrain, and lights work. Clearpath's [Warthog driving guide](https://www.clearpathrobotics.com/assets/guides/melodic/warthog/WarthogDriving.html) covers the basics.

![Futaba RC transmitter with the speed knob (top left) and deadman switch (top right)](/assets/images/common-platforms/futaba.png)

- **Futaba RC:** speed knob (top left) fully left, enable and hold the deadman switch (top right). Left stick drives, right stick turns.
- **Gamepad:** set `platform.controller` in `robot.yaml`. On PS4, hold **L1** to enable (0.5 m/s), add **R1** for turbo (1.0 m/s).
- **Command line:**

```bash
ros2 topic pub -r 10 /w200_0120/cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.3}, angular: {z: 0.0}}"
```

Start each session slowly in an open area, with one person holding the e-stop in line of sight. Stay about 10 m away when possible and never stand downhill.

## Mounting Sensors and Payloads
- **Heavy items go on the central chassis.** Each drive unit takes at most 23 kg extra, and anything there moves relative to the chassis sensors.
- **Keep the rear stop buttons accessible.**
- **Mount lidars and cameras rigidly.** Canopy's Velodyne (1.37 m high, tilted 24 degrees down) drifted about 2 degrees in roll between test days. At 3 m, 1 degree of pitch error shifts the ground about 5 cm, so flat grass showed up as obstacles. Brace tall mounts, add match marks, and recheck extrinsics each field day.
- **Place GNSS antennas high and away from metal.** If you estimate heading from the GNSS track, model the antenna lever arm (Canopy's sits 0.25 m forward, 0.42 m left of `base_link`).
- **Power** payloads from the 12/24/48 V rails with the system off. An unlit rail LED usually means a blown 10 A fuse. High-inrush arms may need their own DC-DC converter and fuse.
- **Keep one source of truth for transforms.** Describe mounts in `robot.yaml` or a URDF extras file instead of separate static publishers and calibration files that drift apart.
- **Fording:** keep payload on the central chassis and bilge outlets clear.

## Troubleshooting
Issues are listed in the order you are likely to hit them, from startup to field testing.

### 1. Robot stays solid red and never reaches flashing red
**Symptom:** After power-on, the body lights stay solid red instead of switching to flashing red (stop engaged). The robot never reaches the state where you can press **GO** and teleop.

**Cause:** An external computer plugged into the robot's Ethernet appears to interfere with the computer-MCU link during boot. Solid red means that link is down.

**Fix:** Unplug the external Ethernet cable. The robot then enters flashing red as expected, and you can continue with the normal power-on steps. Once it has started up, plug the cable back in; this does not affect normal operation. The problem only occurs during startup, so connect your payload computer after the robot reaches flashing red.

---

### 2. Topics visible but no messages arrive
**Cause:** Fast DDS advertises on every interface (Wi-Fi, sensor nets, Docker), so the robot replies to addresses it can't reach.

**Fix:** Restrict UDP to loopback and the robot link, and add the robot as a unicast peer:

```xml
<transport_descriptor>
  <transport_id>robot_udp</transport_id>
  <type>UDPv4</type>
  <interfaceWhiteList>
    <address>127.0.0.1</address>
    <address>192.168.131.100</address>
  </interfaceWhiteList>
</transport_descriptor>
...
<initialPeersList>
  <locator><udpv4><address>192.168.131.1</address></udpv4></locator>
</initialPeersList>
```

Set `export FASTRTPS_DEFAULT_PROFILES_FILE=/path/to/profile.xml` in `~/.bashrc`, then run `ros2 daemon stop`. A stale daemon is the usual reason the profile "does not work".

---

### 3. Robot computer slows down when your stack runs
**Cause:** Every process on your computer is a DDS participant the robot must track, and the traffic grows faster than the node count. In a Canopy test, 30 idle nodes caused about 60,000 packets/s and 68% robot CPU (vs. 8% alone).

**Fix:** Run your stack in another `ROS_DOMAIN_ID` (e.g. `1`) with a local-only profile, and bridge only the topics you need with one `domain_bridge` process:

```yaml
name: w200_bridge
from_domain: 0
to_domain: 1
topics:
  /w200_0120/tf:
    type: tf2_msgs/msg/TFMessage
    remap: /tf
  /w200_0120/tf_static:
    type: tf2_msgs/msg/TFMessage
    remap: /tf_static
    qos: {reliability: reliable, durability: transient_local, depth: 100}
  /w200_0120/sensors/imu_0/data:
    type: sensor_msgs/msg/Imu
  /w200_0120/platform/bms/state:
    type: sensor_msgs/msg/BatteryState
  /w200_0120/cmd_vel:
    type: geometry_msgs/msg/Twist
    reversed: true          # your stack -> robot
```

This also solves the namespaced-TF problem. Under load, also raise UDP socket buffers to 4 MB (with matching `net.core.rmem_max`/`wmem_max`) and lower the writer heartbeat to about 100 ms. Add a launch-time check on `ROS_DOMAIN_ID`; nodes accidentally in domain 0 cause duplicate TF and `cmd_vel` loops.

---

### 4. Internet or SSH drops when the Warthog is plugged in
**Cause:** The robot interface took a default route via `192.168.131.1`.

**Fix:** `sudo ip route del default via 192.168.131.1`, or mark the connection "never use as default route".

---

### 5. Robot ignores autonomy, or teleop and autonomy fight
**Cause:** Teleop outranks `cmd_vel` in `twist_mux`. A Futaba that's switched on overrides autonomy completely; a gamepad overrides for 0.5 s after each message while enable is held. Two of your own nodes publishing `cmd_vel` also causes jitter.

**Fix:**
- Turn off the RC transmitter for autonomous runs and keep hands off the gamepad enable (it remains a useful manual override).
- Have exactly one node publish to the robot's `cmd_vel`. Route your own teleop through the planner (Canopy forwards `/cmd_vel/teleop` in `TELEOP` mode) and clear stored plans on mode changes.
- Debug with `ros2 topic info -v /w200_0120/cmd_vel` and echo `platform/cmd_vel_unstamped`.

---

### 6. Planner never sees the e-stop
**Cause:** The stop state is published best effort; a reliable subscriber (the default) never matches.

**Fix:** Subscribe with `ReliabilityPolicy.BEST_EFFORT`. While stopped, publish zero velocity and reset any smoothing or integrators so commands don't wind up and fire on release.

---

### 7. Clock problems on the payload computer
**Symptom:** TF extrapolation errors, `colcon` "modified in the future" warnings, bag timestamps off by days.

**Fix:** Jetsons lack a persistent clock. Set the time each session (`sudo timedatectl set-time "YYYY-MM-DD HH:MM:SS"`) or, better, run `chrony` synced to the robot computer or GNSS.

---

### Field-test tips
- Run the stack in `tmux` over SSH so Wi-Fi dropouts don't kill it.
- Use a pre-test script that brings up links, pings every device, confirms the lidar is streaming, reads the battery, and refuses to start on failure.
- On a Jetson, `sudo systemctl isolate multi-user.target` frees CPU and RAM.
- Record specific topics, not `ros2 bag record -a`; recording raw point clouds can starve `/tf`.

## Summary
The Warthog itself is reliable; bring-up time goes into the interfaces around it. Bring it up in this order: power and stops, teleop, network link, DDS profile, a minimal topic bridge, then your autonomy stack. Natural next steps are fusing odometry, IMU, and GNSS with `robot_localization` and adding Nav2.

## See Also:
- [Husky Interfacing and Communication](/wiki/common-platforms/husky-interfacing-and-communication/)
- [ROS 2 Navigation with the Clearpath Husky](/wiki/common-platforms/ros2-navigation-for-clearpath-husky/)
- [Interfacing with the Nvidia Orin](/wiki/common-platforms/interfacing-with-nvidia-orin/)
- [ROS 1 - ROS 2 Bridge](/wiki/interfacing/ros1-ros2-bridge/)

## Further Reading
- [Clearpath Robotics ROS 2 Getting Started](https://docs.clearpathrobotics.com/docs/ros/)
- [Clearpath Warthog driving guide](https://www.clearpathrobotics.com/assets/guides/melodic/warthog/WarthogDriving.html)
- [Fast DDS XML profiles (eProsima)](https://fast-dds.docs.eprosima.com/en/latest/fastdds/xml_configuration/xml_configuration.html)
- [domain_bridge: ROS 2 package for bridging topics across domain IDs](https://github.com/ros2/domain_bridge)
- [Project Canopy (MRSD 2026 Team J) source code](https://github.com/Project-Canopy-2026/canopy)

## References
- Clearpath Robotics, "clearpath_common: Common packages for Clearpath robots (twist_mux and W200 control configuration)," GitHub. [Online]. Available: <https://github.com/clearpathrobotics/clearpath_common> (accessed Dec. 6, 2026).
- Clearpath Robotics, "clearpath_config: Robot configuration (robot.yaml) samples and defaults," GitHub. [Online]. Available: <https://github.com/clearpathrobotics/clearpath_config> (accessed Dec. 6, 2026).
- Clearpath Robotics, "Warthog tutorials," Clearpath Robotics Documentation. [Online]. Available: <https://docs.clearpathrobotics.com/docs_robots/legacy/ros1_robots/outdoor_robots/warthog/tutorials_warthog/> (accessed Dec. 6, 2026).
- Clearpath Robotics, "Warthog user manual," Clearpath Robotics Documentation. [Online]. Available: <https://docs.clearpathrobotics.com/docs_robots/legacy/ros1_robots/outdoor_robots/warthog/user_manual_warthog/> (accessed Dec. 6, 2026).
