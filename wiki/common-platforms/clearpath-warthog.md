---
date: 2026-12-06
title: "Clearpath Warthog: Setup, Integration, and Troubleshooting"
---
The Clearpath Robotics Warthog (platform code W200) is a large, rugged, skid-steer unmanned ground vehicle used for outdoor field robotics such as agriculture, forestry, and inspection. This tutorial walks you from a freshly delivered Warthog to a robot that drives under your own autonomy stack. It covers power-on and battery management, connecting an external computer, network and DDS configuration, the Clearpath ROS 2 software, teleoperation, mounting payloads, and a troubleshooting section built from real field issues. The notes come from the MRSD 2026 Canopy project (Team J), a tree-planting robot built on a Warthog with an NVIDIA Jetson, a Velodyne VLP-16, RTK GNSS, and an xArm 7.

## Platform Overview
Before you start, it helps to know what you are working with. The Warthog is heavy and fast, so treat it with the same respect as a small vehicle.

| Property | Value |
|---|---|
| Dimensions (L x W x H) | 1.52 x 1.38 x 0.83 m |
| Base weight | 280 kg |
| Maximum payload | 272 kg |
| Ground clearance | 254 mm |
| Maximum speed | 18 km/h (5 m/s) |
| Drive | 4x4 skid steer with passive articulated suspension |
| Battery | 48 V AGM lead-acid (105 Ah), or optional LiFePO4 (up to 118 Ah at 51.2 V) |
| Nominal runtime | About 2.5 h (lead-acid), about 6 h (LiFePO4) |
| Charge time | About 4 h |
| User power | 12 V, 24 V, 48 V rails (10 A fuse each) plus raw VBAT (48 to 62 V) |
| Computer I/O | Ethernet, USB 3.0, RS232 on the User Breakout Panel |

The left and right drive units each carry two wheels driven by one motor, so the robot is modeled as a differential drive with a wheel separation of about 1.5 m and a wheel radius of 0.3 m. Skid steering means point turns scrub the tires and draw high current, especially on grass and soft soil.

> The Warthog's default velocity limits in the Clearpath ROS 2 configuration are 5 m/s linear and 4 rad/s angular. Your own planner must enforce much lower limits during development. A bug that sends `linear.x: 5.0` will move 280 kg at highway-shoulder speeds.

### Software generations
Older Warthogs shipped with Ubuntu 20.04 and ROS Noetic (packages `warthog_*`, topics such as `/warthog_velocity_controller/cmd_vel`). Newer or upgraded robots run Ubuntu 22.04 with ROS 2 Humble and the unified Clearpath packages (`clearpath_common`, `clearpath_robot`, `clearpath_config`). In ROS 2, all platform topics live under a namespace taken from the serial number, for example `/w200_0120/`. This entry assumes ROS 2 Humble. If your robot still runs Noetic, see the [ROS 1 - ROS 2 bridge](/wiki/interfacing/ros1-ros2-bridge/) entry or reflash the robot following Clearpath's ROS 2 installation guide.

## Powering On and Off
1. Make sure all four corner stop buttons are released (twist them until they pop out).
2. Turn on the wireless stop remote by holding its power button for at least one second. Keep the remote on your person, never on or inside the robot.
3. Twist the red main power button on the back of the robot. The body lights flash red while the computer and MCU boot.
4. Press **GO** on the wireless stop remote. You should hear a relay click. Normal state is solid white front lights and solid red rear lights, which means ROS is running and talking to the MCU.

Body light meanings are the fastest status check in the field:

| Front | Rear | Meaning |
|---|---|---|
| Solid red | Solid red | No link between computer and MCU (normal for a short time at boot) |
| Flashing red | Flashing red | A stop is engaged |
| Flashing orange | Flashing orange | Motor drivers initializing after a stop is cleared |
| Pulsing orange | Pulsing orange | Battery low, charge now |
| Solid white | Solid red | Ready to drive |

To power down, stop all software that commands motion, engage a stop button, then turn off the main power. For short moves (onto a trailer, for example) keep the robot stopped. For longer transport, power it off. If you must push the robot, put the four drivetrain neutral levers in the neutral groove and never push faster than 0.5 m/s.

> The robot also stops if the wireless remote loses its link. In a large field, a remote at the edge of its range causes intermittent stops that look like software bugs. Check the lights before you debug code.

## Battery Management
### Monitoring
In ROS 2 the battery state is published as `sensor_msgs/msg/BatteryState` on `/<namespace>/platform/bms/state`:

```bash
ros2 topic echo /w200_0120/platform/bms/state --once
```

The `percentage` field may be in the range 0 to 1 rather than 0 to 100, depending on the driver version. Normalize it before you show it in a UI or use it in a threshold. Putting a battery gauge on your operator dashboard (Foxglove, RViz, or a web UI) is worth the five minutes it takes. It removes the "is it a bug or is it the battery" question during field tests.

### Runtime in practice
Clearpath's nominal runtimes assume moderate driving. Real runtime depends heavily on:
- **Terrain.** Grass, mud, and slopes increase current draw. Skid-steer point turns on grass are the single most expensive maneuver.
- **Payload power.** Everything you power from the breakout panel (computer, lidar, arm, actuators) draws from the same pack.
- **Duty cycle.** A robot that stops often (for example, to plant or take measurements) uses much less drive power than one that drives continuously.

Because of these factors, measure runtime on your own robot rather than relying on the nominal figures. During field tests, log the battery percentage at the start and end of every test run and record the drive time. After a few sessions you will have a realistic percent-per-hour figure for your own payload and terrain, which is far more useful than the nominal value.

Practical rules:
- Check the battery before leaving for the field and plan to be back on the charger well before the "battery low" lights. Lead-acid batteries in particular lose capacity if they are routinely deeply discharged.
- Power your compute separately when possible. The Canopy team powers the Jetson from a separate Anker portable power station during bench work, which allows code development without draining the Warthog's pack.
- Use only the Clearpath-supplied charger, do not move the robot while charging, and do not open electrical bays without first using the main disconnect.

## Connecting to the Onboard Computer
The Warthog's onboard computer bridges its Ethernet ports into a single interface, `br0`, with the static address `192.168.131.1/24`. Clearpath reserves the `192.168.131.x` subnet for the robot and its sensors (for example, default lidar addresses are in the `.20` to `.25` range and GPS at `.30`). Pick a high address such as `.100` for your own computer to avoid conflicts.

On your laptop or payload computer:

```bash
# Give the interface connected to the Warthog a static address
sudo ip addr add 192.168.131.100/24 dev <your-interface>
sudo ip link set <your-interface> up
ping -c 2 192.168.131.1
ssh administrator@192.168.131.1    # default password: clearpath
```

The robot configuration lives in `/etc/clearpath/robot.yaml`. It defines the serial number, ROS namespace, `ROS_DOMAIN_ID` (default `0`), RMW implementation (default `rmw_fastrtps_cpp`), controller type, attachments, and any sensors Clearpath should launch for you. After you edit it, restart the services:

```bash
sudo systemctl restart clearpath-robot.service
journalctl -u clearpath-platform.service -f   # watch the platform come up
```

To use Wi-Fi on the robot computer, add a netplan file for the wireless interface (do not edit the bridge file that sets `192.168.131.1`) and run `sudo netplan apply`.

### Payload computers with several network interfaces
Most teams mount their own computer (Jetson, NUC, or laptop) on the Warthog. That computer typically has several networks at once: Wi-Fi or a phone hotspot for SSH, a link to the Warthog, and one or more sensor networks. The Canopy Jetson used a USB Ethernet adapter for the Warthog and the built-in port for the GNSS receiver (`192.168.0.x`), xArm, and Velodyne (`192.168.1.x`):

```bash
# Warthog link on the USB Ethernet adapter
sudo ip link set enx0050b6e57539 up
sudo ip addr replace 192.168.131.100/24 dev enx0050b6e57539
# Do NOT let the Warthog become the default route; keep internet on Wi-Fi
sudo ip route del default via 192.168.131.1

# Sensor networks on the built-in port
sudo ip addr add 192.168.0.10/24 dev enP8p1s0    # GNSS
sudo ip addr add 192.168.1.100/24 dev enP8p1s0   # xArm, Velodyne
sudo ip link set enP8p1s0 up
```

Make these permanent with netplan or NetworkManager once they work, or put them in a pre-test script. Putting the Warthog and a sensor on the same physical port with two subnets works, but a dedicated adapter for the robot link makes DDS configuration much simpler (see Troubleshooting).

## ROS 2 Software and the Clearpath API
The robot computer runs the Clearpath services at boot, so you normally do not build anything on it. Key topics, all under `/<namespace>/`:

| Topic | Type | Purpose |
|---|---|---|
| `cmd_vel` | `geometry_msgs/Twist` | Velocity command input for external software (lowest priority) |
| `joy_teleop/cmd_vel` | `geometry_msgs/Twist` | Commands from the gamepad |
| `rc_teleop/cmd_vel` | `geometry_msgs/Twist` | Commands from the Futaba RC transmitter |
| `platform/cmd_vel_unstamped` | `geometry_msgs/Twist` | Output of `twist_mux` into the velocity controller (do not publish here) |
| `platform/odom` | `nav_msgs/Odometry` | Wheel odometry |
| `sensors/imu_0/data` | `sensor_msgs/Imu` | Internal IMU |
| `platform/emergency_stop` | `std_msgs/Bool` | Stop state |
| `platform/bms/state` | `sensor_msgs/BatteryState` | Battery |
| `tf`, `tf_static` | `tf2_msgs/TFMessage` | The robot's transform tree (namespaced) |
| `diagnostics` | `diagnostic_msgs/DiagnosticArray` | Hardware health, voltages, temperatures |

Two details catch almost every new team:

1. **TF is namespaced.** The robot publishes `/w200_0120/tf` and `/w200_0120/tf_static`, not `/tf`. Nodes that use the default `/tf` will see an empty tree. Either remap your nodes, or relay the namespaced topics onto `/tf` (use `TRANSIENT_LOCAL` durability for the static topic so late-joining nodes still receive it).
2. **Commands go to `/<namespace>/cmd_vel`.** Remap your planner's output, for example `remappings=[("/cmd_vel", "/w200_0120/cmd_vel")]` in your launch file.

### Velocity multiplexing
On the robot, `twist_mux` chooses which command source drives the wheels. The default Clearpath configuration is:

| Source | Topic | Priority | Timeout |
|---|---|---|---|
| RC transmitter | `rc_teleop/cmd_vel` | 12 | 0.5 s |
| Gamepad | `joy_teleop/cmd_vel` | 10 | 0.5 s |
| RViz interactive markers | `twist_marker_server/cmd_vel` | 8 | 0.5 s |
| Your software | `cmd_vel` | 1 | 0.5 s |
| E-stop lock | `platform/emergency_stop` | 255 | (lock) |

Higher priority wins whenever that source has published within its timeout. Your autonomy stack has the lowest priority by design. The velocity controller also has its own `cmd_vel_timeout` of 0.25 s. Publish commands continuously at 10 Hz or more, including zero commands when you want the robot to stop, or the robot will stutter as the timeouts expire.

## Teleoperation
Drive the robot by hand before running any autonomy. This confirms that the stops, drivetrain, and lights all work.

- **Futaba RC transmitter (if fitted).** Turn the transmitter on, set the speed knob fully to the left, and hold the spring-loaded enable switch. The left stick drives forward and back; the right stick turns. Releasing the enable switch stops the robot.
- **Gamepad (PS4 or Logitech).** Set `platform.controller` in `robot.yaml`. For a PS4 controller the default mapping is: hold **L1** to enable, left stick for driving, and hold **R1** for turbo. The normal scale is 0.5 m/s, and turbo is 1.0 m/s.
- **Command line.** With all stops released:

```bash
ros2 topic pub -r 10 /w200_0120/cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.3}, angular: {z: 0.0}}"
```

Stop the command with Ctrl-C. The robot stops within the timeout once messages stop arriving.

Start every new session at low speed in an open area, with one person holding the wireless e-stop and keeping clear line of sight. Clearpath recommends staying 10 m away from the robot when possible. Never stand downhill of it.

## Mounting Sensors and Payloads
The Warthog has a large flat top on the central chassis, and that is where most payload belongs:
- **Use the central chassis for heavy items.** The drive units (rockers) articulate relative to the chassis. Each drive unit can carry at most 23 kg of extra load, and anything mounted there moves relative to the sensors on the chassis.
- **Keep the rear stop buttons accessible.** Do not mount anything that overhangs the rear and covers them.
- **Mount lidars and cameras rigidly.** A tall mast amplifies vibration and small mount flex. On Canopy, the Velodyne sits about 1.37 m above the ground and is tilted about 24 degrees down to see the ground in front of the robot. Its roll changed by about 2 degrees between test days because the mount was not rigid. At 3 m range, 1 degree of pitch error moves the ground by about 5 cm, so flat grass started to show up as obstacles. Brace tall mounts, add match marks so you can see if they moved, and recheck the extrinsics at the start of each field day.
- **Place GNSS antennas high and away from metal.** Canopy's antenna is about 1.06 m above `base_link`, offset 0.25 m forward and 0.42 m to the left. If you estimate heading from the GNSS track, remember that an antenna far from the rotation center swings sideways during turns. Model that lever arm.
- **Power.** Use the 12 V, 24 V, or 48 V rails on the breakout panel and connect payloads with the system off. An unlit rail LED usually means a blown 10 A fuse. Arms and actuators with high inrush current may need their own DC-DC converter and fuse.
- **Describe the payload in the URDF.** Add your mounts and sensors to `robot.yaml` (or a URDF extras file) so the transforms come from one source. A hand-written static transform publisher in a launch file and a different value in a calibration file will drift apart over a semester. Keep them in sync or generate one from the other.
- **Fording.** If you plan to drive through water, mount payload to the central chassis and keep bilge outlets clear.

## Troubleshooting
These are the issues that cost the Canopy team the most time, with their causes and fixes.

### Topics are visible but no messages arrive
**Symptom:** On the payload computer, `ros2 topic list` shows the Warthog topics, but `ros2 topic echo` of `/tf`, odometry, or the IMU prints nothing.

**Cause:** With default settings, Fast DDS advertises and listens on every network interface (Wi-Fi, sensor networks, Docker bridges). Discovery data makes it across, but the robot replies to addresses it cannot reach, so the data never arrives.

**Fix:** Give Fast DDS an XML profile that restricts UDP to loopback and the robot link, and add the robot as a unicast initial peer:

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

Load it with `export FASTRTPS_DEFAULT_PROFILES_FILE=/path/to/profile.xml` in every terminal (put it in `~/.bashrc`), then run `ros2 daemon stop` so the CLI daemon picks up the new settings. A stale daemon is a common reason why the profile "does not work".

### The robot computer slows down when your stack is running
**Symptom:** The Warthog's commands or TF lag, and its CPU is high whenever the payload stack is up, even when idle.

**Cause:** Every ROS 2 process on your computer is a separate DDS participant that the robot must discover and keep up with, and this traffic grows faster than the number of processes. In a Canopy bench test, 30 idle nodes created about 60,000 packets/s on the Warthog link and 68% CPU on the robot computer, against 8% with the Warthog alone.

**Fix:** Isolate your stack from the robot. Run your own nodes in a different `ROS_DOMAIN_ID` (for example `1`) with a local-only DDS profile. Then run a single `domain_bridge` process that forwards only the topics you need between domain 0 (robot) and domain 1 (your stack):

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

This also fixes the namespaced-TF problem, because the bridge remaps the robot's TF onto `/tf`. Two related settings helped under load: raise the UDP socket buffers to 4 MB (and raise `net.core.rmem_max` and `wmem_max` to match, otherwise the kernel silently caps them), and lower the writer heartbeat period to about 100 ms so lost reliable messages are resent quickly instead of after about 3 s. If your nodes accidentally run in domain 0 alongside the bridge, you get duplicate TF and `cmd_vel` loops. A launch-time check that raises an error when `ROS_DOMAIN_ID` is wrong is cheap insurance.

### Internet or SSH stops working when the Warthog is plugged in
**Symptom:** Once the robot link is up, the payload computer loses internet (for example, RTK corrections from an NTRIP caster stop) or remote SSH sessions drop.

**Cause:** The interface to the robot picked up a default route via `192.168.131.1`, which has no route to the internet.

**Fix:** Delete that default route (`sudo ip route del default via 192.168.131.1`) or set the robot connection to "never use as default route" in netplan or NetworkManager.

### The robot ignores autonomous commands, or teleop and autonomy fight
**Symptom:** Your planner publishes valid commands on `/<namespace>/cmd_vel`, but the robot does not move, moves only sometimes, or jerks between two behaviors.

**Cause:** `twist_mux` gives teleop sources higher priority than external `cmd_vel`. A Futaba transmitter that is switched on publishes continuously on `rc_teleop/cmd_vel` and overrides autonomy completely. A gamepad overrides autonomy for 0.5 s after every message while its enable button is held. If someone rests a hand on the enable button, the robot alternates between the two command sources. A second failure mode is two of your own nodes publishing to the same `cmd_vel` topic (for example, a leftover test node and the planner), which produces jittery motion.

**Fix:**
- Turn off the RC transmitter before autonomous runs, and keep hands off the gamepad enable button unless you intend to take over.
- Treat taking over with the gamepad as the intended manual override. It is a useful safety feature.
- Have exactly one node in your stack publish to the robot's `cmd_vel`. If you need your own teleop mode, route it through your planner (Canopy's planner subscribes to `/cmd_vel/teleop` and forwards it when the mode is `TELEOP`), and clear any stored plan or detour when the mode changes.
- Debug with `ros2 topic info -v /w200_0120/cmd_vel` to list all publishers, and echo `platform/cmd_vel_unstamped` to see what `twist_mux` actually sends.

### The planner never sees the e-stop
**Symptom:** Your node subscribes to `platform/emergency_stop` but never receives a message.

**Cause:** QoS mismatch. The Warthog publishes the stop state as best effort, and a reliable subscriber (the ROS 2 default) never matches a best-effort publisher.

**Fix:** Subscribe with `ReliabilityPolicy.BEST_EFFORT`, which matches both. While stopped, publish zero velocity and reset any internal command smoothing or integrators. Otherwise a turn command can wind up during the stop and run at full rate the moment the stop is released.

### Clock problems on the payload computer
**Symptom:** TF extrapolation errors, `colcon` warnings about files modified in the future, or bag timestamps that are off by days.

**Cause:** Single-board computers such as the Jetson have no battery-backed clock that survives long power-off, and no network time on a field hotspot without internet.

**Fix:** Set the time at the start of the session (`sudo timedatectl set-time "YYYY-MM-DD HH:MM:SS"`) or, better, run `chrony` and sync the payload computer to the robot computer or a GNSS time source, so all machines agree.

### Field-test workflow tips
- Run the stack inside `tmux` over SSH. A Wi-Fi dropout then does not kill the robot software.
- Write a pre-test script that brings up the network links, pings every device (Warthog, GNSS, lidar, arm), checks that the lidar is actually sending data rather than just answering ping, reads the battery level, and refuses to start if anything failed. It turns a 20-minute "why doesn't it move" session into a 30-second check.
- On a Jetson, stopping the desktop session (`sudo systemctl isolate multi-user.target`) frees noticeable CPU and RAM for perception.
- Record bags of specific topics instead of `ros2 bag record -a`. Recording everything, including raw point clouds, can starve `/tf` on a loaded computer.

## Summary
The Warthog itself is reliable. Most of the bring-up time goes into the interfaces around it: the stop system, the `192.168.131.x` network, DDS discovery across several network interfaces, the namespaced topics and TF, and the `twist_mux` priorities that let teleop override autonomy. Bring the robot up in this order: power and stops, teleop, network link, DDS profile, a minimal bridge of the topics you need, and only then your autonomy stack. Keep a battery gauge and a pre-test checklist on hand for every field day. From there, natural next steps are fusing wheel odometry, IMU, and GNSS with `robot_localization`, and adding a navigation stack such as Nav2.

## See Also:
- [Husky Interfacing and Communication](/wiki/common-platforms/husky-interfacing-and-communication/)
- [ROS 2 Navigation with the Clearpath Husky](/wiki/common-platforms/ros2-navigation-for-clearpath-husky/)
- [Interfacing with the Nvidia Orin](/wiki/common-platforms/interfacing-with-nvidia-orin/)
- [ROS 1 - ROS 2 Bridge](/wiki/interfacing/ros1-ros2-bridge/)

## Further Reading
- [Clearpath Robotics ROS 2 Getting Started](https://docs.clearpathrobotics.com/docs/ros/)
- [Fast DDS XML profiles (eProsima)](https://fast-dds.docs.eprosima.com/en/latest/fastdds/xml_configuration/xml_configuration.html)
- [domain_bridge: ROS 2 package for bridging topics across domain IDs](https://github.com/ros2/domain_bridge)
- [Project Canopy (MRSD 2026 Team J) source code](https://github.com/Project-Canopy-2026/canopy)

## References
- Clearpath Robotics, "clearpath_common: Common packages for Clearpath robots (twist_mux and W200 control configuration)," GitHub. [Online]. Available: <https://github.com/clearpathrobotics/clearpath_common> (accessed Dec. 6, 2026).
- Clearpath Robotics, "clearpath_config: Robot configuration (robot.yaml) samples and defaults," GitHub. [Online]. Available: <https://github.com/clearpathrobotics/clearpath_config> (accessed Dec. 6, 2026).
- Clearpath Robotics, "Warthog tutorials," Clearpath Robotics Documentation. [Online]. Available: <https://docs.clearpathrobotics.com/docs_robots/legacy/ros1_robots/outdoor_robots/warthog/tutorials_warthog/> (accessed Dec. 6, 2026).
- Clearpath Robotics, "Warthog user manual," Clearpath Robotics Documentation. [Online]. Available: <https://docs.clearpathrobotics.com/docs_robots/legacy/ros1_robots/outdoor_robots/warthog/user_manual_warthog/> (accessed Dec. 6, 2026).
