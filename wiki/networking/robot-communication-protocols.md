---
date: 2026-12-06
title: "Choosing a Robot Communication Protocol: ROS 2/DDS, gRPC, MQTT and Raw Sockets, Measured"
---
Most robot projects send data between computers, from the robot to a laptop, a headset or a cloud server. Teams usually pick what they already know, often ROS 2 topics, and find the trade-offs later when the video lags or the state stream stutters on Wi-Fi. We ran ROS 2 over DDS, gRPC, MQTT, raw TCP and UDP sockets, and QUIC on the same robot workload under emulated Wi-Fi to find out which one to use for which traffic. On our workload, Cyclone DDS, tuned Fast DDS and QUIC carried the video best, and state did best on a connection or topic of its own.

## Why the protocol choice matters

A robot link usually carries three kinds of data. Camera frames are large and replaceable, so a late frame is useless. Poses and joint states are small and frequent, and a stale pose can be worse than none. Commands are rare and must not be lost or applied twice. Reliable transports (TCP, gRPC, MQTT and reliable DDS) retransmit lost packets, but one lost packet stalls the data queued behind it on the same connection, or for DDS on the same topic. Unreliable ones (raw UDP and best-effort DDS) do not wait for repairs, but they lose data, large messages most of all. So one system often needs more than one transport.

## The options in brief

| Option | How it works | Watch out for |
|---|---|---|
| ROS 2 over DDS | RTPS, usually over UDP, with automatic discovery and per-topic [Quality of Service](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html): RELIABLE or BEST_EFFORT delivery, and a KEEP_LAST history. Fast DDS is the Jazzy default, and Cyclone DDS is a one-line switch once its package is installed | Defaults rarely suit Wi-Fi |
| gRPC | Typed Protocol Buffers streams over HTTP/2, normally one TCP connection per channel | Streams on a channel share its connection, and some libraries share connections between channels |
| MQTT | Publish and subscribe over TCP through a broker such as Mosquitto. Clients only dial out, so NATs are easy | An extra hop through the broker |
| Raw TCP and UDP | Your own framing, no dependencies | A UDP datagram larger than the MTU (about 1,500 bytes) becomes IP fragments that must all arrive. A 54 KB frame becomes about 37 |
| QUIC | Reliable, encrypted streams over UDP. A lost packet only delays the streams whose data it carried | All streams share one congestion controller |

## How we measured

Earlier benchmarks of ROS 2, DDS and MQTT [1, 2, 3] mostly used wired networks or a single machine. We replayed 45 seconds of traffic recorded from our capstone project, a robot-assisted knee surgery system that streams to an Apple Vision Pro headset: 848x480 JPEG camera frames at 13.4 per second (about 54 KB each, roughly 5.8 Mbit/s), bone poses at 40 Hz (about 97 bytes) and joint states at 39 Hz (about 91 bytes). Timing and sizes are real, and the payloads are synthetic. Each stream keeps one pending slot, so a new sample replaces any sample the transport has not accepted yet. A KEEP_LAST history of depth 1 plays a similar role in ROS 2. The receiver acknowledges every message, and the sender times the round trip on its own clock. A frame counts as *fresh* if it is acknowledged within 200 ms, about 100 ms one way, our limit for steering a robot through a video feed.

All runs used one AWS c7i.4xlarge with Ubuntu 24.04, where a "robot" and a "cloud" network namespace were joined by a Linux bridge. Following the [`netem` manual](https://man7.org/linux/man-pages/man8/tc-netem.8.html), the impairment sat on the bridge rather than on the sender:

| Condition | Delay each way | Loss each way | Bandwidth |
|---|---|---|---|
| Clean | 6 ms (about 12 ms round trip) | 0% | unlimited |
| Typical Wi-Fi | 11 ms ± 10 ms | 1% | unlimited |
| Bad Wi-Fi | 16 ms ± 30 ms | 3% | unlimited |
| Typical Wi-Fi, 8 Mbit/s | 11 ms ± 10 ms | 1% | 8 Mbit/s |

The clean case matches our lab's round trip to a cloud server. A rate setting (1 Gbit/s where no cap was wanted) keeps `netem` from reordering packets, as Wi-Fi does within one flow. Of 20,000 numbered test packets, none arrived out of order with it, against 16,437 out-of-order arrivals without it.

The socket, QUIC (quic-go 0.66), gRPC (grpc-go 1.85) and MQTT (Paho 1.5.2, Mosquitto 2.0.18) clients were written in Go, and ROS 2 Jazzy ran from Python on Fast DDS 2.14 and Cyclone DDS 0.10. We also tested fixes for defaults that misbehaved in early runs: a Fast DDS Wi-Fi profile (and each of its two settings alone), Mosquitto without Nagle's algorithm, raw TCP with a cap on unsent data, and gRPC with a channel per stream. All 18 configurations ran three times under every condition in shuffled order, 216 runs of 45 seconds, each in fresh namespaces.

## Results

![Fresh camera frames per second and 95th-percentile state latency by configuration and network condition](/assets/images/networking/robot-comm-protocols-heatmap.png)

The left panel counts fresh camera frames per second out of 13.4, and the right shows the 95th-percentile (p95) round trip for bone and joint messages.

On the clean link every option delivered all 13.4 frames per second and kept state within a millisecond or two of the 12 ms path, apart from an MQTT delay covered below. Typical Wi-Fi is where they separate. Repeated runs there agreed within 1.5 frames per second and about 40% on state latency, except gRPC and MQTT state latency, which varied up to twofold. DDS rows are reliable unless marked. Between them, the heatmap and the table below cover all 18 configurations.

| Configuration | Fresh frames/s | Frames delivered | Camera p95 (ms) | State delivered | State p95 (ms) |
|---|---|---|---|---|---|
| Raw TCP | 0.1 | 57% | 1,057 | 99.8% | 68 |
| Raw TCP, 16 KB unsent cap | 1.4 | 60% | 427 | 99.8% | 68 |
| Raw UDP | 4.3 | 32% | 64 | 97.7% | 52 |
| QUIC | 7.8 | 77% | 248 | 99.8% | 74 |
| gRPC, one channel | 0.2 | 62% | 1,140 | 99.8% | 773 |
| gRPC, channel per stream | 0.4 | 58% | 1,383 | 99.8% | 69 |
| MQTT QoS 0 | 0.3 | 63% | 1,554 | 55.2% | 1,513 |
| MQTT QoS 1 | 3.5 | 51% | 321 | 17.4% | 262 |
| Fast DDS defaults | 1.7 | 31% | 2,465 | 98.9% | 2,287 |
| Fast DDS, 100 ms heartbeat only | 4.9 | 37% | 124 | 99.2% | 74 |
| Fast DDS, 1,400-byte messages only | 5.2 | 99% | 2,281 | 99.0% | 2,266 |
| Fast DDS tuned (both settings) | 13.2 | 99% | 117 | 99.2% | 87 |
| Cyclone DDS defaults | 11.9 | 89% | 104 | 99.1% | 59 |
| Cyclone DDS, best effort | 9.1 | 68% | 63 | 98.0% | 55 |

![Round-trip latency distributions for camera frames and bone poses under typical Wi-Fi](/assets/images/networking/robot-comm-protocols-cdf-typical.png)

In these typical Wi-Fi latency curves, a line that stops below 1.0 means the remaining samples never arrived.

### 1. One percent random loss starves a single TCP connection

TCP treats each lost packet as congestion and slows down. A classic model of TCP [4] caps one connection at roughly 3.5 to 5 Mbit/s for 1% loss and our 30 to 40 ms round trip, below the camera's 5.8 Mbit/s. Raw TCP, gRPC and MQTT all carry the video over one TCP connection, so they fell behind and delivered almost no fresh frames. QUIC also slows down on loss but kept 7.8 fresh frames per second. DDS has no TCP-style congestion control. With the KEEP_LAST settings used here it kept sending at the rate the application published and repaired what was lost, so Cyclone and tuned Fast DDS held 11.9 and 13.2 fresh frames per second. That also means DDS will not back off on a truly congested network.

Frames also waited in the kernel's send buffer, which Linux lets grow to 4 MB, or five to six seconds of this video, where our newest-wins slot could not drop them. Setting `TCP_NOTSENT_LOWAT` to 16 KB keeps that backlog small and cut camera p95 from 1,057 ms to 427 ms, but it cannot lift the throughput cap.

### 2. Keep video off the connection that carries your state

A gRPC channel multiplexes its streams over one TCP connection, and an MQTT client sends everything through one connection to the broker, so small messages queue behind the video. State p95 was 773 ms with one gRPC channel and 69 ms with a channel per stream. MQTT QoS 0 was worse. Our sender had to drop 45% of state samples before they could be sent, and the rest took 1.5 s at p95. With gRPC, open a separate channel for each high-rate stream (and check that your library really gives it its own connection). With MQTT, use a separate client, with its own connection and client ID, for anything large.

### 3. Large messages must not be IP-fragmented on a lossy link

Each 54 KB raw UDP frame crossed the network as about 37 IP fragments, and losing any fragment loses the frame. At 1% loss about two thirds of frames should survive, but only 32% did. Over three runs the kernel reported about 34,000 reassembly failures, only 155 of them timeouts, against 584 frames reassembled, which is consistent with its reassembly memory filling up with incomplete frames. Fast DDS does the same by default, because its UDP transport allows messages of up to 65,500 bytes. According to its [documentation](https://github.com/eclipse-cyclonedds/cyclonedds/blob/releases/0.10.x/docs/manual/options.md), Cyclone DDS sends 1,344-byte fragments in datagrams of at most about 14.7 KB (still about ten packets on the network) and can resend single missing fragments. It lost far less.

### 4. ROS 2's default Fast DDS needs two settings for Wi-Fi

Default Fast DDS had state p95 over 2 seconds on every lossy condition, from two separate problems. Whole frames went out as single datagrams, so only 31% arrived, and a 1,400-byte message limit raised that to 99%. A reliable writer also sends heartbeats, which readers use to request lost samples, only every 3 seconds by default. Bone poses took 2.3 s at p95, and a 100 ms heartbeat alone brought that down to 71 ms, which points to slow loss repair. With both settings Fast DDS gave the best camera result we measured, 13.2 fresh frames per second, but sent 2.2 bytes per payload byte on typical Wi-Fi (about 1.4 on the other lossy links and 1.2 on the clean link). Cyclone's defaults came close with almost no extra traffic.

### 5. Best effort trades completeness for latency

Best-effort Cyclone DDS delivered only 68% of frames and lost about 2% of state samples, but state p95 dropped slightly, from 59 ms to 55 ms. A lost pose at 40 Hz is replaced within about 25 ms, so best effort often suits newest-wins state. Video got more usable frames from reliable delivery with fast repair.

### 6. Check the defaults

Mosquitto leaves Nagle's algorithm on by default, which added about 18 ms to the median message on the clean link and 33 ms at p95 until we set `set_tcp_nodelay true`. Our own MQTT QoS 1 publisher waited for the broker's acknowledgement before sending the next message, so it sent one message per round trip and delivered only 17% of state samples on typical Wi-Fi.

### Bad Wi-Fi and capped bandwidth

On bad Wi-Fi (3% loss) nothing delivered usable JPEG video (the best was 3.6 fresh frames per second), so use a video codec such as H.264 there. State stayed at roughly 140 to 280 ms on every transport that kept it apart from the video, except Fast DDS without the heartbeat change. Under the 8 Mbit/s cap, Cyclone DDS did best (9.7 fresh frames per second, 115 ms state), and QUIC led the congestion-controlled options.

## Decision matrix

The video and state rows come from our measurements, apart from the codec advice. The other rows rest on how the protocols work, not on this benchmark.

| Traffic | Good choices | Avoid |
|---|---|---|
| Live video or point clouds | A video codec over RTP for video (see the GStreamer article below), otherwise Cyclone or tuned Fast DDS, or QUIC outside ROS | One TCP connection on a lossy link, frame-sized UDP datagrams, default Fast DDS |
| Control-rate state such as poses (we measured 40 Hz) | Its own TCP connection or QUIC stream, or a Cyclone or tuned Fast DDS topic. Best effort is fine when only the newest sample matters | A gRPC or MQTT connection shared with video |
| Commands and events | Reliable delivery (gRPC calls, ROS 2 services, MQTT QoS 1) with an ID on each command so a retry is not applied twice | Best effort, or an emergency stop over Wi-Fi alone |
| Cloud telemetry | MQTT with `set_tcp_nodelay` | DDS discovery across the internet, which usually needs a discovery server, configured unicast peers or a bridge |
| Clients that are not ROS machines (headsets, phones) | gRPC, or QUIC for streams | DDS on devices that support it poorly |

## Practical settings

**Switch ROS 2 to Cyclone DDS** on every machine before starting nodes:

```bash
sudo apt install ros-jazzy-rmw-cyclonedds-cpp
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

**Or tune Fast DDS for Wi-Fi.** Save this profile as `~/fastdds_wifi.xml` and run `export FASTRTPS_DEFAULT_PROFILES_FILE=~/fastdds_wifi.xml` on every machine. Its transport block also turns off shared memory, so nodes on the same computer talk over loopback. Keeping only the `data_writer` block brings shared memory back but also drops the 1,400-byte limit.

```xml
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>udp_mtu</transport_id>
      <type>UDPv4</type>
      <maxMessageSize>1400</maxMessageSize>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="participant_wifi" is_default_profile="true">
    <rtps>
      <userTransports>
        <transport_id>udp_mtu</transport_id>
      </userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
  <data_writer profile_name="writer_wifi" is_default_profile="true">
    <times>
      <heartbeatPeriod>
        <sec>0</sec>
        <nanosec>100000000</nanosec>
      </heartbeatPeriod>
    </times>
  </data_writer>
</profiles>
```

**Turn off Nagle in Mosquitto.** Add `set_tcp_nodelay true` to `/etc/mosquitto/mosquitto.conf` and restart the broker.

**Stop TCP from queueing stale frames.** With the not-sent low-water mark set, a send blocks (or returns `EAGAIN` on a non-blocking socket) instead of buffering seconds of video, so your application must drop older frames while it waits:

```python
import socket
sock = socket.create_connection(("10.0.0.2", 6000))
sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NOTSENT_LOWAT, 16384)  # Linux only
```

**Test on a bad network at your desk.** Run this on a Linux machine or bridge between the robot and the receiver, not on the sender itself (see the pitfalls below). Replace `eth0` with the interface that carries robot traffic, keep your SSH session on another one, and remove the setting afterwards with `sudo tc qdisc del dev eth0 root`:

```bash
sudo tc qdisc add dev eth0 root netem delay 11ms 10ms distribution normal loss 1% rate 1gbit
```

## Pitfalls we hit while measuring

- With `netem` on each endpoint's own interface, raw TCP showed 6.7 fresh frames per second. With the same settings on a bridge it showed 0.1, so put the impairment between the endpoints.
- Fast DDS uses shared memory between processes on one computer, so a local test can skip the network entirely. `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` forces real UDP.
- Segmentation offload merges packets into 64 KB super-packets that `netem` drops as one, which hides loss. We turned off GSO, TSO, GRO and UDP segmentation with `ethtool -K`.

## Limitations

Everything ran on one computer over emulated networks. Real Wi-Fi retransmits at the radio layer, so it usually loses fewer packets but shows larger delay spikes than `netem`, and TCP-based options will do better on a strong link. Our 1% loss describes a weak or crowded link, which is when demos tend to fail. The workload is one robot's traffic with synthetic payloads, ROS 2 ran from Python, each configuration ran three times, and we tested only the defaults plus the fixes shown. For raw UDP and best-effort DDS a lost acknowledgement also counts as a lost sample, so their delivery figures are about one percentage point pessimistic.

## Summary

On a clean network every option we tested is fast enough. On a lossy link the differences are large, and they come mostly from how each protocol reacts to one lost packet. Give state its own channel, keep high-bitrate streams off single TCP connections and out of frame-sized datagrams, and check your defaults. For ROS 2 on Wi-Fi, use Cyclone DDS or the Fast DDS profile above. Outside ROS, QUIC was the strongest transport we measured for mixed video and state.

## See also

- [Running ROS over Multiple Machines](/wiki/networking/ros-distributed/): multi-computer setup for ROS 1, much of it still relevant to ROS 2.
- [ROCON Multi-master Framework](/wiki/networking/rocon-multi-master/): linking several ROS 1 robots.
- [Real-Time Video Processing on Jetson with GStreamer](/wiki/networking/gstreamer-jetson-realtime-video/): hardware-encoded H.264 over RTP, the better route for video.
- [Setting up WiFi Hotspot at Boot for Linux Devices](/wiki/networking/wifi-hotspot/): giving a robot its own network to cut contention.
- [micro-ROS for ROS2 on Microcontrollers](/wiki/interfacing/microros-for-ros2-on-microcontrollers/): how ROS 2 reaches microcontrollers.

## References

1. Y. Maruyama et al., "Exploring the performance of ROS2," *Proc. 13th International Conference on Embedded Software (EMSOFT)*, 2016. [doi:10.1145/2968478.2968502](https://doi.org/10.1145/2968478.2968502)
2. T. Kronauer et al., "Latency Analysis of ROS2 Multi-Node Systems," 2021. [arXiv:2101.02074](https://arxiv.org/abs/2101.02074)
3. S. Profanter et al., "OPC UA versus ROS, DDS, and MQTT: Performance Evaluation of Industry 4.0 Protocols," *IEEE International Conference on Industrial Technology (ICIT)*, 2019. [doi:10.1109/ICIT.2019.8755050](https://doi.org/10.1109/ICIT.2019.8755050)
4. M. Mathis et al., "The macroscopic behavior of the TCP congestion avoidance algorithm," *ACM SIGCOMM Computer Communication Review*, vol. 27, no. 3, 1997. [doi:10.1145/263932.264023](https://doi.org/10.1145/263932.264023)
