---
# Jekyll 'Front Matter' goes here. Most are set by default, and should NOT be
# overwritten except in special circumstances.
# You should set the date the article was last updated like this:
date: 2026-12-07 # YYYY-MM-DD
# This will be displayed at the bottom of the article
# You should set the article's title:
title: FOC Motor Control on an STM32
# The 'title' is automatically displayed at the top of the page
# and used in other parts of the site.
---
This tutorial walks through bringing up Field-Oriented Control (FOC) of a brushless motor on an STM32 microcontroller, from the first PWM edge to a motor that spins under closed-loop, encoder-based commutation. It is written for readers who have never driven a BLDC or PMSM motor with FOC. Each step explains why it exists, how to verify it before moving on, and the mistakes that cost the most time. The reference build uses an STM32G4 at 170 MHz, a six-MOSFET three-phase inverter, a 7-pole-pair 5010 outrunner and an AS5047P magnetic encoder. It ends at voltage-mode FOC; current-mode FOC is described as the next step.

## Concepts in Brief
This section covers just enough theory to follow the bring-up. For a broader comparison of motor types, see [Selecting the Right Motor for Your Application](/wiki/actuation/selecting-the-right-motor/).

### The FOC Block Chain
A full (current-mode) FOC controller runs the following chain once per PWM period:

```mermaid
flowchart LR
    S[Phase current sense<br/>Ia, Ib, Ic] --> C[Clarke<br/>abc to alpha-beta]
    C --> P[Park<br/>alpha-beta to d-q]
    E[Encoder<br/>electrical angle] --> P
    P --> PI[PI controllers<br/>Id, Iq]
    PI --> IP[Inverse Park<br/>d-q to alpha-beta]
    E --> IP
    IP --> SV[SVPWM / sine PWM]
    SV --> CCR[3 x CCR<br/>TIM1]
    CCR --> INV[Inverter + motor]
    INV --> S
```

The Clarke transform turns the three phase currents into two orthogonal components $(I_\alpha, I_\beta)$ in the stator frame. The Park transform rotates them by the rotor's electrical angle $\theta_e$, giving $(I_d, I_q)$ in the rotor frame. $I_q$ produces torque and $I_d$ does not. Both are DC quantities in steady state, so a simple PI controller can regulate them. The inverse transforms turn the PI outputs back into three duty cycles.

This tutorial builds the chain from the output end backwards: PWM first, then the angle, then a voltage-mode version of FOC that skips current sensing.

### Why the Phases Are 120° Apart
The three stator windings are physically spaced 120° (electrical) apart. Driving them with three sinusoids that are also 120° apart does two useful things:

- The currents always sum to zero, $I_a + I_b + I_c = 0$, which a star-connected motor with no neutral wire requires.
- The vector sum of the three winding fields is a field of **constant magnitude** ($\tfrac{3}{2}$ of one phase's peak) that rotates smoothly as $\theta$ advances. Six-step drive approximates this rotation with six discrete jumps.

### Electrical vs. Mechanical Angle
A motor with $p$ pole pairs has $p$ identical north–south magnet pairs. The stator cannot tell them apart, so one electrical cycle of the drive moves the rotor only $1/p$ of a revolution:

$$ \theta_e = (p \cdot \theta_m) \bmod 2\pi $$

The reference motor has 14 magnets, or $p = 7$, so every 360° of electrical angle is about 51.4° of shaft rotation. The encoder measures $\theta_m$, while every commutation calculation needs $\theta_e$.

### Field 90° Ahead of the Rotor Gives Maximum Torque
The torque on the rotor is proportional to $\sin\delta$, where $\delta$ is the angle between the stator field and the rotor's magnetic axis (the d-axis):

- At $\delta = 0$ the rotor is pulled into line with the field and produces no torque. This is a "hold".
- At $\delta = 90°$ the torque per amp is at its maximum.

In **open-loop** drive, the field rotates at a commanded rate and the rotor lags behind it by whatever angle produces enough torque to carry the load. If the load or acceleration demands more than the torque available at $\delta = 90°$, the rotor falls behind by more than 90°, the torque drops, and the motor **loses sync**: it stalls and buzzes. **FOC** avoids this by measuring $\theta_e$ and always placing the field at $\theta_e + 90°$, so the rotor can never fall behind.

### Six-Step vs. Sine vs. FOC

| Method | Angle feedback | Torque ripple | Typical use |
|---|---|---|---|
| Six-step (trapezoidal) | 3 Hall sensors or back-EMF zero crossing | High (commutation every 60°) | Drones, simple ESCs |
| Open-loop sine | None | Low, but can lose sync | Bring-up, gimbals at low load |
| FOC | Encoder (or an observer) | Lowest, with direct torque control | Robot joints, servo drives |

Six-step drive energizes two phases at a time and is simple and efficient at high speed. Sinusoidal drive gives smooth torque but, without feedback, behaves like a stepper motor. FOC adds feedback, so torque becomes something you command directly.

### Voltage-Mode vs. Current-Mode FOC
**Voltage-mode FOC** (the end point of this tutorial) places a voltage vector at $\theta_e + 90°$ with a commanded amplitude. Torque is roughly proportional to that amplitude at low speed. However, the motor current depends on the supply voltage, the winding resistance, the back-EMF and the speed, so torque is not regulated and nothing limits stall current.

**Current-mode FOC** measures the phase currents and closes PI loops on $I_d$ (usually held at 0) and $I_q$ (the torque command). That gives accurate torque, built-in current limiting, and correct field placement at speed, where inductance makes the current lag the applied voltage.

## Hardware Setup
- **MCU:** STM32G431CBU6 at 170 MHz, on an ST B-G431B-ESC1 discovery board, configured with STM32CubeMX and HAL.
- **Inverter:** the board's on-board three-phase bridge (six MOSFETs), driven from TIM1's complementary outputs (CH1–3 and CH1N–3N).
- **Motor:** 5010-size 360 KV outrunner with 7 pole pairs (14 magnets), rated for 2–6S LiPo.
- **Encoder:** AS5047P magnetic encoder using its ABI (quadrature) output at 1000 pulses/rev, which is 4000 counts/rev after ×4 decoding. The index (I) pin goes to PB8, configured as a rising-edge EXTI.
- **Bench equipment:** a current-limited bench supply at 12 V and an oscilloscope.

![The STM32G431-based motor-control board used in this tutorial, in front of the current-limited bench supply](/wiki/actuation/assets/foc-stm32-setup.jpg)

> **Safety:** always power the inverter from a supply with the current limit set low (2 A at 12 V in this build), start at a small amplitude, and touch the MOSFETs and motor after each test. A phase held at DC through a small winding resistance is close to a short circuit.

## Firmware Architecture
The firmware uses two state machines with a strict division of responsibility:

1. **The 20 kHz TIM1 update interrupt is the only code that writes the CCR (duty-cycle) registers.** It switches on a `volatile` drive mode: `OFF` (all phases at 50%, a zero-voltage brake; see below), `SPIN` (open-loop rotation), `HOLD` (field at a fixed angle) and `FOC_V` (voltage-mode FOC).
2. **`main()` runs a non-blocking application state machine** that only changes the drive mode and its parameters: `START → INDEX_SEARCH → READY`, then either `RUN` (normal build) or `ALIGN → TEST → DONE` (calibration build), plus `FAULT`.

```mermaid
stateDiagram-v2
    [*] --> START
    START --> INDEX_SEARCH
    INDEX_SEARCH --> READY: index seen
    INDEX_SEARCH --> FAULT: timeout
    READY --> RUN: normal build (offset hardcoded)
    READY --> ALIGN: calibration build
    ALIGN --> TEST
    TEST --> DONE
```

A `go_to()` helper records the entry time of every state and logs each transition, so state timing uses `HAL_GetTick()` timestamps instead of `HAL_Delay()`:

```c
volatile AppState app_state = APP_START;
uint32_t state_entry_ms;

static void go_to(AppState next)
{
    app_state = next;
    state_entry_ms = HAL_GetTick();
    printf("APP_STATE: %d DRIVE_STATE: %d\r\n", app_state, drive_state);
}

/* in a state: if (HAL_GetTick() - state_entry_ms > TIMEOUT_MS) go_to(APP_FAULT); */
```

With a single writer, the duty cycles can never be left half-updated by competing code.

### `DRIVE_OFF` Is a Brake, Not a Stop
Setting all three phases to 50% duty applies zero voltage across the windings, so a motor at rest stays at rest. However, the bridge keeps switching, and the three motor phases stay connected to each other through the MOSFETs. If the rotor is spinning when this state is entered, its back-EMF drives current around that loop and **brakes** the motor, heating the windings and MOSFETs. That makes `DRIVE_OFF` a useful brake or idle state, but it is not "off".

A real stop turns all six MOSFETs off by clearing TIM1's main output enable (MOE) bit, which lets the motor coast. This is the right behavior for `FAULT`. The reference build used the zero-voltage brake for `FAULT`; the snippet below is the recommended change:

```c
case APP_FAULT:
    drive_state = DRIVE_OFF;
    __HAL_TIM_MOE_DISABLE_UNCONDITIONALLY(&htim1);   /* all six gates off: motor coasts */
    break;
```

- Use `__HAL_TIM_MOE_DISABLE_UNCONDITIONALLY`. The plain `__HAL_TIM_MOE_DISABLE` macro only clears MOE once every channel is already disabled, so while CH1–3 and CH1N–3N are running it does nothing.
- With OSSI = 0 (as configured here), clearing MOE releases the output pins. Check that the gate driver's inputs are pulled low when the pins float, so all six MOSFETs stay off.
- Call `__HAL_TIM_MOE_ENABLE(&htim1)` to re-enable the outputs before driving again.
- Even with all gates off, the MOSFET body diodes conduct if the motor's back-EMF rises above the bus voltage, pushing current back into the supply. At 12 V with a 360 KV motor this needs speeds above the motor's no-load speed, so it is not a concern here, but it matters for higher-KV motors or motors driven by their load.

## Bring-Up, Step by Step
Each step below builds on the previous one. Do not move on until the current step's check passes.

### Step 1: Center-Aligned PWM and Dead-Time
**Why:** every later step assumes the inverter produces the duty cycle you wrote, without shoot-through, which is when the high-side and low-side MOSFETs of one leg conduct at the same time.

TIM1 configuration:
- **Center-aligned mode 1**, PSC = 0, ARR = 4250. The counter counts up to ARR and back down, so the PWM frequency is $170\,\text{MHz} / (2 \cdot 4250) = 20\,\text{kHz}$ (50 µs period). Center-aligned PWM places the three phases' switching edges symmetrically around the period center, which matters later for current sampling.
- **Repetition counter = 1.** In center-aligned mode an update event happens at both overflow and underflow. RCR = 1 skips every other one, so the update interrupt fires once per PWM period.
- **Dead-time** set in the break and dead-time settings: `DeadTime = 100`. With the clock division at 1, each step is one 170 MHz tick (5.88 ns), so this is about 590 ns.
- Start CH1–3 with `HAL_TIM_PWM_Start`, CH1N–3N with `HAL_TIMEx_PWMN_Start`, and the update interrupt with `HAL_TIM_Base_Start_IT`.

**Check:** probe the MCU pins first, before the gate driver and before connecting the motor supply. Each high/low pair should be complementary, with a visible gap where both are low (the dead-time). Then probe the phase outputs. A phase output is a **square wave** whose duty cycle follows the sine, so the sine itself is not visible directly. To see it, use an RC low-pass filter on the probe, the scope's averaging mode, or the math channel to show A−B.

### Step 2: Open-Loop Sine Drive
**Why:** this tests the inverter, the motor wiring and the duty-cycle math without any sensor in the loop.

Each phase gets a duty cycle of

$$ \text{CCR}_k = \left(0.5 + 0.5\,A\cos(\theta - k \cdot 120°)\right)\cdot \text{ARR}, \quad k = 0, 1, 2 $$

where $A \in [0, 1]$ is the amplitude. With **cosine**, $\theta = 0$ puts the field along phase A, which is the same convention the Clarke and Park transforms use.

```c
#define TWO_PI      6.28318531f
#define TWO_PI_3    2.09439510f   /* 120 deg */
#define HALF_PI     1.57079633f   /* 90 deg  */
#define PWM_FREQ    20000.0f      /* Hz, = ISR rate */

static void set_phase_voltages(float theta, float amp)
{
    const float arr = (float)__HAL_TIM_GET_AUTORELOAD(&htim1);
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_1, (uint32_t)((0.5f + 0.5f * amp * cosf(theta))            * arr));
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_2, (uint32_t)((0.5f + 0.5f * amp * cosf(theta - TWO_PI_3)) * arr));
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_3, (uint32_t)((0.5f + 0.5f * amp * cosf(theta + TWO_PI_3)) * arr));
}
```

In `SPIN` mode the ISR advances $\theta$ by $\Delta\theta = 2\pi f_e / 20\,\text{kHz}$ each period, where $f_e$ is the electrical frequency. Two things are required to reach useful speeds:

- **Ramp the speed.** A step change in $f_e$ leaves the rotor behind and it loses sync immediately.
- **Raise the amplitude with frequency (V/f).** As speed rises, back-EMF opposes the applied voltage, so a fixed amplitude produces less and less current and torque.

The open-loop step, called from the ISR every period:

```c
#define BASE_AMP    0.05f     /* amplitude at standstill       */
#define AMP_PER_HZ  0.002f    /* V/f slope, per electrical Hz  */
#define AMP_MAX     0.9f
#define ACCEL_HZ_S  20.0f     /* electrical Hz per second      */

static void open_loop_step(float freq_goal)
{
    static float theta = 0.0f, freq = 0.0f;
    const float df = ACCEL_HZ_S / PWM_FREQ;

    if (freq < freq_goal) freq = fminf(freq + df, freq_goal);
    else                  freq = fmaxf(freq - df, freq_goal);

    float amp = fminf(BASE_AMP + AMP_PER_HZ * freq, AMP_MAX);

    theta += TWO_PI * freq / PWM_FREQ;
    if (theta >= TWO_PI) theta -= TWO_PI;
    set_phase_voltages(theta, amp);
}
```

In the reference build, with a 12 V supply, the speed ramped at 20 Hz/s toward a 500 Hz electrical target. The amplitude followed $A = 0.05 + 0.002\,f_e$ and reached its 0.9 cap at 425 Hz. Open-loop drive reached about 500 Hz electrical (≈ 71 rev/s, or ≈ 4300 rpm with 7 pole pairs) before losing sync.

<video controls muted playsinline preload="metadata" style="display:block; margin:0 auto; max-width:100%; max-height:480px;" src="/wiki/actuation/assets/foc-stm32-sine-openloop.mp4">Your browser does not support embedded video.</video>

*Open-loop sine drive ramping up in speed until the rotor loses sync.*

### Step 3: Encoder to Electrical Angle
**Why:** FOC needs $\theta_e$ every period, and nearly every bug in this tutorial lives in this conversion.

TIM4 runs in **encoder mode (TI12)** with **ARR = 3999**, so the counter wraps exactly once per revolution instead of at 65535.

```c
#define ENC_COUNTS   4000.0f
#define POLE_PAIRS   7.0f
#define MECH_OFFSET  6.06f        /* rad, measured in Step 5 */

static inline float raw_mechanical_angle(void)
{
    return (float)__HAL_TIM_GET_COUNTER(&htim4) * (TWO_PI / ENC_COUNTS);
}

static inline float electrical_angle(void)
{
    float e = fmodf((raw_mechanical_angle() - MECH_OFFSET) * POLE_PAIRS, TWO_PI);
    if (e < 0.0f) e += TWO_PI;    /* fmodf keeps the sign of the dividend */
    return e;
}
```

Note that the offset is subtracted in **mechanical** units *before* multiplying by the pole pairs.

**Check:** turn the shaft slowly by hand while printing both angles. The mechanical angle should go from 0 to 2π once per revolution, and the electrical angle should wrap 7 times.

### Step 4: Index Search
**Why:** an incremental encoder starts counting from 0 wherever the shaft happens to be at power-up, so its zero means nothing. The AS5047P index pulse fires at the same shaft position every revolution and provides a repeatable reference.

At boot, the `INDEX_SEARCH` state spins the motor slowly in open loop (`SPIN` mode: 1 Hz electrical, $A = 0.08$) until the index EXTI fires. At 7 pole pairs, 1 Hz electrical is one revolution every 7 s. The EXTI handler zeroes TIM4 on the first index pulse only:

```c
void HAL_GPIO_EXTI_Callback(uint16_t pin)
{
    if (pin == GPIO_PIN_8 && !index_found) {   /* AS5047P index */
        index_found = 1;
        __HAL_TIM_SET_COUNTER(&htim4, 0);
    }
}
```

If the index has not been seen within a timeout, the state machine goes to `FAULT`. A missing index usually means a wiring problem or a motor that is not turning, and neither should be retried forever. The reference build uses a 15 s timeout, which is long enough for two full revolutions at the slow search speed. Later index pulses are ignored. Because ARR = 3999 makes the counter wrap exactly once per revolution, they would land on 0 anyway.

### Step 5: Alignment (Finding the Offset)
**Why:** the encoder's zero is somewhere arbitrary relative to the magnets. The offset that maps "encoder zero" to "electrical zero" has to be measured.

Put the drive in `HOLD` at electrical angle 0 with a small amplitude ($A = 0.08$ here, because this is DC through the windings). The rotor's d-axis lines up with the field, which by the cosine convention lies along phase A. Wait for it to settle, then record the raw mechanical angle as the offset:

```c
case APP_ALIGN:
    /* entered with drive_state = DRIVE_HOLD, hold_angle = 0, amplitude 0.08 */
    if (HAL_GetTick() - state_entry_ms > 3000) {     /* let the rotor settle */
        offset = raw_mechanical_angle();
        printf("OFFSET: %.2f\r\n", offset);
        go_to(APP_TEST);
    }
    break;
```

The reference build measured an offset of about 6.06 rad. Because the index makes the encoder zero repeatable across power cycles, the offset can be hardcoded afterwards, and the alignment state is only needed in a calibration build. Re-run it if the encoder magnet or the encoder board is moved.

### Step 6: Validating the Angle
**Why:** a single alignment point proves nothing. At electrical 0 the reading is 0 **by construction**, because that is where the offset was measured. A wrong pole-pair count, a reversed encoder direction or a units error would all still read 0 there.

Instead, `HOLD` the field at several electrical angles (1 s at each, same $A = 0.08$) and read back `electrical_angle()`. The 90° step is the most informative:
- **Reads ≈ 90°:** direction and pole-pair count are correct.
- **Reads ≈ 270°:** the encoder counts in the opposite direction to the field's rotation. Swap A/B or negate the angle.
- **Reads ≈ 180° (or another multiple):** the pole-pair count is wrong. For example, using 14 instead of 7 doubles every reading.
- **Every reading is off by the same constant:** the offset is being applied in the wrong units (see Pitfalls).

Results from the reference build:

| Commanded (electrical) | Measured (electrical) | Error |
|---|---|---|
| 0° | 360° (= 0°) | 0° |
| 90° | 95.8° | +5.8° |
| 180° | 175.1° | −4.9° |
| 270° | 272.8° | +2.8° |

All readings are within ±6° electrical, which is under 1° mechanical (6°/7). The residual error is most likely cogging torque: a weak hold field cannot pull the rotor exactly onto the commanded angle against the magnets' preferred detent positions.

### Step 7: Voltage-Mode FOC
**Why:** with a trusted $\theta_e$, the field can be placed 90° ahead of the rotor in every PWM period, which is the maximum-torque position.

The `FOC_V` case in the ISR is short:

```c
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim)
{
    if (htim->Instance != TIM1) return;

    switch (drive_state) {
    case DRIVE_OFF:   set_phase_voltages(0.0f, 0.0f);         break; /* all 50%: zero-voltage brake */
    case DRIVE_SPIN:  index_search_spin();                    break; /* 1 Hz, A = 0.08 */
    case DRIVE_HOLD:  set_phase_voltages(hold_angle, 0.08f);  break;
    case DRIVE_FOC_V: set_phase_voltages(electrical_angle() + HALF_PI, foc_amp); break;
    }
}
```

Results:
- The motor spins continuously and **cannot lose sync**, because the field follows the rotor rather than the other way round.
- It is much stronger than open-loop drive at the same amplitude, since all the current goes into producing torque.
- Using $-90°$ instead of $+90°$ reverses the direction.
- `foc_amp` acts as a throttle or torque command. The reference build ran at `foc_amp = 0.1`.

The limitation appeared quickly: at stall or with a large `foc_amp`, the current was high, because nothing in voltage mode limits it. That is the motivation for current sensing.

<video controls muted playsinline preload="metadata" style="display:block; margin:0 auto; max-width:100%; max-height:480px;" src="/wiki/actuation/assets/foc-stm32-foc-v-demo.mp4">Your browser does not support embedded video.</video>

*The motor running under voltage-mode FOC (`FOC_V`).*

## Pitfalls
These are the problems that actually cost time during the reference bring-up.

**Math and units**
- **Integer division truncates silently.** `(count * 360) / 4000U` and `4000 / 7` both lose the fraction. Do all angle math in `float`.
- **The encoder counter wraps at 65535, not once per revolution.** Set TIM4's ARR to counts − 1 (3999).
- **`fmodf` returns negative results for negative inputs.** Add 2π when the result is below zero.
- **Mechanical and electrical units mixed.** Subtracting a *mechanical* offset from an *electrical* angle gives a constant error. With the 6.06 rad offset and 7 pole pairs, the error is $6.06 \times (7 - 1) \bmod 2\pi \approx 283°$ (that is, $-77°$) at every angle. The four-angle test in Step 6 showed every reading off by the same amount, and that constant error was the clue.
- **`sin` instead of `cos`.** With `sin`, "angle 0" is not along phase A. Nothing looks wrong until the Park transform or the alignment is 90° off.
- **Double literals in the ISR.** `6.06` without an `f` is a `double`. The Cortex-M4F FPU is single-precision only, so double math falls back to slow software routines inside a 50 µs interrupt. Write `6.06f` and use `cosf` and `fmodf`.

**Architecture**
- **Multiple writers of the CCRs.** A "kill" function in `main()` that set all CCRs to 50% was overwritten by the ISR 50 µs later. Let only the ISR write CCRs; everything else changes `drive_state`. Even when it worked, 50% on all phases is a zero-voltage brake rather than off; to really stop, disable the outputs (see [`DRIVE_OFF` Is a Brake, Not a Stop](#drive_off-is-a-brake-not-a-stop)).
- **Blocking calls in interrupts.** A `printf` over a blocking UART, or a `HAL_Delay`, inside an ISR stalls the 20 kHz loop. Keep ISRs short and use `HAL_GetTick()` timestamps in `main()` instead of delays.
- **The incremental encoder's zero resets at every power-up.** Use the index pulse, or read the absolute angle over SPI.

**Power and safety**
- **Open-loop amplitude must rise with speed.** Even so, open loop at high amplitude draws a lot of current at low speed and heats the motor. Watch the supply's current limit and feel the motor.
- **Stall current.** With this duty-cycle formula the peak phase-to-neutral voltage is $A \cdot V_{bus}/2$, so at stall (no back-EMF) the peak phase current is about $A \cdot V_{bus} / R_{LL}$, where $R_{LL}$ is the line-to-line resistance. High-resistance gimbal motors tolerate this, but a low-resistance drone outrunner like the 5010 used here can draw many amps at a small $A$. The supply's current reading is lower than the phase current, so do not rely on it alone.
- **Scope grounding.** Connect the ground clip only to power ground. Probe the MCU pins first to confirm dead-time before the bridge is powered.

## Next Steps
The following steps were **not** implemented in the reference build. They are the natural route from voltage-mode to current-mode FOC:

1. **Current sensing synchronized to the PWM center.** Trigger the ADC from TIM1 (for example, through CH4 or TRGO) at the counter peak, where the low-side MOSFETs are on and switching noise is lowest.
2. **Clarke and Park on the measured currents:**
   $$ I_\alpha = I_a, \quad I_\beta = \frac{I_a + 2 I_b}{\sqrt{3}} $$
   $$ I_d = I_\alpha\cos\theta_e + I_\beta\sin\theta_e, \quad I_q = -I_\alpha\sin\theta_e + I_\beta\cos\theta_e $$
3. **PI loops on $I_d$ and $I_q$.** A common starting point is $K_p = L\,\omega_c$ and $K_i = R\,\omega_c$, where $\omega_c$ is the desired current-loop bandwidth in rad/s and $R$, $L$ are the phase resistance and inductance. This choice cancels the winding's electrical pole.
4. **Space-vector PWM**, which allows about 15% more output voltage from the same bus than plain sine PWM.
5. **A speed loop** around the $I_q$ command.
6. **Absolute angle over SPI** from the AS5047P, which removes the index search at boot.

## Summary
FOC bring-up goes most smoothly in stages, with a check that must pass at each one: verify PWM and dead-time on a scope, spin the motor open loop, convert the encoder count to an electrical angle, reference it with the index, measure the alignment offset, then validate the angle at several points before closing the loop. Voltage-mode FOC, which places the field at $\theta_e + 90°$, already gives a motor that cannot lose sync and responds to an amplitude command. Adding current sensing and $I_d$/$I_q$ PI loops turns it into true torque control. Most of the time in this build went to angle-math errors (integer division, wrapping, units and sign), and the multi-angle validation test is what found them.

## See Also:
- [Selecting the Right Motor for Your Application](/wiki/actuation/selecting-the-right-motor/)
- [Vedder Open-Source Electronic Speed Controller](/wiki/actuation/vedder-electronic-speed-controller/), an off-the-shelf controller that implements sensored and sensorless FOC
- [Motor Controller with Feedback](/wiki/actuation/motor-controller-feedback/)
- [PID Control on Arduino](/wiki/actuation/pid-control-arduino/)

## Further Reading
- [SimpleFOC documentation](https://docs.simplefoc.com/): an open-source FOC library with clear explanations of FOC theory and sensor alignment.
- [STMicroelectronics X-CUBE-MCSDK Motor Control SDK](https://www.st.com/en/embedded-software/x-cube-mcsdk.html): ST's production FOC firmware and Motor Control Workbench for STM32.

## References
- Infineon Technologies, "AS5047P datasheet." [Online]. Available: https://www.infineon.com/assets/row/public/documents/30/49/infineon-as5047p-datasheet-en.pdf
- STMicroelectronics, "RM0440 Reference manual: STM32G4 Series advanced Arm-based 32-bit MCUs." [Online]. Available: https://www.st.com/resource/en/reference_manual/rm0440-stm32g4-series-advanced-armbased-32bit-mcus-stmicroelectronics.pdf
- Texas Instruments, "Field Orientated Control of 3-Phase AC-Motors," Application Report BPRA073, 1998. [Online]. Available: https://www.ti.com/lit/an/bpra073/bpra073.pdf
