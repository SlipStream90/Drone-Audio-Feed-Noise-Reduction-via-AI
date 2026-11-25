/* litewing_auto_demo.ino — ONE flash: autonomous square flight + stereo audio.
 *
 * What it does: 10 s countdown (clear the area) -> auto takeoff -> hover ->
 * flies a repetitive square (tilt 5 deg per leg with hover pauses) -> auto
 * land -> disarm. The 2x INMP441 mics stream stereo to the laptop the whole
 * time (Core 0), flight stabilization runs on Core 1.
 *
 * NO phone needed. NO tuning needed: stabilization, PID gains, motor mixer,
 * and IMU code are LiteWing's own, reused untouched.
 *
 * ---- REQUIRED FILES (all in this sketch folder) ----
 *   litewing_auto_demo.ino   (this file)
 *   read_YPR.h, PID.h, motors.h
 *       <- copy from LiteWing repo: LiteWing-Arduino/LiteWing-Arduino-Drone-V1.0/
 *   litewing_audio_task.h    <- in THIS repo (NLMS+AI_test/), copy it here
 * Arduino libraries: MPU6050 (by Electronic Cats). Board: "ESP32S3 Dev
 * Module", USB CDC On Boot: Enabled. Arduino-ESP32 core 2.0.x.
 *
 * ---- WIRING (each mic's wires stay on its side, star from the board) ----
 *   SCK GPIO1, WS GPIO16, SD GPIO13 -> BOTH mics (branch L and R, no cross)
 *   LEFT  mic: L/R -> GND ( = main channel)   |  3V3 + GND from left side
 *   RIGHT mic: L/R -> 3V3 ( = ref channel)    |  3V3 + GND from right side
 *
 * ---- SAFETY (read before props on) ----
 *  1. PROPS OFF first: upload, open serial @115200, confirm "AUDIO:" line,
 *     laptop Test link OK, 3 s capture works, countdown runs, motors twitch
 *     in the same order as stock (brown, pink, blue, yellow).
 *  2. TETHER the drone (string to a heavy table) for the first flight.
 *  3. ONE knob to tune: HOVER_THROTTLE below. Start 1450. If it climbs,
 *     lower 50; if it sinks, raise 50. Two tethered hops max.
 *  4. LOPTOP KILL: this sketch also listens on TCP 8001. Any connection
 *     disarms instantly. Keep this ready in a terminal:
 *       python -c "import socket;socket.create_connection(('192.168.4.1',8001))"
 *     (or join DRONE_AUDIO / flight AP first — same network as audio).
 *  5. Auto-rails in code: 30-deg tilt failsafe, 60 s mission cap, auto-land.
 *     If the square comes out mirrored/rotated, that is only sign/drift —
 *     still a square; swap LEG signs to mirror it back.
 */

#include <Wire.h>
#include <MPU6050.h>
#include "read_YPR.h"
#include "PID.h"
#include "motors.h"
#include "litewing_audio_task.h"

MPU6050 mpu;
float loop_time = 0.01;
unsigned long last_loop_time = 0;

// ---------------- mission tuning (ONE knob: HOVER_THROTTLE) ----------------
#define HOVER_THROTTLE 1520   // start here; tune +-50 tethered (range 1300-1600)
#define ROLL_TRIM      0.0f   // deg: counter constant sideways drift (try +-1.5)
#define PITCH_TRIM     0.0f   // deg: counter constant fore/aft drift (try +-1.5)
#define ARM_DELAY_S    10      // countdown before spin-up: clear the area
#define TAKEOFF_RAMP_S 3
#define LEG_TILT_DEG   5.0f    // translation tilt per square leg
#define LEG_TIME_S     2.5f    // seconds per leg
#define HOVER_SEG_S    2.0f    // hover pause between legs
#define LAND_RAMP_S    4
#define MISSION_CAP_S  240     // hard cap from arm -> forced land
#define LAPS           7       // square repetitions before landing (PATTERN 1)
#define PATTERN        0       // 0 = hover in place (most stable), 1 = square
#define LEG_TILT_DEG   3.5f    // translation tilt per square leg (was 5)
#define SLEW_DEG_S     4.0f    // setpoint slew: no step-jumps into tilts
#define HOVER_TIME_S   40.0f   // hover-mode flight time before landing
#define TILT_FAIL_DEG  30.0f   // tilt failsafe threshold

// Square legs: {roll, pitch, seconds}. Symmetric set draws a closed square
// under ANY axis sign convention (worst case: mirrored, still a square).
struct Leg { float roll; float pitch; float secs; };
static const Leg SQUARE[] = {
  {0, 0, HOVER_SEG_S},
  {0, LEG_TILT_DEG, LEG_TIME_S}, {0, 0, HOVER_SEG_S},
  {LEG_TILT_DEG, 0, LEG_TIME_S}, {0, 0, HOVER_SEG_S},
  {0, -LEG_TILT_DEG, LEG_TIME_S}, {0, 0, HOVER_SEG_S},
  {-LEG_TILT_DEG, 0, LEG_TIME_S}, {0, 0, HOVER_SEG_S + 1.0f},
};
static const int N_LEGS = sizeof(SQUARE) / sizeof(SQUARE[0]);

enum Phase { COUNTDOWN, TAKEOFF, FLY, LAND, DONE, ABORT };
static Phase phase = COUNTDOWN;
static unsigned long phaseStart = 0;
static unsigned long armTime = 0;
static int legIdx = 0;
static int lap = 0;
static float cmd_roll = 0, cmd_pitch = 0;  // eased setpoints (no jerks)

static float easeToward(float cur, float tgt, float maxStep) {
  if (tgt > cur + maxStep) return cur + maxStep;
  if (tgt < cur - maxStep) return cur - maxStep;
  return tgt;
}
static unsigned long tiltFailStart = 0;
static int lastCountSec = -1;
static WiFiServer killServer(8001);  // any connection here = instant disarm

static void resetITerms() {
  Roll_Angle_I_term = Pitch_Angle_I_term = 0;
  Roll_Rate_I_term = Pitch_Rate_I_term = Yaw_Rate_I_term = 0;
}

static void enterPhase(Phase p) {
  phase = p;
  phaseStart = millis();
  resetITerms();
}

static float phaseSecs() { return (millis() - phaseStart) / 1000.0f; }

void setup() {
  Serial.begin(115200);

  // IMU (LiteWing's own init, untouched)
  Wire.begin(11, 10);      // SDA GPIO11, SCL GPIO10
  Wire.setClock(400000);
  Serial.println("Initializing MPU6050...");
  mpu.initialize();
  mpu.setDLPFMode(MPU6050_DLPF_BW_42);
  mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_8);
  mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_500);
  calibrateMPU();
  setupMPU();
  initializeMotors();      // includes per-motor twitch test

  // Audio streaming on Core 0 (flight loop stays on Core 1). Attaches to
  // existing flight AP, or starts DRONE_AUDIO fallback. Laptop kill port.
  startDroneAudioTask();
  killServer.begin();

  throttle = 100;          // disarmed
  Desired_Roll_Angle = Desired_Pitch_Angle = 0;
  Desired_Yaw_Rate = 0;
  Roll_Trim = ROLL_TRIM;   // airframe trim, no need to touch PID.h
  Pitch_Trim = PITCH_TRIM;
  enterPhase(COUNTDOWN);
  Serial.println("AUTO-DEMO: 10 s countdown. CLEAR THE AREA.");
  last_loop_time = micros();
}

void loop() {
  // ---- laptop kill switch (non-blocking): any TCP connect to :8001 disarms
  if (killServer.hasClient()) {
    WiFiClient k = killServer.available();
    if (k) { k.stop(); }
    if (phase != DONE && phase != ABORT) {
      Serial.println("KILL received -> disarm");
      enterPhase(ABORT);
    }
  }

  // ---- stabilization core (LiteWing's own chain, untouched math) ----
  unsigned long now_us = micros();
  loop_time = (now_us - last_loop_time) / 1000000.0f;
  last_loop_time = now_us;
  if (loop_time > 0.1f) loop_time = 0.01f;

  updateAngles();
  calculateAnglePID();
  calculateRatePID();

  // ---- mission state machine (only writes setpoints + throttle) ----
  float t = phaseSecs();

  switch (phase) {
    case COUNTDOWN: {
      throttle = 100;  // disarmed
      int secLeft = ARM_DELAY_S - (int)t;
      if (secLeft != lastCountSec && secLeft >= 0) {
        lastCountSec = secLeft;
        Serial.print("T-"); Serial.println(secLeft);
      }
      if (t >= ARM_DELAY_S) {
        armTime = millis();
        Serial.println("ARMED. Takeoff.");
        enterPhase(TAKEOFF);
      }
      break;
    }

    case TAKEOFF: {
      float f = t / TAKEOFF_RAMP_S;
      if (f >= 1.0f) { enterPhase(FLY); legIdx = 0; lap = 0; break; }
      throttle = 100 + (int)((HOVER_THROTTLE - 100) * f);
      cmd_roll = easeToward(cmd_roll, 0, SLEW_DEG_S * loop_time);
      cmd_pitch = easeToward(cmd_pitch, 0, SLEW_DEG_S * loop_time);
      Desired_Roll_Angle = cmd_roll;
      Desired_Pitch_Angle = cmd_pitch;
      break;
    }

    case FLY: {
      throttle = HOVER_THROTTLE;
      float tgt_roll = 0, tgt_pitch = 0;
      bool segDone = false;
      if (PATTERN == 0) {
        segDone = (t >= HOVER_TIME_S);  // pure hover, then land
      } else if (legIdx < N_LEGS) {
        tgt_roll = SQUARE[legIdx].roll;
        tgt_pitch = SQUARE[legIdx].pitch;
        segDone = (t >= SQUARE[legIdx].secs);
      } else if (++lap < LAPS) {
        Serial.print("Lap "); Serial.print(lap + 1);
        Serial.print("/"); Serial.println(LAPS);
        legIdx = 0;
        enterPhase(FLY);
        break;
      } else {
        Serial.println("Squares done. Landing.");
        enterPhase(LAND);
        break;
      }
      // ease setpoints toward target: tilt fades in/out, never steps
      cmd_roll = easeToward(cmd_roll, tgt_roll, SLEW_DEG_S * loop_time);
      cmd_pitch = easeToward(cmd_pitch, tgt_pitch, SLEW_DEG_S * loop_time);
      Desired_Roll_Angle = cmd_roll;
      Desired_Pitch_Angle = cmd_pitch;
      if (segDone) { legIdx++; enterPhase(FLY); }
      if ((millis() - armTime) / 1000.0f > MISSION_CAP_S) {
        Serial.println("Mission cap -> land");
        enterPhase(LAND);
      }
      break;
    }

    case LAND: {
      float f = t / LAND_RAMP_S;
      if (f >= 1.0f) {
        throttle = 100;
        Serial.println("LANDED. Disarmed. Audio still streaming.");
        enterPhase(DONE);
        break;
      }
      throttle = HOVER_THROTTLE -
                 (int)((HOVER_THROTTLE - 100) * f);
      cmd_roll = easeToward(cmd_roll, 0, SLEW_DEG_S * loop_time);
      cmd_pitch = easeToward(cmd_pitch, 0, SLEW_DEG_S * loop_time);
      Desired_Roll_Angle = cmd_roll;
      Desired_Pitch_Angle = cmd_pitch;
      break;
    }

    case ABORT:
      throttle = 100;  // instant disarm; I-terms reset in writeToMotors
      Desired_Roll_Angle = Desired_Pitch_Angle = 0;
      break;

    case DONE:
      throttle = 100;
      break;
  }

  // ---- tilt failsafe: >30 deg sustained 500 ms while armed -> cut ----
  if ((phase == TAKEOFF || phase == FLY || phase == LAND) &&
      (fabs(Kalman_Roll_Angle) > TILT_FAIL_DEG ||
       fabs(Kalman_Pitch_Angle) > TILT_FAIL_DEG)) {
    if (tiltFailStart == 0) tiltFailStart = millis();
    if (millis() - tiltFailStart > 500) {
      Serial.println("TILT FAILSAFE -> disarm");
      enterPhase(ABORT);
    }
  } else {
    tiltFailStart = 0;
  }

  calculateMotorOutputs();
  writeToMotors();
}
