/* litewing_audio_task.h — drop-in stereo audio streamer for LiteWing Arduino
 * flight firmware (ESP32-S3). Adds dual-INMP441 capture + TCP streaming
 * WITHOUT touching the flight loop.
 *
 * What it does:
 *  - Inits I2S (32-bit stereo RX) on free LiteWing GPIOs (see defines below)
 *  - Attaches a TCP server on port 8000 to the EXISTING WiFi interface.
 *    If the flight firmware started no AP of its own, it starts the
 *    DRONE_AUDIO AP as a fallback so a laptop can still connect.
 *  - Runs the streamer on Core 0 (flight loop() stays on Core 1), so audio
 *    buffering can never stall stabilization or motor output.
 *
 * Protocol (matches esp32_client.py / drone_app_qt.py):
 *    repeating [MAGIC 4B][512 stereo frames L,R int16 = 2048 B], 16 kHz.
 *    LEFT = main mic (L/R pin -> GND), RIGHT = ref mic (L/R pin -> 3V3).
 *
 * SAFETY: this module NEVER touches motors, IMU, or PID state. If WiFi
 * drops, the laptop app keeps partial audio; flight control is unaffected.
 *
 * Integration (2 lines in your flight .ino setup()):
 *    #include "litewing_audio_task.h"
 *    ...
 *    void setup() {
 *      ... your existing flight setup ...
 *      startDroneAudioTask();   // call LAST in setup()
 *    }
 *
 * Wiring (star from the LiteWing board, each mic's wires stay on its side):
 *    SCK/WS/SD + GND branch left to MAIN mic, branch right to REF mic.
 *    MAIN mic L/R -> GND (LEFT channel), REF mic L/R -> 3V3 (RIGHT channel).
 *    Power each mic with 3V3 + GND from its own side.
 */
#ifndef LITEWING_AUDIO_TASK_H
#define LITEWING_AUDIO_TASK_H

#include <WiFi.h>
#include <esp_wifi.h>
#include <driver/i2s.h>

// ---- pins: free general GPIOs on LiteWing (motors 3-6, I2C 10/11,
// ---- USB 19/20, UART 17/18 + 43/44, SPI 35/36/37/42, I2C1 40/41 avoided)
#define AUDIO_I2S_SCK   1
#define AUDIO_I2S_WS    16
#define AUDIO_I2S_SD    13
// Single-mic runs (one mic on LEFT, L/R -> GND): the empty RIGHT channel
// is zeroed so the desktop pipeline degrades to single-mic mode instead
// of cancelling against garbage. Set 0 when both mics are wired.
#define AUDIO_SINGLE_MIC 1
#define AUDIO_SAMPLE_RATE   16000
#define AUDIO_FRAME_SAMPLES 512   // stereo frames per packet

// ---- network
#define AUDIO_TCP_PORT  8000
#define AUDIO_AP_SSID   "DRONE_AUDIO"
#define AUDIO_AP_PASS   "drone1234"
#define AUDIO_AP_CHANNEL 1        // match your ESP-NOW/control channel

static const uint8_t AUDIO_MAGIC[4] = {0xAA, 0x55, 0xA5, 0x5A};
static WiFiServer audioServer(AUDIO_TCP_PORT);

// 512 stereo frames: int32 I2S words in, int16 PCM out (static: not on stack)
static int32_t audioRaw[AUDIO_FRAME_SAMPLES * 2];
static int16_t audioPcm[AUDIO_FRAME_SAMPLES * 2];

static void audioTask(void *arg) {
  for (;;) {
    WiFiClient client = audioServer.available();
    if (!client) {
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }
    client.setNoDelay(true);
    size_t n = 0;
    while (client.connected()) {
      if (i2s_read(I2S_NUM_0, (void *)audioRaw, sizeof(audioRaw), &n,
                   pdMS_TO_TICKS(200)) != ESP_OK || n == 0) {
        continue;  // I2S timeout: keep flight loop untouched, retry
      }
      int words = n / sizeof(int32_t);
      for (int i = 0; i < words; i++) {
        int32_t s = audioRaw[i] >> 16;  // >>16 = +0 dB, bit-exact, no clip
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        audioPcm[i] = (int16_t)s;
      }
#if AUDIO_SINGLE_MIC
      // Single-mic run: latch onto the UNDRIVEN (near-silent) channel by
      // energy ratio and zero it, so the pipeline degrades to single-mic
      // mode instead of cancelling against a floating line. Order-proof:
      // works whether the mic sits on LEFT or RIGHT slots. Two live mics
      // stay within ~4x energy of each other, so a forgotten flag cannot
      // mute a real channel — it simply never latches.
      {
        static int single_zero_idx = -1;
        if (single_zero_idx < 0) {
          double e0 = 0.0, e1 = 0.0;
          for (int i = 0; i < words; i++) {
            double v = (double)audioPcm[i];
            if (i & 1) e1 += v * v; else e0 += v * v;
          }
          double hi = e0 > e1 ? e0 : e1, lo = e0 > e1 ? e1 : e0;
          if (hi > 1e7 && hi > 4.0 * lo)
            single_zero_idx = (e0 > e1) ? 1 : 0;
        }
        if (single_zero_idx >= 0)
          for (int i = single_zero_idx; i < words; i += 2) audioPcm[i] = 0;
      }
#endif
      client.write(AUDIO_MAGIC, 4);
      client.write((uint8_t *)audioPcm, words * sizeof(int16_t));
      taskYIELD();
    }
    client.stop();
  }
}

// Call once, LAST in the flight setup(). Safe to call after ANY WiFi state.
static void startDroneAudioTask() {
  // Radio: never sleep mid-stream. Attaches to existing AP if flight
  // firmware already started one; otherwise starts the fallback AP.
  if (!(WiFi.getMode() & WIFI_AP)) {
    WiFi.softAP(AUDIO_AP_SSID, AUDIO_AP_PASS, AUDIO_AP_CHANNEL);
  }
  WiFi.setSleep(false);
  esp_wifi_set_ps(WIFI_PS_NONE);
  audioServer.begin();

  i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = AUDIO_SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = 0,
    .dma_buf_count = 8,
    .dma_buf_len = 512,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  i2s_pin_config_t pins = {
    .bck_io_num = AUDIO_I2S_SCK, .ws_io_num = AUDIO_I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE, .data_in_num = AUDIO_I2S_SD
  };
  i2s_driver_install(I2S_NUM_0, &cfg, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &pins);
  i2s_set_clk(I2S_NUM_0, AUDIO_SAMPLE_RATE, I2S_BITS_PER_SAMPLE_32BIT,
              I2S_CHANNEL_STEREO);
  i2s_zero_dma_buffer(I2S_NUM_0);

  // Core 0 = audio. Flight loop() stays on Core 1 at higher priority.
  xTaskCreatePinnedToCore(audioTask, "drone_audio", 8192, NULL, 1, NULL, 0);
  Serial.println("AUDIO: stereo streamer on Core 0, port 8000");
}

#endif  // LITEWING_AUDIO_TASK_H
