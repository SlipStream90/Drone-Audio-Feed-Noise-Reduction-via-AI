/* ESP32 dual-mic streamer -> matches esp32_client.py / drone_app_qt.py
 *
 *  - TWO I2S INMP441 microphones on one shared I2S bus, 16 kHz stereo:
 *      MAIN mic (speech + drone noise, near camera)  -> LEFT  (L/R pin = GND)
 *      REF  mic (drone noise only, on motor arm)     -> RIGHT (L/R pin = 3V3)
 *    Both mics share SCK / WS / SD lines; the L/R pin makes each mic drive
 *    only its own WS phase, so the ESP32 receives interleaved L,R samples.
 *  - WiFi access point "DRONE_AUDIO" (default IP 192.168.4.1)
 *  - TCP server on port 8000 streaming framed stereo PCM:
 *        [MAGIC 4B][512 stereo frames = L,R,L,R... int16 = 2048 B] repeated
 *    MAGIC = AA 55 A5 5A
 *    In the desktop app select Channels = "Stereo (main+ref)" so the NLMS
 *    stage uses RIGHT as the noise reference for LEFT.
 *
 *  Wiring (both mics): SCK=GPIO14, WS=GPIO15, SD=GPIO32 (shared), VDD=3V3.
 *    MAIN mic L/R -> GND   |   REF mic L/R -> 3V3
 *  Board: "ESP32 Dev Module", Arduino core. No extra libraries needed.
 */
#include <WiFi.h>
#include <esp_wifi.h>
#include <driver/i2s.h>

#define AP_SSID   "DRONE_AUDIO"
#define AP_PASS   "drone1234"
#define TCP_PORT  8000

#define I2S_WS    15
#define I2S_SCK   14
#define I2S_SD    32          // shared by both mics
#define SAMPLE_RATE   16000
#define FRAME_SAMPLES 512     // stereo frames per packet (L+R pairs)

// Bit shift: INMP441 emits 24-bit audio left-justified in each 32-bit I2S
// word (bits 31..8, lower byte zero). >>16 keeps the top 16 bits = the
// bit-exact conversion. Smaller shifts add digital gain AND clip:
//   >>16 = +0 dB,  clips only on true acoustic overload  (USE THIS on drone)
//   >>14 = +12 dB, clips 24-bit content above -12 dBFS
//   >>13 = +18 dB, clips 24-bit content above -18 dBFS
//   >>11 = +30 dB, clips 24-bit content above -30 dBFS (room-speech only!)
// A drone mic sees very hot motor levels, so >>16 is correct: speech ~30 dB
// below the motors still sits ~50 dB above the 16-bit noise floor, which is
// plenty for the NLMS + AI stages. Raise gain only if measured motor peaks
// sit below -30 dBFS in the captured int16 stream.
#define PCM_SHIFT 16

static const uint8_t MAGIC[4] = {0xAA, 0x55, 0xA5, 0x5A};
WiFiServer server(TCP_PORT);

void setup() {
  Serial.begin(115200);
  WiFi.softAP(AP_SSID, AP_PASS);
  WiFi.setSleep(false);
  esp_wifi_set_ps(WIFI_PS_NONE);  // never sleep the radio mid-stream
  Serial.print("AP IP: "); Serial.println(WiFi.softAPIP());
  server.begin();

  // NOTE: 32-bit reads are REQUIRED - the INMP441 always transmits 24-bit
  // Philips frames. Reading in 16-bit mode misaligns the WS slot against
  // the mic's 24 clocks and garbles channels. Read 32-bit, shift to 16-bit.
  i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,  // stereo L+R
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = 0,
    .dma_buf_count = 8,
    .dma_buf_len = 512,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  i2s_pin_config_t pins = {
    .bck_io_num = I2S_SCK, .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE, .data_in_num = I2S_SD
  };
  i2s_driver_install(I2S_NUM_0, &cfg, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &pins);
  i2s_set_clk(I2S_NUM_0, SAMPLE_RATE, I2S_BITS_PER_SAMPLE_32BIT,
              I2S_CHANNEL_STEREO);
  i2s_zero_dma_buffer(I2S_NUM_0);
}

void loop() {
  WiFiClient client = server.available();
  if (!client) { delay(10); return; }
  Serial.println("Client connected, streaming stereo L=main R=ref...");
  // 512 stereo frames = 1024 int32 words (L,R interleaved) in,
  // 512 stereo frames = 1024 int16 samples (L,R interleaved) = 2048 bytes out
  int32_t raw[FRAME_SAMPLES * 2];
  int16_t pcm[FRAME_SAMPLES * 2];
  size_t n;
  while (client.connected()) {
    if (i2s_read(I2S_NUM_0, (void*)raw, sizeof(raw), &n,
                 portMAX_DELAY) != ESP_OK || n == 0) continue;
    int words = n / sizeof(int32_t);
    for (int i = 0; i < words; i++) {
      int32_t s = raw[i] >> PCM_SHIFT;   // arithmetic shift, sign preserved
      if (s > 32767) s = 32767;
      if (s < -32768) s = -32768;
      pcm[i] = (int16_t)s;
    }
    client.write(MAGIC, 4);
    client.write((uint8_t*)pcm, words * sizeof(int16_t));
    // NOTE: sender emits MAGIC *before* each payload; the desktop client
    // syncs on it and also tolerates the trailing header of next frame.
  }
  client.stop();
  Serial.println("Client disconnected.");
}
