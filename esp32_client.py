"""ESP32 WiFi audio capture client (TCP).

Protocol (matches sound_cap.py serial framing, carried over WiFi TCP):
    repeating frames of  [MAGIC 4 bytes][PCM payload]
    MAGIC   = b"\\xAA\\x55\\xA5\\x5A"
    payload = FRAME_SAMPLES int16 mono samples (default 512 -> 1024 bytes)

The companion firmware (ESP32_FIRMWARE.ino) runs a TCP server on the drone's
ESP32 (default AP IP 192.168.4.1, port 8000) and streams I2S microphone audio
in exactly this framing.

Also supports:
  * raw PCM streams with no framing (framed=False)
  * stereo interleaved streams (channels=2 -> split into main + reference mic)

Only stdlib + numpy. Safe to bundle into a PyInstaller exe.
"""

import socket
import struct
import time

import numpy as np

MAGIC = b"\xAA\x55\xA5\x5A"
DEFAULT_FRAME_SAMPLES = 512


class ESP32ConnectionError(RuntimeError):
    pass


class ESP32AudioClient:
    def __init__(self, host="192.168.4.1", port=8000, sample_rate=16000,
                 frame_samples=DEFAULT_FRAME_SAMPLES, channels=1,
                 framed=True, timeout=5.0):
        self.host = host
        self.port = int(port)
        self.sample_rate = int(sample_rate)
        self.frame_samples = int(frame_samples)
        self.channels = int(channels)
        self.framed = bool(framed)
        self.timeout = float(timeout)
        self._sock = None

    # -- connection ------------------------------------------------------
    def connect(self):
        self.close()
        sock = socket.create_connection((self.host, self.port),
                                        timeout=self.timeout)
        sock.settimeout(self.timeout)
        self._sock = sock
        return True

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    @property
    def connected(self):
        return self._sock is not None

    def test_connection(self):
        """Quick check: can we open a TCP connection to the ESP32?"""
        s = socket.create_connection((self.host, self.port),
                                     timeout=self.timeout)
        s.close()
        return True

    # -- low-level readers ------------------------------------------------
    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            try:
                chunk = self._sock.recv(n - len(buf))
            except socket.timeout as ex:
                raise ESP32ConnectionError(
                    "Timed out waiting for audio from ESP32 "
                    "(is it streaming?)") from ex
            if not chunk:
                raise ESP32ConnectionError(
                    "ESP32 closed the connection mid-stream")
            buf.extend(chunk)
        return bytes(buf)

    def _sync_magic(self):
        window = bytearray()
        deadline = time.time() + self.timeout
        while True:
            if time.time() > deadline:
                return False
            try:
                b = self._sock.recv(1)
            except socket.timeout:
                return False
            if not b:
                return False
            window += b
            if len(window) > 4:
                del window[0]
            if bytes(window) == MAGIC:
                return True

    # -- capture ----------------------------------------------------------
    def capture(self, seconds, progress_cb=None):
        """Capture `seconds` of live audio. Returns int16 numpy array.

        Mono  -> shape (N,)
        Stereo interleaved -> shape (N, 2), col 0 = main mic, col 1 = ref mic.
        """
        if not self.connected:
            self.connect()
        target_samples = int(self.sample_rate * float(seconds))
        payload_len = (self.frame_samples * self.channels * 2)  # int16 bytes

        if self.framed:
            if not self._sync_magic():
                raise ESP32ConnectionError(
                    "Could not lock onto ESP32 stream header. "
                    "Check that the firmware is streaming framed audio.")

        pcm = bytearray()
        got = 0
        stream_ended = False
        while got < target_samples and not stream_ended:
            try:
                if self.framed:
                    payload = self._read_exact(payload_len)
                    pcm.extend(payload)
                    got += self.frame_samples
                    # consume trailing magic of next frame (resync if missing)
                    hdr = self._read_exact(4)
                    if hdr != MAGIC:
                        if not self._sync_magic():
                            stream_ended = True
                else:
                    need = min(payload_len,
                               (target_samples - got) * self.channels * 2)
                    pcm.extend(self._read_exact(need))
                    got += need // (self.channels * 2)
            except ESP32ConnectionError:
                # stream closed early: keep partial audio instead of losing it
                stream_ended = True
            if progress_cb is not None:
                progress_cb(min(1.0, got / target_samples))

        if got == 0:
            raise ESP32ConnectionError(
                "No audio received from ESP32.")

        audio = np.frombuffer(bytes(pcm), dtype="<i2").copy()
        expect = target_samples * self.channels
        if len(audio) > expect:
            audio = audio[:expect]
        if self.channels == 2:
            n = (len(audio) // 2) * 2
            audio = audio[:n].reshape(-1, 2)
        return audio

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def int16_to_float(audio):
        return audio.astype(np.float32) / 32768.0

    @staticmethod
    def float_to_int16(audio):
        return np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)


def quick_capture(host, port, seconds, sample_rate=16000, channels=1,
                  framed=True, progress_cb=None):
    """One-shot convenience function used by the desktop app."""
    client = ESP32AudioClient(host=host, port=port, sample_rate=sample_rate,
                              channels=channels, framed=framed)
    try:
        client.connect()
        return client.capture(seconds, progress_cb=progress_cb)
    finally:
        client.close()
