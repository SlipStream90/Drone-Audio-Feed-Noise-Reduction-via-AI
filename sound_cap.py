
#!/usr/bin/env python3

import serial
import wave
import sys

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM5"
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 5

SAMPLE_RATE = 16000
BAUD = 921600
FRAME_SAMPLES = 512

MAGIC = b"\xAA\x55\xA5\x5A"

payload_len = FRAME_SAMPLES * 2
target_bytes = int(SAMPLE_RATE * SECONDS) * 2

ser = serial.Serial(PORT, BAUD, timeout=5)

def read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def find_magic():
    window = bytearray()

    while True:
        b = ser.read(1)
        if not b:
            return False

        window += b

        if len(window) > 4:
            window.pop(0)

        if bytes(window) == MAGIC:
            return True

print("Waiting for stream...")

if not find_magic():
    print("Failed to lock stream")
    sys.exit(1)

print("Recording...")

pcm = bytearray()

while len(pcm) < target_bytes:

    payload = read_exact(payload_len)

    if payload is None:
        break

    pcm.extend(payload)

    hdr = read_exact(4)

    if hdr != MAGIC:
        if not find_magic():
            break

ser.close()

pcm = pcm[:target_bytes]

with wave.open("recording.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(SAMPLE_RATE)
    wf.writeframes(pcm)

print("Saved recording.wav")