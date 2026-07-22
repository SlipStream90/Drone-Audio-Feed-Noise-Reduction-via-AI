import soundfile as sf
import numpy as np

# ── Config ───────────────────────────────────
DRONE_INPUT          = "drone_noise.wav"
DRONE_OUTPUT         = "drone_noise_1.wav"
SPEECH_INPUT         = "clean_speech.wav"
SPEECH_OUTPUT        = "clean_speech_1.wav"

TRIM_SECONDS         = 5
NOISE_ONLY_SECONDS   = 10
SPEECH_DELAY_SECONDS = 10

# ── Trim drone noise ─────────────────────────
audio, fs = sf.read(DRONE_INPUT)

# Convert to mono if stereo
if audio.ndim > 1:
    audio = audio.mean(axis=1)
    print(f"Converted drone to mono")

trim_samples = TRIM_SECONDS * fs
audio_trimmed = audio[trim_samples : len(audio) - trim_samples]
print(f"After trim: {len(audio_trimmed)/fs:.1f}s")

# ── Prepend 10s noise-only warm-up ───────────
noise_only_samples = NOISE_ONLY_SECONDS * fs
noise_warmup = audio_trimmed[:noise_only_samples]

fade_len = min(int(0.02 * fs), len(noise_warmup) // 4)
fade_out = np.linspace(1, 0, fade_len)
fade_in  = np.linspace(0, 1, fade_len)

warmup_joined = np.concatenate([noise_warmup, audio_trimmed])
warmup_joined[noise_only_samples - fade_len : noise_only_samples] *= fade_out
warmup_joined[noise_only_samples : noise_only_samples + fade_len] *= fade_in

sf.write(DRONE_OUTPUT, warmup_joined, fs)
print(f"Drone output: {len(warmup_joined)/fs:.1f}s  "
      f"({NOISE_ONLY_SECONDS}s warm-up + {len(audio_trimmed)/fs:.1f}s trimmed)")

# ── Delay speech by prepending silence ───────
speech, speech_fs = sf.read(SPEECH_INPUT)

if speech.ndim > 1:
    speech = speech.mean(axis=1)
    print(f"Converted speech to mono")

silence = np.zeros(SPEECH_DELAY_SECONDS * speech_fs, dtype=speech.dtype)
speech_delayed = np.concatenate([silence, speech])

sf.write(SPEECH_OUTPUT, speech_delayed, speech_fs)
print(f"Speech output: {len(speech_delayed)/speech_fs:.1f}s  "
      f"({SPEECH_DELAY_SECONDS}s silence + {len(speech)/speech_fs:.1f}s speech)")

print(f"\nDone. NLMS will now see {NOISE_ONLY_SECONDS}s of pure drone noise "
      f"before any speech begins.")