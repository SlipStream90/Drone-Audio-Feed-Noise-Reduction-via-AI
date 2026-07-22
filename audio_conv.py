import wave

with open("recording.raw", "rb") as f:
    pcm = f.read()

with wave.open("recording.wav", "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)      # int16
    wav.setframerate(16000)
    wav.writeframes(pcm)

print("recording.wav created")