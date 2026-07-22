import soundfile as sf
import numpy as np
import os




print("Current directory:", os.getcwd())
print("777 exists:", os.path.exists("777"))
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "777")
files = []
for root, dirs, filenames in os.walk("777"):
    for f in filenames:
        if f.endswith('.flac'):
            files.append(os.path.join(root, f))

print(f"Found {len(files)} files.")
# Concatenate first 10 files (~2 minutes of speech)
combined = []
for path in files[:10]:
    audio, fs = sf.read(path)
    combined.append(audio)

combined = np.concatenate(combined)
sf.write('clean_speech.wav', combined, fs)