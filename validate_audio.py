from pathlib import Path
import soundfile as sf

root = Path("data/itu/audio")

files = list(root.rglob("*.wav"))

print("Number of WAV files:", len(files))

for filename in files:

    info = sf.info(filename)

    print("\nFilename:", filename.name)
    print("Sampling rate:", info.samplerate)
    print("Samples:", info.frames)
    print("Channels:", info.channels)
    print("Duration:", info.duration)
    print("Format:", info.subtype)

    assert info.samplerate == 22050
    assert info.frames == 22050
    assert info.channels == 1
    assert info.subtype == "PCM_16"

assert len(files) == 10

print("\nAll audio format checks passed.")