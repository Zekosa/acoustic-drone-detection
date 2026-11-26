import hashlib
from pathlib import Path

root = Path("data/itu")

checksum_file = root / "SHA256SUMS"

expected_checksums = {}

with open(checksum_file, "r", encoding="utf-8") as file:

    for line in file:

        if not line.strip():
            continue

        checksum, filename = line.strip().split(maxsplit=1)

        filename = filename.lstrip("*").removeprefix("./")

        expected_checksums[filename] = checksum

files = list((root / "audio").rglob("*.wav"))

passed = 0

for filename in files:

    relative_path = filename.relative_to(root).as_posix()

    with open(filename, "rb") as file:
        data = file.read()

    actual_checksum = hashlib.sha256(data).hexdigest()

    expected_checksum = expected_checksums[relative_path]

    if actual_checksum == expected_checksum:
        passed += 1
        print("PASS:", relative_path)

    else:
        print("FAIL:", relative_path)

print("\nPassed:", passed)
print("Total:", len(files))

assert len(files) == 10
assert passed == len(files)