"""SHA-256 of a file, read at a limited rate: slow_sha256.py FILE [MB/s]"""
import hashlib
import os
import sys
import time

rate = float(sys.argv[2] if len(sys.argv) > 2 else 100) * 1e6
digest, done, start = hashlib.sha256(), 0, time.monotonic()
with open(sys.argv[1], "rb") as f:
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    while data := f.read(4 << 20):
        digest.update(data)
        done += len(data)
        time.sleep(max(0, start + done / rate - time.monotonic()))
print(digest.hexdigest())
