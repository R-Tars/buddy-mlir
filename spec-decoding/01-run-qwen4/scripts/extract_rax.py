"""Extract the payload of a .rax at a limited write rate.

Usage: extract_rax.py MODEL.rax OUT_DIR [MB_PER_SECOND]
OUT_DIR is the directory buddy-cli made for this file. A file already there
with the right size and content is kept. Stops at the first I/O error.
"""
import os
import struct
import sys
import time

rax, out_dir = sys.argv[1:3]
rate = float(sys.argv[3] if len(sys.argv) > 3 else 80) * 1e6
CHUNK = 4 << 20
SYNC = 64 << 20

src = open(rax, "rb")
size = os.fstat(src.fileno()).st_size
src.seek(size - 64)
footer = src.read(64)
assert footer[:8] == b"RAXPAY01", "no payload footer"
index_offset, index_size = struct.unpack_from("<QQ", footer, 32)
src.seek(index_offset)
index = src.read(index_size)
assert struct.unpack_from("<I", index, 8)[0] == 1, "unknown index version"

entries = []
pos = 16
for _ in range(struct.unpack_from("<I", index, 12)[0]):
    _kind, name_size, offset, length = struct.unpack_from("<HxxIQQ", index, pos)
    pos += 24
    name = index[pos : pos + name_size].decode()
    pos += name_size
    assert name and "/" not in name and ".." not in name, name
    entries.append((name, offset, length))


def pace(start, done):
    wait = start + done / rate - time.monotonic()
    if wait > 0:
        time.sleep(wait)


def same(path, offset, length):
    if not os.path.isfile(path) or os.path.getsize(path) != length:
        return False
    src.seek(offset)
    start, done = time.monotonic(), 0
    with open(path, "rb") as old:
        while done < length:
            n = min(CHUNK, length - done)
            if src.read(n) != old.read(n):
                return False
            done += n
            pace(start, done)
    return True


for name, offset, length in entries:
    path = os.path.join(out_dir, name)
    if same(path, offset, length):
        print("kept", name, length, flush=True)
        continue
    src.seek(offset)
    start, done, synced = time.monotonic(), 0, 0
    with open(path + ".tmp", "wb") as dst:
        while done < length:
            data = src.read(min(CHUNK, length - done))
            assert data, "short read"
            dst.write(data)
            done += len(data)
            if done - synced >= SYNC or done == length:
                dst.flush()
                os.fsync(dst.fileno())
                os.posix_fadvise(dst.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                os.posix_fadvise(src.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                synced = done
            pace(start, done)
    os.replace(path + ".tmp", path)
    print("wrote", name, length, flush=True)
print("OK", len(entries), "files", sum(e[2] for e in entries), "bytes")
