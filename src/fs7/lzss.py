"""FF7's LZSS (Okumura-style) compression.

Layout: u32 little-endian compressed length (excluding these 4 bytes), then a
stream of control bytes. Each control byte covers 8 items, LSB first:
bit 1 = one literal byte, bit 0 = a 2-byte back-reference::

    b0 = offset & 0xFF
    b1 = ((offset >> 4) & 0xF0) | (length - 3)

`offset` is a position in a 4 KiB ring buffer that starts zero-filled with the
write cursor at 0xFEE, so lengths are 3..18.

The compressor uses optimal parsing (shortest output for this format), which
usually beats Square's own encoder and gives modified files some slack to fit
in their original sectors.
"""

from __future__ import annotations

N = 4096
F = 18
THRESHOLD = 3
START = 0xFEE


def decompress(blob: bytes, *, header: bool = True) -> bytes:
    if header:
        size = int.from_bytes(blob[:4], "little")
        src = memoryview(blob)[4:4 + size]
        if len(src) < size:
            raise ValueError(f"truncated LZSS stream: header says {size}, have {len(src)}")
    else:
        src = memoryview(blob)
    ring = bytearray(N)
    r = START
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        flags = src[i]
        i += 1
        for _ in range(8):
            if i >= n:
                break
            if flags & 1:
                c = src[i]
                i += 1
                out.append(c)
                ring[r] = c
                r = (r + 1) & 0xFFF
            else:
                if i + 1 >= n:
                    raise ValueError("truncated back-reference")
                b0, b1 = src[i], src[i + 1]
                i += 2
                off = b0 | ((b1 & 0xF0) << 4)
                for k in range((b1 & 0x0F) + THRESHOLD):
                    c = ring[(off + k) & 0xFFF]
                    out.append(c)
                    ring[r] = c
                    r = (r + 1) & 0xFFF
            flags >>= 1
    return bytes(out)


def _longest_matches(data: bytes, max_chain: int) -> list[tuple[int, int]]:
    """For each position, the longest (length, source position) earlier match."""
    n = len(data)
    best: list[tuple[int, int]] = [(0, 0)] * n
    heads: dict[bytes, list[int]] = {}
    window = N - F
    for i in range(n):
        if i + THRESHOLD > n:
            break
        key = data[i:i + THRESHOLD]
        chain = heads.get(key)
        if chain:
            limit = min(F, n - i)
            blen, bpos = 0, 0
            seen = 0
            for p in reversed(chain):
                if i - p > window:
                    break
                if data[p + blen] != data[i + blen]:  # cannot beat current best
                    seen += 1
                    if seen >= max_chain:
                        break
                    continue
                k = 0
                while k < limit and data[p + k] == data[i + k]:
                    k += 1
                if k > blen:
                    blen, bpos = k, p
                    if k == limit:
                        break
                seen += 1
                if seen >= max_chain:
                    break
            if blen >= THRESHOLD:
                best[i] = (blen, bpos)
            if len(chain) > 4 * max_chain:
                del chain[:len(chain) - 2 * max_chain]
            chain.append(i)
        else:
            heads[key] = [i]
    return best


def compress(data: bytes, *, header: bool = True, max_chain: int = 256) -> bytes:
    data = bytes(data)
    n = len(data)
    best = _longest_matches(data, max_chain)
    # cost[i] = bits needed to encode data[i:]; literal 9 bits, match 17 bits.
    INF = 1 << 60
    cost = [INF] * (n + 1)
    choice = [0] * (n + 1)
    cost[n] = 0
    for i in range(n - 1, -1, -1):
        c = cost[i + 1] + 9
        ch = 1
        blen = best[i][0]
        for length in range(THRESHOLD, blen + 1):
            m = cost[i + length] + 17
            if m < c:
                c, ch = m, length
        cost[i] = c
        choice[i] = ch
    out = bytearray()
    flag_pos = -1
    bit = 8
    i = 0
    while i < n:
        if bit == 8:
            flag_pos = len(out)
            out.append(0)
            bit = 0
        ch = choice[i]
        if ch == 1:
            out[flag_pos] |= 1 << bit
            out.append(data[i])
            i += 1
        else:
            off = (best[i][1] + START) & 0xFFF
            out.append(off & 0xFF)
            out.append(((off >> 4) & 0xF0) | (ch - THRESHOLD))
            i += ch
        bit += 1
    if header:
        return len(out).to_bytes(4, "little") + bytes(out)
    return bytes(out)


def looks_compressed(blob: bytes) -> bool:
    """Cheap test: the header length matches the file (allowing sector padding)."""
    if len(blob) < 8:
        return False
    size = int.from_bytes(blob[:4], "little")
    return 0 < size <= len(blob) - 4 and len(blob) - 4 - size < 2048
