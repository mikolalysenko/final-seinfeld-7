"""Observe FF7's shared battle polygon buffers, before a corrupt DMA list hangs.

The flag changes one vsync before the allocation cursor is reset. Count only
cursor changes; interpreting an unchanged cursor against the new flag invents
an overflow (or a negative size). The observer must start during battle entry,
before the camera intro renders the complete party.
"""
from dataclasses import dataclass, field

BUFFER_FLAG = 0x800F8368
CURSOR = 0x80163C74
BASES = (0x80168000, 0x80184000)
CAPACITY = 0x1C000


class PacketOverflow(RuntimeError):
    """The game has allocated beyond one of its two polygon buffers."""


@dataclass
class PacketUsage:
    cursor: int | None = None
    peaks: list[int] = field(default_factory=lambda: [0, 0])
    peak_frames: list[int | None] = field(default_factory=lambda: [None, None])

    def observe(self, m) -> None:
        pointer, buffer = m.u32(CURSOR), m.u32(BUFFER_FLAG)
        previous, self.cursor = self.cursor, pointer
        if previous is None or pointer == previous or buffer not in (0, 1):
            return
        used = pointer - BASES[buffer]
        if used < 0 or pointer >= 0x80200000:
            return  # loading / flag changed before the old cursor was reset
        if used > self.peaks[buffer]:
            self.peaks[buffer], self.peak_frames[buffer] = used, m.frames
        if used > CAPACITY:
            raise PacketOverflow(
                f"battle GPU polygon buffer {buffer}: {used:,} bytes exceed {CAPACITY:,} "
                f"by {used-CAPACITY:,} at frame {m.frames} (cursor {pointer:#010x}); "
                "reduce the party/enemy/equipment polygon cost together. Model file sizes "
                "can fit while this shared rendering buffer overflows."
            )

    def as_dict(self) -> dict:
        return {"capacity": CAPACITY, "peak_bytes": self.peaks.copy(),
                "peak_frames": self.peak_frames.copy()}
