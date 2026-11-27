"""Attack IDs used by the native battle effects and the spell review catalogue."""

MAGIC = range(54)
SKILLS = range(72, 96)
CASTS = (*MAGIC, *SKILLS)

# Older discs appended a screen-space sprite bank to every formation camera.
LEGACY_BANK_OFFSET = 0xBFA0
LEGACY_BANK_TAG = b"BITS"
