"""FF7 (US) text encoding <-> editable Python strings.

Byte map (verified against disc 1 by an exact round-trip of every field
string, see tests):

* 0x00-0x5E  ASCII 0x20-0x7E
* 0x60-0xDF  Mac Roman 0x80-0xFF (é, …, “ ” and friends)
* 0xE0-0xFE  control codes, rendered as {TOKENS}
* 0xFF       end of string (not part of the decoded text)

Anything without a name is rendered as {xNN} so decode/encode is lossless.
Hard newlines (0xE7) become real line breaks.
"""

from __future__ import annotations

import re

END = 0xFF

SIMPLE = {
    0xE0: "{CHOOSE}",
    0xE1: "{TAB}",
    0xE2: "{, }",
    0xE3: '{."}',
    0xE4: '{…"}',
    0xE8: "{NEW}",
    0xEA: "{CLOUD}",
    0xEB: "{BARRET}",
    0xEC: "{TIFA}",
    0xED: "{AERIS}",
    0xEE: "{RED XIII}",
    0xEF: "{YUFFIE}",
    0xF0: "{CAIT SITH}",
    0xF1: "{VINCENT}",
    0xF2: "{CID}",
    0xF3: "{PARTY 1}",
    0xF4: "{PARTY 2}",
    0xF5: "{PARTY 3}",
    0xF6: "{CIRCLE}",
    0xF7: "{TRIANGLE}",
    0xF8: "{SQUARE}",
    0xF9: "{CROSS}",
}
NEWLINE = 0xE7

# 0xFE <op> [args]: effects, colours and variables.
FE_OPS = {
    0xD2: ("GRAY", 0),
    0xD3: ("BLUE", 0),
    0xD4: ("RED", 0),
    0xD5: ("PURPLE", 0),
    0xD6: ("GREEN", 0),
    0xD7: ("CYAN", 0),
    0xD8: ("YELLOW", 0),
    0xD9: ("WHITE", 0),
    0xDA: ("FLASH", 0),
    0xDB: ("RAINBOW", 0),
    0xDC: ("PAUSE", 0),
    0xDD: ("WAIT", 2),
    0xDE: ("NUM", 0),
    0xDF: ("HEX", 0),
    0xE0: ("SCROLL", 0),
    0xE1: ("RNUM", 0),
    0xE2: ("VAR", 4),
    0xE9: ("SPACED", 0),
}
FE_BY_NAME = {name: (op, n) for op, (name, n) in FE_OPS.items()}
SIMPLE_BY_TOKEN = {v: k for k, v in SIMPLE.items()}

# Token names that a writer might type for the party.
ALIASES = {"{AERITH}": 0xED, "{NL}": NEWLINE}


def _char(b: int) -> str | None:
    if b <= 0x5E:
        return chr(b + 0x20)
    if 0x60 <= b <= 0xDF:
        return bytes([b + 0x20]).decode("mac_roman")
    return None


_CHAR_TO_BYTE = {}
for _b in list(range(0x00, 0x5F)) + list(range(0x60, 0xE0)):
    _CHAR_TO_BYTE.setdefault(_char(_b), _b)
# Literal "{" is ASCII 0x7B -> byte 0x5B; written as {{ in text.


def decode(data: bytes, *, stop_at_end: bool = True) -> str:
    out: list[str] = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == END and stop_at_end:
            break
        if b == NEWLINE:
            out.append("\n")
        elif not stop_at_end and 0xEA <= b <= 0xF0 and data[i + 1:i + 3] == b"\xff\xff":
            out.append(SIMPLE[b])        # battle text's variable operand (kernel.with_operands adds it back; T372)
            i += 2
        elif b in SIMPLE:
            out.append(SIMPLE[b])
        elif b == 0xFE and i + 1 < n and data[i + 1] in FE_OPS:
            name, nargs = FE_OPS[data[i + 1]]
            args = data[i + 2:i + 2 + nargs]
            if len(args) < nargs:
                out.append("{xFE}")
            else:
                out.append("{" + name + (" " + args.hex() if nargs else "") + "}")
                i += 1 + nargs
        else:
            c = _char(b)
            if c is None:
                out.append(f"{{x{b:02X}}}")
            elif c == "{":
                out.append("{{")
            elif c == "}":
                out.append("}}")
            else:
                out.append(c)
        i += 1
    return "".join(out)


_TOKEN = re.compile(r"\{\{|\}\}|\{[^{}]*\}")


class EncodeError(ValueError):
    pass


def encode(text: str, *, terminate: bool = True) -> bytes:
    out = bytearray()
    pos = 0
    for m in _TOKEN.finditer(text):
        _encode_plain(text[pos:m.start()], out)
        tok = m.group(0)
        pos = m.end()
        if tok == "{{":
            out.append(_CHAR_TO_BYTE["{"])
        elif tok == "}}":
            out.append(_CHAR_TO_BYTE["}"])
        elif tok in SIMPLE_BY_TOKEN:
            out.append(SIMPLE_BY_TOKEN[tok])
        elif tok in ALIASES:
            out.append(ALIASES[tok])
        elif re.fullmatch(r"\{x[0-9A-Fa-f]{2}\}", tok):
            out.append(int(tok[2:4], 16))
        else:
            name, _, arg = tok[1:-1].partition(" ")
            if name not in FE_BY_NAME:
                raise EncodeError(f"unknown token {tok!r}")
            op, nargs = FE_BY_NAME[name]
            raw = bytes.fromhex(arg) if arg else b""
            if len(raw) != nargs:
                raise EncodeError(f"{tok!r} needs {nargs} argument bytes as hex")
            out += bytes((0xFE, op)) + raw
    _encode_plain(text[pos:], out)
    if terminate:
        out.append(END)
    return bytes(out)


def _encode_plain(s: str, out: bytearray) -> None:
    for ch in s:
        if ch == "\n":
            out.append(NEWLINE)
            continue
        b = _CHAR_TO_BYTE.get(ch)
        if b is None:
            b = _CHAR_TO_BYTE.get(_FALLBACK.get(ch, ""))
        if b is None:
            raise EncodeError(f"character {ch!r} has no FF7 glyph")
        out.append(b)


# Typographic characters a writer's editor may produce that FF7 lacks.
_FALLBACK = {"‐": "-", " ": " "}


def split_strings(blob: bytes) -> list[bytes]:
    """Split a block of 0xFF-terminated strings (keeps terminators off)."""
    return blob.split(bytes([END]))[:-1]
