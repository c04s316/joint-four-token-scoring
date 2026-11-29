"""Group-size ablation wire format for the 256-register FlexTok receiver.

Each 1088-bit packet contains the standard 20-byte FT26 header, one 256-bit
register bitmap, forty unsigned 16-bit codes in register order, and CRC-32.
The bitmap is serialized as a big-endian integer with bit i at register i.
All benchmark policies include positions 0 through 7. The receiver needs
neither the search group size nor the candidate trace.
"""

import operator
import struct
import zlib


HEADER = struct.Struct(">4sBBBBIII")
CRC = struct.Struct(">I")
REGISTER_COUNT = 256
ANCHOR_COUNT = 8
TOKEN_COUNT = 40
BITMAP_BYTES = REGISTER_COUNT // 8
PAYLOAD = struct.Struct(f">{TOKEN_COUNT}H")
HEADER_FIELDS = (b"FT26", 1, 3, BITMAP_BYTES, 0, TOKEN_COUNT, 256, 256)
PACKET_BYTES = HEADER.size + BITMAP_BYTES + PAYLOAD.size + CRC.size
GROUP_SIZES = (1, 2, 4, 8)


def _integer(value):
    if isinstance(value, bool):
        raise ValueError("Booleans are not register positions or code values")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError("Expected an integer") from exc


def _positions(registers):
    positions = sorted(_integer(i) for i in registers)
    if len(positions) != TOKEN_COUNT or len(set(positions)) != TOKEN_COUNT:
        raise ValueError("Expected forty distinct register positions")
    if positions[0] < 0 or positions[-1] >= REGISTER_COUNT:
        raise ValueError("Register positions must be in [0, 255]")
    if positions[:ANCHOR_COUNT] != list(range(ANCHOR_COUNT)):
        raise ValueError("The complete eight-register anchor must be present")
    return positions


def validate_groups(positions, group_size):
    """Validate the sender's aligned, complete groups and return sorted slots."""
    size = _integer(group_size)
    if size not in GROUP_SIZES:
        raise ValueError("Group size must be 1, 2, 4, or 8")
    ordered = _positions(positions)
    if len({slot // size for slot in ordered}) * size != TOKEN_COUNT:
        raise ValueError("Register positions must form complete aligned groups")
    return ordered


def serialize(codes, positions):
    """Serialize forty register values from a position-indexed mapping or array."""
    ordered = _positions(positions)
    try:
        values = [_integer(codes[slot]) for slot in ordered]
    except (IndexError, KeyError) as exc:
        raise ValueError("Missing selected register value") from exc
    if any(value < 0 or value > 65535 for value in values):
        raise ValueError("Register values must fit unsigned 16-bit codes")
    bitmap = sum(1 << slot for slot in ordered).to_bytes(BITMAP_BYTES, "big")
    block = HEADER.pack(*HEADER_FIELDS) + bitmap + PAYLOAD.pack(*values)
    return block + CRC.pack(zlib.crc32(block))


def deserialize(blob):
    """Verify CRC, format, and anchor; return (sorted register indices, codes)."""
    if len(blob) != PACKET_BYTES:
        raise ValueError(f"Expected a {PACKET_BYTES}-byte register bitmap packet")
    block = blob[:-CRC.size]
    if CRC.unpack_from(blob, len(block))[0] != zlib.crc32(block):
        raise ValueError("Register bitmap packet CRC mismatch")
    if HEADER.unpack_from(block) != HEADER_FIELDS:
        raise ValueError("Malformed register bitmap header")
    bitmap_end = HEADER.size + BITMAP_BYTES
    bitmap = int.from_bytes(block[HEADER.size:bitmap_end], "big")
    positions = _positions(i for i in range(REGISTER_COUNT) if bitmap & (1 << i))
    return positions, list(PAYLOAD.unpack_from(block, bitmap_end))
