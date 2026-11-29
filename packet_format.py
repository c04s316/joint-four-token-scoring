"""External replication packet with the byte accounting of main.tex Eq. (6)."""

import struct
import zlib


HEADER = struct.Struct('>4sBBBBIII')
CRC = struct.Struct('>I')


def serialize(codes, positions, prefix):
    positions = tuple(sorted(positions))
    values = tuple(int(codes[i]) for i in positions)
    if not positions or len(positions) != len(set(positions)) or not 0 <= positions[0] <= positions[-1] < 256:
        raise ValueError('Invalid register positions')
    mode, descriptor = 0, b''
    if prefix:
        if positions != tuple(range(len(values))):
            raise ValueError('Prefix packet must use consecutive positions')
    else:
        groups = sorted({i // 4 for i in positions})
        if tuple(g * 4 + k for g in groups for k in range(4)) != positions:
            raise ValueError('Subset packet requires complete quartets')
        size = (len(groups) * 6 + 7) // 8
        if size <= 8:
            packed = 0
            for group in groups:
                packed = (packed << 6) | group
            descriptor = (packed << (size * 8 - len(groups) * 6)).to_bytes(size, 'big')
            mode = 1
        else:
            descriptor = sum(1 << group for group in groups).to_bytes(8, 'big')
            mode = 2
    payload = struct.pack(f'>{len(values)}H', *values)
    head = HEADER.pack(b'FT26', 1, mode, len(descriptor), 0, len(values), 256, 256)
    block = head + descriptor + payload
    return block + CRC.pack(zlib.crc32(block))


def deserialize(data):
    head, body, checksum = data[:HEADER.size], data[HEADER.size:-CRC.size], data[-CRC.size:]
    magic, version, mode, size, flags, count, width, height = HEADER.unpack(head)
    if CRC.unpack(checksum)[0] != zlib.crc32(data[:-CRC.size]):
        raise ValueError('Packet CRC mismatch')
    if (magic, version, flags, width, height) != (b'FT26', 1, 0, 256, 256) or len(body) != size + count * 2:
        raise ValueError('Malformed packet')
    descriptor = int.from_bytes(body[:size], 'big')
    if mode == 0:
        if size != 0:
            raise ValueError('Malformed prefix descriptor')
        positions = list(range(count))
    else:
        if count % 4 or mode not in (1, 2):
            raise ValueError('Malformed subset descriptor')
        if mode == 1:
            if size != (count // 4 * 6 + 7) // 8:
                raise ValueError('Malformed group list')
            groups = [(descriptor >> (8 * size - 6 * (k + 1))) & 63 for k in range(count // 4)]
        else:
            if size != 8:
                raise ValueError('Malformed bitmap')
            groups = [k for k in range(64) if descriptor & (1 << k)]
        if groups != sorted(set(groups)) or len(groups) * 4 != count:
            raise ValueError('Group count mismatch')
        positions = [g * 4 + k for g in groups for k in range(4)]
    codes = struct.unpack(f'>{count}H', body[size:])
    return positions, codes, mode == 0
