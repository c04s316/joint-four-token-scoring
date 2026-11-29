"""CPU-only regression checks for the common group-size ablation packet."""

import random
import struct
import unittest
import zlib

import mask_packet as wire


class MaskPacketTests(unittest.TestCase):
    def setUp(self):
        self.codes = [(i * 331) % 65536 for i in range(256)]
        self.codes[0] = 0
        self.codes[255] = 65535
        self.slots = list(range(32)) + list(range(248, 256))
        self.packet = wire.serialize(self.codes, self.slots)

    def test_layout(self):
        expected = struct.pack(">4sBBBBIII", b"FT26", 1, 3, 32, 0, 40, 256, 256)
        bitmap = bytes.fromhex("ff" + "00" * 27 + "ffffffff")
        raw = expected + bitmap + struct.pack(">40H", *(self.codes[i] for i in self.slots))
        self.assertEqual(self.packet, raw + zlib.crc32(raw).to_bytes(4, "big"))
        self.assertEqual(8 * len(self.packet), 1088)
        self.assertEqual(wire.deserialize(self.packet), (self.slots, [self.codes[i] for i in self.slots]))

    def test_random_roundtrips_and_queries(self):
        rng = random.Random(7119)
        for g in wire.GROUP_SIZES:
            for _ in range(50):
                selected = set(range(8 // g))
                seen = set()
                for _ in range(32 // g):
                    available = sorted(set(range(256 // g)) - selected)
                    proposals = rng.sample(available, 3 * g)
                    for extra in proposals:
                        mask = frozenset(selected | {extra})
                        self.assertNotIn(mask, seen)
                        seen.add(mask)
                    selected.add(proposals[0])
                self.assertEqual(len(seen), 96)
                slots = sorted(group * g + j for group in selected for j in range(g))
                self.assertEqual(slots, wire.validate_groups(reversed(slots), g))
                packet = wire.serialize({i: self.codes[i] for i in slots}, reversed(slots))
                self.assertEqual(8 * len(packet), 1088)
                self.assertEqual(wire.deserialize(packet), (slots, [self.codes[i] for i in slots]))

    def test_rejects_malformed_packets(self):
        def rechecksum(block):
            return block + zlib.crc32(block).to_bytes(4, "big")

        for bad in (self.packet[:-1], self.packet + b"\x00", self.packet[:-1] + bytes([self.packet[-1] ^ 1])):
            with self.assertRaises(ValueError):
                wire.deserialize(bad)
        for index, mask in ((0, 1), (4, 1), (5, 1), (6, 1), (7, 1), (11, 1), (15, 1), (19, 1), (20, 1)):
            block = bytearray(self.packet[:-4])
            block[index] ^= mask
            with self.assertRaises(ValueError):
                wire.deserialize(rechecksum(block))
        # Replace anchor position zero with an unused bit, preserving popcount and CRC.
        block = bytearray(self.packet[:-4])
        block[51] ^= 1
        block[47] ^= 1
        with self.assertRaisesRegex(ValueError, "anchor"):
            wire.deserialize(rechecksum(block))

    def test_rejects_bad_sender_inputs(self):
        for slots in (self.slots[:-1], self.slots[:-1] + [256], self.slots[:-1] + [31],
                      self.slots[1:] + [100], self.slots[:-1] + [-1], self.slots[:-1] + [22.5]):
            with self.assertRaises(ValueError):
                wire.serialize(self.codes, slots)
        for bad_value in (-1, 65536, 2.5, True):
            with self.assertRaises(ValueError):
                wire.serialize({i: bad_value for i in self.slots}, self.slots)
        with self.assertRaises(ValueError):
            wire.serialize({}, self.slots)
        for g in (0, 3, 16):
            with self.assertRaises(ValueError):
                wire.validate_groups(self.slots, g)
        partial = self.slots[:-1] + [100]
        for g in (2, 4, 8):
            with self.assertRaises(ValueError):
                wire.validate_groups(partial, g)


if __name__ == "__main__":
    unittest.main()
