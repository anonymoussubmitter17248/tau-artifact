from __future__ import annotations

import torch


def packed_num_bytes(num_values: int, ring_bits: int) -> int:
    width = int(ring_bits)
    count = int(num_values)
    if count <= 0:
        return 0
    return (count * width + 7) // 8


def should_exact_pack_transport(*, num_values: int, element_size: int, ring_bits: int) -> bool:
    packed_bytes = packed_num_bytes(int(num_values), int(ring_bits))
    raw_bytes = int(num_values) * int(element_size)
    if packed_bytes >= raw_bytes:
        return False
    width = int(ring_bits)
    if width <= 4:
        return True
    if int(element_size) >= 4 and packed_bytes * 3 <= raw_bytes * 2:
        return True
    return False


def pack_unsigned_values(values: torch.Tensor, ring_bits: int) -> torch.Tensor:
    width = int(ring_bits)
    flat = values.reshape(-1).to(torch.int64)
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)
    if width <= 8:
        values_u8 = flat.to(torch.uint8)
        if width == 8:
            return values_u8.contiguous()
        if width == 4:
            pad = (-int(values_u8.numel())) % 2
            if pad:
                values_u8 = torch.cat([values_u8, torch.zeros(pad, dtype=torch.uint8, device=values.device)], dim=0)
            pairs = values_u8.view(-1, 2)
            return torch.bitwise_or(pairs[:, 0], torch.bitwise_left_shift(pairs[:, 1], 4)).contiguous()
        if width == 2:
            pad = (-int(values_u8.numel())) % 4
            if pad:
                values_u8 = torch.cat([values_u8, torch.zeros(pad, dtype=torch.uint8, device=values.device)], dim=0)
            quads = values_u8.view(-1, 4)
            packed = quads[:, 0]
            packed = torch.bitwise_or(packed, torch.bitwise_left_shift(quads[:, 1], 2))
            packed = torch.bitwise_or(packed, torch.bitwise_left_shift(quads[:, 2], 4))
            packed = torch.bitwise_or(packed, torch.bitwise_left_shift(quads[:, 3], 6))
            return packed.contiguous()
        if width == 1:
            bits = torch.bitwise_and(values_u8, 1)
            pad = (-int(bits.numel())) % 8
            if pad:
                bits = torch.cat([bits, torch.zeros(pad, dtype=torch.uint8, device=values.device)], dim=0)
            bit_weights = (1 << torch.arange(8, device=values.device, dtype=torch.uint8)).view(1, 8)
            return (bits.view(-1, 8) * bit_weights).sum(dim=1).to(torch.uint8).contiguous()
        bit_offsets = torch.arange(width, device=values.device, dtype=torch.int64)
        bits = ((flat.unsqueeze(-1) >> bit_offsets) & 1).to(torch.uint8).reshape(-1)
        pad = (-int(bits.numel())) % 8
        if pad:
            bits = torch.cat([bits, torch.zeros(pad, dtype=torch.uint8, device=values.device)], dim=0)
        bit_weights = (1 << torch.arange(8, device=values.device, dtype=torch.int16)).view(1, 8)
        packed = (bits.view(-1, 8).to(torch.int16) * bit_weights).sum(dim=1)
        return packed.to(torch.uint8)

    if width % 8 == 0:
        byte_width = width // 8
        flat_bytes = flat.contiguous().view(torch.uint8).view(-1, 8)
        return flat_bytes[:, :byte_width].contiguous().reshape(-1)

    chunk_values = max(8, (65536 // max(1, width)) * 8)
    bit_offsets = torch.arange(width, device=values.device, dtype=torch.int64)
    bit_weights = (1 << torch.arange(8, device=values.device, dtype=torch.int16)).view(1, 8)
    packed_chunks: list[torch.Tensor] = []
    for start in range(0, int(flat.numel()), chunk_values):
        chunk = flat[start : start + chunk_values]
        bits = ((chunk.unsqueeze(-1) >> bit_offsets) & 1).to(torch.uint8).reshape(-1)
        pad = (-int(bits.numel())) % 8
        if pad:
            bits = torch.cat([bits, torch.zeros(pad, dtype=torch.uint8, device=values.device)], dim=0)
        packed_chunk = (bits.view(-1, 8).to(torch.int16) * bit_weights).sum(dim=1).to(torch.uint8)
        packed_chunks.append(packed_chunk)
    if len(packed_chunks) == 1:
        return packed_chunks[0].contiguous()
    return torch.cat(packed_chunks, dim=0).contiguous()


def unpack_unsigned_values(
    packed: torch.Tensor,
    *,
    num_values: int,
    ring_bits: int,
) -> torch.Tensor:
    count = int(num_values)
    width = int(ring_bits)
    if count == 0:
        return torch.empty(0, dtype=torch.int64, device=packed.device)
    if width <= 8:
        if width == 8:
            return packed[:count].to(torch.int64)
        if width == 4:
            payload = packed[: (count + 1) // 2]
            lo = torch.bitwise_and(payload, 0x0F)
            hi = torch.bitwise_right_shift(payload, 4)
            return torch.stack([lo, hi], dim=1).reshape(-1)[:count].to(torch.int64)
        if width == 2:
            payload = packed[: (count + 3) // 4]
            pieces = [
                torch.bitwise_and(payload, 0x03),
                torch.bitwise_and(torch.bitwise_right_shift(payload, 2), 0x03),
                torch.bitwise_and(torch.bitwise_right_shift(payload, 4), 0x03),
                torch.bitwise_right_shift(payload, 6),
            ]
            return torch.stack(pieces, dim=1).reshape(-1)[:count].to(torch.int64)
        if width == 1:
            payload = packed[: (count + 7) // 8]
            bit_offsets = torch.arange(8, device=packed.device, dtype=torch.uint8)
            bits = torch.bitwise_and(torch.bitwise_right_shift(payload.unsqueeze(-1), bit_offsets), 1)
            return bits.reshape(-1)[:count].to(torch.int64)
        total_bits = count * width
        used_bytes = (total_bits + 7) // 8
        payload = packed[:used_bytes].to(torch.int64)
        bit_offsets = torch.arange(8, device=packed.device, dtype=torch.int64)
        bits = ((payload.unsqueeze(-1) >> bit_offsets) & 1).reshape(-1)[:total_bits]
        bit_weights = (1 << torch.arange(width, device=packed.device, dtype=torch.int64)).view(1, width)
        return (bits.view(count, width) * bit_weights).sum(dim=1).to(torch.int64)

    chunk_values = max(8, (65536 // max(1, width)) * 8)
    byte_bit_offsets = torch.arange(8, device=packed.device, dtype=torch.uint8)
    value_bit_weights = (1 << torch.arange(width, device=packed.device, dtype=torch.int64)).view(1, width)
    unpacked_chunks: list[torch.Tensor] = []
    packed_offset = 0
    for start in range(0, count, chunk_values):
        chunk_count = min(chunk_values, count - start)
        chunk_bytes = (chunk_count * width + 7) // 8
        payload = packed[packed_offset : packed_offset + chunk_bytes]
        packed_offset += chunk_bytes
        bits = torch.bitwise_and(torch.bitwise_right_shift(payload.unsqueeze(-1), byte_bit_offsets), 1)
        flat_bits = bits.reshape(-1)[: chunk_count * width].to(torch.int64)
        values = (flat_bits.view(chunk_count, width) * value_bit_weights).sum(dim=1).to(torch.int64)
        unpacked_chunks.append(values)
    if len(unpacked_chunks) == 1:
        return unpacked_chunks[0]
    return torch.cat(unpacked_chunks, dim=0)


def unpack_unsigned_values_compact(
    packed: torch.Tensor,
    *,
    num_values: int,
    ring_bits: int,
) -> torch.Tensor:
    count = int(num_values)
    width = int(ring_bits)
    if count == 0:
        return torch.empty(0, dtype=torch.int16, device=packed.device)
    if width <= 8:
        if width == 8:
            return packed[:count]
        if width == 4:
            payload = packed[: (count + 1) // 2]
            lo = torch.bitwise_and(payload, 0x0F)
            hi = torch.bitwise_right_shift(payload, 4)
            return torch.stack([lo, hi], dim=1).reshape(-1)[:count]
        if width == 2:
            payload = packed[: (count + 3) // 4]
            pieces = [
                torch.bitwise_and(payload, 0x03),
                torch.bitwise_and(torch.bitwise_right_shift(payload, 2), 0x03),
                torch.bitwise_and(torch.bitwise_right_shift(payload, 4), 0x03),
                torch.bitwise_right_shift(payload, 6),
            ]
            return torch.stack(pieces, dim=1).reshape(-1)[:count]
        if width == 1:
            payload = packed[: (count + 7) // 8]
            bit_offsets = torch.arange(8, device=packed.device, dtype=torch.uint8)
            bits = torch.bitwise_and(torch.bitwise_right_shift(payload.unsqueeze(-1), bit_offsets), 1)
            return bits.reshape(-1)[:count]
        total_bits = count * width
        used_bytes = (total_bits + 7) // 8
        payload = packed[:used_bytes].to(torch.int16)
        bit_offsets = torch.arange(8, device=packed.device, dtype=torch.int16)
        bits = torch.bitwise_and(torch.bitwise_right_shift(payload.unsqueeze(-1), bit_offsets), 1).reshape(-1)[:total_bits]
        bit_weights = (1 << torch.arange(width, device=packed.device, dtype=torch.int16)).view(1, width)
        return (bits.view(count, width).to(torch.int16) * bit_weights).sum(dim=1).to(torch.int16)

    if width <= 16:
        if width % 8 == 0:
            byte_width = width // 8
            payload = packed[: count * byte_width].view(count, byte_width).contiguous()
            full_bytes = torch.zeros((count, 2), dtype=torch.uint8, device=packed.device)
            full_bytes[:, :byte_width] = payload
            return full_bytes.contiguous().view(torch.int16).reshape(-1)
        chunk_values = max(8, (65536 // max(1, width)) * 8)
        byte_bit_offsets = torch.arange(8, device=packed.device, dtype=torch.uint8)
        value_bit_weights = (1 << torch.arange(width, device=packed.device, dtype=torch.int16)).view(1, width)
        unpacked_chunks: list[torch.Tensor] = []
        packed_offset = 0
        for start in range(0, count, chunk_values):
            chunk_count = min(chunk_values, count - start)
            chunk_bytes = (chunk_count * width + 7) // 8
            payload = packed[packed_offset : packed_offset + chunk_bytes]
            packed_offset += chunk_bytes
            bits = torch.bitwise_and(torch.bitwise_right_shift(payload.unsqueeze(-1), byte_bit_offsets), 1)
            flat_bits = bits.reshape(-1)[: chunk_count * width].to(torch.int16)
            values = (flat_bits.view(chunk_count, width) * value_bit_weights).sum(dim=1).to(torch.int16)
            unpacked_chunks.append(values)
        if len(unpacked_chunks) == 1:
            return unpacked_chunks[0]
        return torch.cat(unpacked_chunks, dim=0)

    if width % 8 == 0:
        byte_width = width // 8
        payload = packed[: count * byte_width].view(count, byte_width).contiguous()
        full_bytes = torch.zeros((count, 8), dtype=torch.uint8, device=packed.device)
        full_bytes[:, :byte_width] = payload
        values = full_bytes.contiguous().view(torch.int64).reshape(-1)
        return values

    return unpack_unsigned_values(packed, num_values=count, ring_bits=width)


def reduce_packed_unsigned_values(gathered: torch.Tensor, ring_bits: int) -> torch.Tensor | None:
    width = int(ring_bits)
    if gathered.ndim != 2:
        raise ValueError("gathered packed payloads must have shape [world_size, packed_bytes]")
    if gathered.dtype != torch.uint8:
        raise TypeError("packed reduction expects uint8 gathered payloads")
    if int(gathered.shape[0]) == 0:
        return torch.empty(0, dtype=torch.uint8, device=gathered.device)
    if width == 1:
        reduced = gathered[0].clone()
        for rank_idx in range(1, int(gathered.shape[0])):
            reduced = torch.bitwise_xor(reduced, gathered[rank_idx])
        return reduced
    if width == 2:
        reduced = gathered[0].clone()
        for rank_idx in range(1, int(gathered.shape[0])):
            other = gathered[rank_idx]
            reduced_low = torch.bitwise_and(reduced, 0x55)
            other_low = torch.bitwise_and(other, 0x55)
            sum_low = torch.bitwise_xor(reduced_low, other_low)
            carry_low = torch.bitwise_and(reduced_low, other_low)
            reduced_high = torch.bitwise_and(torch.bitwise_right_shift(reduced, 1), 0x55)
            other_high = torch.bitwise_and(torch.bitwise_right_shift(other, 1), 0x55)
            sum_high = torch.bitwise_xor(torch.bitwise_xor(reduced_high, other_high), carry_low)
            reduced = torch.bitwise_or(sum_low, torch.bitwise_left_shift(sum_high, 1)).to(torch.uint8)
        return reduced
    if width == 4:
        reduced = gathered[0].clone()
        for rank_idx in range(1, int(gathered.shape[0])):
            other = gathered[rank_idx]
            low = torch.bitwise_and(reduced, 0x0F).to(torch.int16)
            other_low = torch.bitwise_and(other, 0x0F).to(torch.int16)
            high = torch.bitwise_right_shift(reduced, 4).to(torch.int16)
            other_high = torch.bitwise_right_shift(other, 4).to(torch.int16)
            low_sum = torch.bitwise_and(low + other_low, 0x0F)
            high_sum = torch.bitwise_and(high + other_high, 0x0F)
            reduced = torch.bitwise_or(low_sum.to(torch.uint8), torch.bitwise_left_shift(high_sum.to(torch.uint8), 4))
        return reduced
    if width == 8:
        reduced = gathered[0].clone()
        for rank_idx in range(1, int(gathered.shape[0])):
            reduced = torch.bitwise_and(reduced.to(torch.int16) + gathered[rank_idx].to(torch.int16), 0xFF).to(torch.uint8)
        return reduced
    return None
