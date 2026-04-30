from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch

from .runtime import (
    PreprocCache,
    _compact_dtype_for_ring_bits,
    causal_packed_entry_count,
    int_matmul,
    pack_causal_square,
    ring_mask,
    scatter_causal_square,
    wrap_signed,
    wrap_unsigned,
)


def _digit_widths(total_bits: int, digit_bits: int) -> list[int]:
    widths: list[int] = []
    remaining = int(total_bits)
    while remaining > 0:
        width = min(int(digit_bits), remaining)
        widths.append(width)
        remaining -= width
    return widths


def _randint_with_generator(
    low: int,
    high: int,
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    generator_device = torch.device(getattr(generator, "device", "cpu"))
    if generator_device.type == device.type:
        return torch.randint(low, high, shape, generator=generator, dtype=torch.int64, device=device)
    sample = torch.randint(low, high, shape, generator=generator, dtype=torch.int64, device="cpu")
    return sample if device.type == "cpu" else sample.to(device=device)


def _random_unsigned(shape: tuple[int, ...], ring_bits: int, *, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    if ring_bits <= 31:
        return _randint_with_generator(0, 1 << ring_bits, shape, generator=generator, device=device)
    high = _randint_with_generator(0, 1 << (ring_bits - 31), shape, generator=generator, device=device)
    low = _randint_with_generator(0, 1 << 31, shape, generator=generator, device=device)
    return wrap_unsigned((high << 31) + low, ring_bits, device=device)


def _randbit_with_generator(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    generator_device = torch.device(getattr(generator, "device", "cpu"))
    if generator_device.type == device.type:
        return torch.empty(shape, dtype=torch.uint8, device=device).random_(0, 2, generator=generator)
    sample = torch.empty(shape, dtype=torch.uint8, device="cpu").random_(0, 2, generator=generator)
    return sample if device.type == "cpu" else sample.to(device=device)


def _randbit_with_device_generator(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.uint8, device=device).random_(0, 2, generator=generator)


def _random_unsigned_small(
    shape: tuple[int, ...],
    ring_bits: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    if int(ring_bits) <= 8:
        dtype = torch.int16
    elif int(ring_bits) <= 16:
        dtype = torch.int32
    else:
        raise ValueError("small-ring sampler only supports ring_bits <= 16")
    generator_device = torch.device(getattr(generator, "device", "cpu"))
    upper = 1 << int(ring_bits)
    if generator_device.type == device.type:
        return torch.empty(shape, dtype=dtype, device=device).random_(0, upper, generator=generator)
    sample = torch.empty(shape, dtype=dtype, device="cpu").random_(0, upper, generator=generator)
    return sample if device.type == "cpu" else sample.to(device=device)


def _compact_signed_from_unsigned_small(
    value_unsigned: torch.Tensor,
    *,
    ring_bits: int,
    compact_dtype: torch.dtype,
) -> torch.Tensor:
    work_dtype = torch.int16 if int(ring_bits) <= 8 else torch.int32
    work = value_unsigned.to(dtype=work_dtype)
    modulus = 1 << int(ring_bits)
    half = 1 << (int(ring_bits) - 1)
    work = torch.bitwise_and(work, modulus - 1)
    signed = torch.where(work >= half, work - modulus, work)
    return signed.to(dtype=compact_dtype)


def additive_shares_unsigned(
    value_unsigned: torch.Tensor | int,
    *,
    ring_bits: int,
    world_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> list[torch.Tensor]:
    value = wrap_unsigned(value_unsigned, ring_bits, device=device)
    shares: list[torch.Tensor] = []
    acc = torch.zeros_like(value, dtype=torch.int64, device=device)
    for _ in range(world_size - 1):
        share = _random_unsigned(tuple(value.shape), ring_bits, generator=generator, device=device)
        shares.append(wrap_signed(share, ring_bits, device=device))
        acc = wrap_unsigned(acc + share, ring_bits, device=device)
    last = wrap_unsigned(value - acc, ring_bits, device=device)
    shares.append(wrap_signed(last, ring_bits, device=device))
    return shares


def additive_shares_signed(
    value_signed: torch.Tensor | int,
    *,
    ring_bits: int,
    world_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> list[torch.Tensor]:
    return additive_shares_unsigned(
        wrap_unsigned(value_signed, ring_bits, device=device),
        ring_bits=ring_bits,
        world_size=world_size,
        generator=generator,
        device=device,
    )


@dataclass
class OfflineDealer:
    world_size: int
    frac_bits: int = 12
    total_bits: int = 52
    device: torch.device | str = "cpu"
    payload_device: torch.device | str = "cpu"
    seed: int = 0
    target_rank: int | None = None

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self.payload_device = torch.device(self.payload_device)
        self.cpu_rng = torch.Generator(device="cpu")
        self.cpu_rng.manual_seed(int(self.seed))
        self.rng = self.cpu_rng
        self.cuda_rng: torch.Generator | None = None
        if self.device.type == "cuda":
            self.cuda_rng = torch.Generator(device=self.device)
            self.cuda_rng.manual_seed(int(self.seed))
            self.rng = self.cuda_rng
        if self.target_rank is not None:
            if int(self.target_rank) < 0 or int(self.target_rank) >= int(self.world_size):
                raise ValueError("target_rank must be in [0, world_size)")
            self.target_rank = int(self.target_rank)
            self.caches = [PreprocCache({})]
        else:
            self.caches = [PreprocCache({}) for _ in range(self.world_size)]

    def _generator_for_device(self, device: torch.device) -> torch.Generator:
        if device.type == "cuda" and self.cuda_rng is not None:
            return self.cuda_rng
        return self.cpu_rng

    def save(self, cache_dir: Path) -> None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        if self.target_rank is None:
            for rank, cache in enumerate(self.caches):
                cache.save(cache_dir, rank)
        else:
            self.caches[0].save(cache_dir, int(self.target_rank))
        metadata = {
            "world_size": int(self.world_size),
            "frac_bits": int(self.frac_bits),
            "total_bits": int(self.total_bits),
            "seed": int(self.seed),
            "target_rank": None if self.target_rank is None else int(self.target_rank),
        }
        (cache_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def export_payloads(self) -> list[dict[str, object]] | dict[str, object]:
        if self.target_rank is None:
            return [dict(cache.payload) for cache in self.caches]
        return dict(self.caches[0].payload)

    def _store_compact_tensor_entry(
        self,
        cache: PreprocCache,
        key: str,
        tensor: torch.Tensor,
    ) -> None:
        cache.payload[key] = {"compact_preproc_tensor": True, "tensor": tensor.detach()}

    def _store_target_share_signed(self, key: str, share_signed: torch.Tensor, *, ring_bits: int) -> None:
        if self.target_rank is None:
            raise RuntimeError("_store_target_share_signed requires target_rank")
        compact_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
        share_to_store = share_signed if share_signed.dtype == compact_dtype else share_signed.to(dtype=compact_dtype)
        if share_to_store.device != self.payload_device:
            share_to_store = share_to_store.to(device=self.payload_device)
        self._store_compact_tensor_entry(self.caches[0], key, share_to_store)

    def _store_target_share_ring1(self, key: str, share_unsigned: torch.Tensor) -> None:
        if self.target_rank is None:
            raise RuntimeError("_store_target_share_ring1 requires target_rank")
        share_bits = torch.bitwise_and(share_unsigned.to(dtype=torch.uint8, device=self.payload_device), 1)
        stored_share = share_bits.to(dtype=torch.int8)
        stored_share.neg_()
        self._store_compact_tensor_entry(self.caches[0], key, stored_share)

    def _target_share_unsigned_on_device(
        self,
        value_unsigned: torch.Tensor,
        *,
        ring_bits: int,
        device: torch.device,
    ) -> torch.Tensor:
        if self.target_rank is None:
            raise RuntimeError("_target_share_unsigned_on_device requires target_rank")
        value_unsigned = wrap_unsigned(value_unsigned, ring_bits, device=device)
        acc = torch.zeros_like(value_unsigned, dtype=torch.int64, device=device)
        target_share: torch.Tensor | None = None
        for rank in range(int(self.world_size) - 1):
            share_unsigned = _random_unsigned(
                tuple(value_unsigned.shape),
                ring_bits,
                generator=self._generator_for_device(device),
                device=device,
            )
            if rank == int(self.target_rank):
                target_share = wrap_signed(share_unsigned, ring_bits, device=device)
            acc = wrap_unsigned(acc + share_unsigned, ring_bits, device=device)
        if int(self.target_rank) == int(self.world_size) - 1:
            target_share = wrap_signed(value_unsigned - acc, ring_bits, device=device)
        if target_share is None:
            raise RuntimeError("failed to materialize target share")
        return target_share

    def _store_shared_unsigned_on_device(
        self,
        key: str,
        value_unsigned: torch.Tensor,
        *,
        ring_bits: int,
        device: torch.device,
    ) -> None:
        if self.target_rank is not None and int(self.world_size) == 2 and int(ring_bits) <= 8:
            compact_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
            random_share_unsigned = _random_unsigned_small(
                tuple(value_unsigned.shape),
                int(ring_bits),
                generator=self._generator_for_device(device),
                device=device,
            )
            if int(self.target_rank) == 0:
                share_unsigned_small = random_share_unsigned
            else:
                share_unsigned_small = torch.bitwise_and(
                    value_unsigned.to(device=device, dtype=random_share_unsigned.dtype) - random_share_unsigned,
                    (1 << int(ring_bits)) - 1,
                )
            stored_share = _compact_signed_from_unsigned_small(
                share_unsigned_small,
                ring_bits=int(ring_bits),
                compact_dtype=compact_dtype,
            )
            if stored_share.device != self.payload_device:
                stored_share = stored_share.to(device=self.payload_device)
            self._store_compact_tensor_entry(self.caches[0], key, stored_share)
            return
        compact_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
        if self.target_rank is not None:
            share = self._target_share_unsigned_on_device(value_unsigned.to(device), ring_bits=ring_bits, device=device)
            share_to_store = share if share.dtype == compact_dtype else share.to(dtype=compact_dtype)
            if share_to_store.device != self.payload_device:
                share_to_store = share_to_store.to(device=self.payload_device)
            self._store_compact_tensor_entry(self.caches[0], key, share_to_store)
            return
        shares = additive_shares_unsigned(
            value_unsigned.to(device),
            ring_bits=ring_bits,
            world_size=self.world_size,
            generator=self._generator_for_device(device),
            device=device,
        )
        for rank, share in enumerate(shares):
            share_to_store = share if share.dtype == compact_dtype else share.to(dtype=compact_dtype)
            if share_to_store.device != self.payload_device:
                share_to_store = share_to_store.to(device=self.payload_device)
            self._store_compact_tensor_entry(self.caches[rank], key, share_to_store)

    def _store_shared_unsigned(self, key: str, value_unsigned: torch.Tensor, *, ring_bits: int) -> None:
        self._store_shared_unsigned_on_device(
            key,
            value_unsigned,
            ring_bits=ring_bits,
            device=self.device,
        )

    def _store_shared(self, key: str, value: torch.Tensor, *, ring_bits: int) -> None:
        self._store_shared_unsigned(
            key,
            wrap_unsigned(value.to(torch.int64).to(self.device), ring_bits, device=self.device),
            ring_bits=ring_bits,
        )

    def _store_public(self, key: str, value: torch.Tensor, *, ring_bits: int) -> None:
        compact_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
        tensor = value.to(dtype=compact_dtype).to(device=self.payload_device)
        if self.target_rank is not None:
            self._store_compact_tensor_entry(self.caches[0], key, tensor)
            return
        for cache in self.caches:
            self._store_compact_tensor_entry(cache, key, tensor)

    def add_shared_tensor(self, key: str, value: torch.Tensor, *, ring_bits: int) -> None:
        self._store_shared(key, value, ring_bits=ring_bits)

    def add_public_model_shares(self, model_key: str, tensor: torch.Tensor, *, ring_bits: int) -> None:
        self._store_shared(model_key, tensor.to(torch.int64), ring_bits=ring_bits)

    def add_public_tensor(self, key: str, tensor: torch.Tensor, *, ring_bits: int) -> None:
        self._store_public(key, tensor.to(torch.int64), ring_bits=ring_bits)

    def add_b2a_preproc(self, prefix: str, shape: tuple[int, ...], *, output_ring_bits: int) -> None:
        mask_bit = _randint_with_generator(0, 2, shape, generator=self.rng, device=self.device)
        self._store_shared_unsigned(f"{prefix}/mask_bit_z2", mask_bit, ring_bits=1)
        self._store_shared_unsigned(f"{prefix}/mask_bit_arith", mask_bit, ring_bits=output_ring_bits)

    def add_small_lut_selector_b2a_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        input_ring_bits: int,
        output_ring_bits: int,
    ) -> None:
        shift = _random_unsigned(shape, int(input_ring_bits), generator=self.rng, device=self.device)
        domain = 1 << int(input_ring_bits)
        neg_shift = wrap_unsigned(-shift, int(input_ring_bits), device=self.device)
        entries = torch.arange(domain, dtype=torch.int64, device=self.device).view((1,) * len(shape) + (domain,))
        selector = (entries == neg_shift.unsqueeze(-1)).to(torch.int64)
        self._store_shared(f"{prefix}/shift_mask", shift, ring_bits=int(input_ring_bits))
        self._store_shared(f"{prefix}/selector_neg_shift", selector, ring_bits=1)
        self.add_b2a_preproc(f"{prefix}/selector_b2a", tuple(shape) + (domain,), output_ring_bits=int(output_ring_bits))

    def add_interval_select_stacked_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        compare_ring_bits: int,
        compare_digit_bits: int,
        output_ring_bits: int,
        threshold_count: int,
    ) -> None:
        self.add_ltrand_preproc(
            f"{prefix}/compare_outer",
            shape,
            input_ring_bits=compare_ring_bits,
            trunc_bits=compare_ring_bits - 1,
            digit_bits=compare_digit_bits,
            output_ring_bits=1,
            small_ltz_use_b2a=False,
            include_small_ltz=False,
        )
        helper_ring_bits = len(_digit_widths(compare_ring_bits - 1, compare_digit_bits)) + 1
        helper_domain = 1 << helper_ring_bits
        helper_entries = torch.arange(helper_domain, dtype=torch.int64, device=self.device).view((1,) * len(shape) + (helper_domain,))
        helper_shift_masks = []
        helper_tables = []
        b2a_mask_bit_z2 = []
        b2a_mask_bit_arith = []
        for _ in range(int(threshold_count)):
            shift = _random_unsigned(shape, helper_ring_bits, generator=self.rng, device=self.device)
            delta = wrap_unsigned(helper_entries - shift.unsqueeze(-1), helper_ring_bits, device=self.device)
            helper_shift_masks.append(shift)
            helper_tables.append((delta >= (1 << (helper_ring_bits - 1))).to(torch.int64))
            mask_bit = _randint_with_generator(0, 2, shape, generator=self.rng, device=self.device)
            b2a_mask_bit_z2.append(mask_bit)
            b2a_mask_bit_arith.append(mask_bit)
        self._store_shared(
            f"{prefix}/compare_helper_shift_mask_stacked",
            torch.stack(helper_shift_masks, dim=-1),
            ring_bits=helper_ring_bits,
        )
        self._store_shared(
            f"{prefix}/compare_helper_table_stacked",
            torch.stack(helper_tables, dim=-2),
            ring_bits=1,
        )
        self._store_shared(
            f"{prefix}/compare_b2a_mask_bit_z2_stacked",
            torch.stack(b2a_mask_bit_z2, dim=-1),
            ring_bits=1,
        )
        self._store_shared(
            f"{prefix}/compare_b2a_mask_bit_arith_stacked",
            torch.stack(b2a_mask_bit_arith, dim=-1),
            ring_bits=output_ring_bits,
        )

    def add_small_ltz_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        compare_ring_bits: int,
        output_ring_bits: int,
        table_ring_bits: int,
    ) -> None:
        shift = _random_unsigned(shape, compare_ring_bits, generator=self.rng, device=self.device)
        domain = 1 << compare_ring_bits
        entries = torch.arange(domain, dtype=torch.int64, device=self.device).view((1,) * len(shape) + (domain,))
        delta = wrap_unsigned(entries - shift.unsqueeze(-1), compare_ring_bits, device=self.device)
        values = (delta >= (1 << (compare_ring_bits - 1))).to(torch.int64)
        self._store_shared(f"{prefix}/shift_mask", shift, ring_bits=compare_ring_bits)
        self._store_shared(f"{prefix}/ltz_table", values, ring_bits=table_ring_bits)

    def add_small_lut_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        input_ring_bits: int,
        values_fp: torch.Tensor,
        output_ring_bits: int,
    ) -> None:
        shift = _random_unsigned(shape, input_ring_bits, generator=self.rng, device=self.device)
        domain = 1 << input_ring_bits
        payload_shape = tuple(values_fp.shape[:-1])
        entries = torch.arange(domain, dtype=torch.int64, device=self.device).view(*([1] * len(shape)), *([1] * len(payload_shape)), domain)
        shift_view = shift.view(*shape, *([1] * (len(payload_shape) + 1)))
        shifted_idx = wrap_unsigned(entries - shift_view, input_ring_bits, device=self.device)
        if payload_shape:
            shifted_idx = shifted_idx.expand(*shape, *payload_shape, domain)
        values_view = values_fp.to(torch.int64).to(self.device).view(*([1] * len(shape)), *payload_shape, domain).expand(*shape, *payload_shape, domain)
        shifted_values = torch.gather(values_view, dim=-1, index=shifted_idx.to(torch.long))
        self._store_shared(f"{prefix}/shift_mask", shift, ring_bits=input_ring_bits)
        self._store_shared(f"{prefix}/lut_table", shifted_values, ring_bits=output_ring_bits)

    def add_sparse_diff_small_lut_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        input_ring_bits: int,
        public_vectors: torch.Tensor,
        output_ring_bits: int,
    ) -> None:
        # The direct dealer path can materialize the full shifted table immediately.
        self.add_small_lut_preproc(
            prefix,
            shape,
            input_ring_bits=int(input_ring_bits),
            values_fp=public_vectors,
            output_ring_bits=int(output_ring_bits),
        )

    def add_ltrand_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        input_ring_bits: int,
        trunc_bits: int,
        digit_bits: int,
        output_ring_bits: int,
        small_ltz_use_b2a: bool,
        include_small_ltz: bool = True,
    ) -> None:
        widths = _digit_widths(trunc_bits, digit_bits)
        compare_ring_bits = len(widths) + 1
        quotient_bits = input_ring_bits - trunc_bits
        r0 = _random_unsigned(shape, trunc_bits, generator=self.rng, device=self.device)
        r1 = _random_unsigned(shape, quotient_bits, generator=self.rng, device=self.device)
        r_mask_unsigned = r0 + (r1 << trunc_bits)
        self._store_shared(f"{prefix}/r_mask", wrap_signed(r_mask_unsigned, input_ring_bits, device=self.device), ring_bits=input_ring_bits)
        self._store_shared(f"{prefix}/r1", r1, ring_bits=output_ring_bits)
        rhigh_plain = (r1 >> (input_ring_bits - trunc_bits - 1)) & 1
        self._store_shared(f"{prefix}/rhigh", rhigh_plain, ring_bits=output_ring_bits)

        remaining_digit = r0.clone()
        for idx, width in enumerate(widths):
            digit = remaining_digit & ((1 << width) - 1)
            remaining_digit = remaining_digit >> width
            entries = torch.arange(1 << width, dtype=torch.int64, device=self.device).view((1,) * len(shape) + ((1 << width),))
            values = torch.where(entries < digit.unsqueeze(-1), -torch.ones_like(entries), torch.where(entries == digit.unsqueeze(-1), torch.zeros_like(entries), torch.ones_like(entries)))
            self._store_shared(f"{prefix}/sign_table_{idx}", values, ring_bits=compare_ring_bits)

        if include_small_ltz:
            self.add_small_ltz_preproc(
                f"{prefix}/small_ltz",
                shape,
                compare_ring_bits=compare_ring_bits,
                output_ring_bits=output_ring_bits,
                table_ring_bits=1 if small_ltz_use_b2a else output_ring_bits,
            )
            if small_ltz_use_b2a:
                self.add_b2a_preproc(f"{prefix}/small_ltz/b2a", shape, output_ring_bits=output_ring_bits)

    def add_prob_trunc_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        ring_bits: int,
        trunc_bits: int,
    ) -> None:
        if trunc_bits <= 0 or trunc_bits >= ring_bits - 1:
            raise ValueError("probabilistic truncation requires 0 < trunc_bits < ring_bits - 1")
        high_bits = ring_bits - 1 - trunc_bits
        r_low = _random_unsigned(shape, trunc_bits, generator=self.rng, device=self.device)
        r_high = _random_unsigned(shape, high_bits, generator=self.rng, device=self.device)
        r_mask_unsigned = r_low + (r_high << trunc_bits)
        self._store_shared(f"{prefix}/r_mask", wrap_signed(r_mask_unsigned, ring_bits, device=self.device), ring_bits=ring_bits)
        self._store_shared(f"{prefix}/r_trunc", wrap_signed(r_high, ring_bits, device=self.device), ring_bits=ring_bits)

    def add_mul_triple(self, prefix: str, shape: tuple[int, ...], *, ring_bits: int) -> None:
        a = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed(a * b, ring_bits, device=self.device)
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/c", c, ring_bits=ring_bits)

    def add_outer_mul_triple(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        lower_count: int,
        upper_count: int,
        ring_bits: int,
    ) -> None:
        lower_count = int(lower_count)
        upper_count = int(upper_count)
        if lower_count <= 0 or upper_count <= 0:
            raise ValueError("outer multiplication triple requires positive lower/upper counts")
        if self.target_rank is not None and int(self.world_size) == 2:
            c_shape = tuple(shape) + (upper_count * lower_count,)
            if int(ring_bits) == 1:
                a_unsigned = _randbit_with_generator(
                    tuple(shape) + (lower_count,),
                    generator=self.rng,
                    device=self.device,
                )
                b_unsigned = _randbit_with_generator(
                    tuple(shape) + (upper_count,),
                    generator=self.rng,
                    device=self.device,
                )
                a0_unsigned = _randbit_with_generator(
                    tuple(shape) + (lower_count,),
                    generator=self._generator_for_device(self.device),
                    device=self.device,
                )
                b0_unsigned = _randbit_with_generator(
                    tuple(shape) + (upper_count,),
                    generator=self._generator_for_device(self.device),
                    device=self.device,
                )
                c0_unsigned = _randbit_with_generator(
                    c_shape,
                    generator=self._generator_for_device(self.device),
                    device=self.device,
                )
                if int(self.target_rank) == 0:
                    self._store_target_share_ring1(f"{prefix}/a", a0_unsigned)
                    self._store_target_share_ring1(f"{prefix}/b", b0_unsigned)
                    self._store_target_share_ring1(f"{prefix}/c", c0_unsigned)
                    return
                a1_unsigned = torch.bitwise_xor(a_unsigned, a0_unsigned)
                b1_unsigned = torch.bitwise_xor(b_unsigned, b0_unsigned)
                c_unsigned = torch.bitwise_and(
                    b_unsigned.unsqueeze(-1),
                    a_unsigned.unsqueeze(-2),
                ).reshape(c_shape)
                c1_unsigned = torch.bitwise_xor(c_unsigned, c0_unsigned)
                self._store_target_share_ring1(f"{prefix}/a", a1_unsigned)
                self._store_target_share_ring1(f"{prefix}/b", b1_unsigned)
                self._store_target_share_ring1(f"{prefix}/c", c1_unsigned)
                return
            if int(self.target_rank) == 0:
                a = wrap_signed(
                    _random_unsigned(tuple(shape) + (lower_count,), ring_bits, generator=self.rng, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                b = wrap_signed(
                    _random_unsigned(tuple(shape) + (upper_count,), ring_bits, generator=self.rng, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
                self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
                c0_unsigned = _random_unsigned(
                    c_shape,
                    ring_bits,
                    generator=self._generator_for_device(self.device),
                    device=self.device,
                )
                self._store_target_share_signed(
                    f"{prefix}/c",
                    wrap_signed(c0_unsigned, ring_bits, device=self.device),
                    ring_bits=ring_bits,
                )
                return
        if int(ring_bits) == 1:
            a_unsigned = _randbit_with_generator(
                tuple(shape) + (lower_count,),
                generator=self.rng,
                device=self.device,
            )
            b_unsigned = _randbit_with_generator(
                tuple(shape) + (upper_count,),
                generator=self.rng,
                device=self.device,
            )
            c_unsigned = torch.bitwise_and(
                b_unsigned.unsqueeze(-1),
                a_unsigned.unsqueeze(-2),
            ).reshape(tuple(shape) + (upper_count * lower_count,))
            self._store_shared_unsigned(f"{prefix}/a", a_unsigned, ring_bits=1)
            self._store_shared_unsigned(f"{prefix}/b", b_unsigned, ring_bits=1)
            self._store_shared_unsigned(f"{prefix}/c", c_unsigned, ring_bits=1)
            return
        a = wrap_signed(
            _random_unsigned(tuple(shape) + (lower_count,), ring_bits, generator=self.rng, device=self.device),
            ring_bits,
            device=self.device,
        )
        b = wrap_signed(
            _random_unsigned(tuple(shape) + (upper_count,), ring_bits, generator=self.rng, device=self.device),
            ring_bits,
            device=self.device,
        )
        c = wrap_signed(
            (b.unsqueeze(-1) * a.unsqueeze(-2)).reshape(tuple(shape) + (upper_count * lower_count,)),
            ring_bits,
            device=self.device,
        )
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/c", c, ring_bits=ring_bits)

    def add_mul3_triple(self, prefix: str, shape: tuple[int, ...], *, ring_bits: int) -> None:
        a = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        ab = wrap_signed(a * b, ring_bits, device=self.device)
        ac = wrap_signed(a * c, ring_bits, device=self.device)
        bc = wrap_signed(b * c, ring_bits, device=self.device)
        abc = wrap_signed(ab * c, ring_bits, device=self.device)
        for key, value in {
            "a": a,
            "b": b,
            "c": c,
            "ab": ab,
            "ac": ac,
            "bc": bc,
            "abc": abc,
        }.items():
            self._store_shared(f"{prefix}/{key}", value, ring_bits=ring_bits)

    def add_linquad_preproc(self, prefix: str, shape: tuple[int, ...], *, ring_bits: int) -> None:
        a = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        ac = wrap_signed(a * c, ring_bits, device=self.device)
        bc = wrap_signed(b * c, ring_bits, device=self.device)
        c2 = wrap_signed(c * c, ring_bits, device=self.device)
        bc2 = wrap_signed(b * c2, ring_bits, device=self.device)
        for key, value in {
            "a": a,
            "b": b,
            "c": c,
            "ac": ac,
            "bc": bc,
            "c2": c2,
            "bc2": bc2,
        }.items():
            self._store_shared(f"{prefix}/{key}", value, ring_bits=ring_bits)

    def add_dot_square_preproc(self, prefix: str, shape: tuple[int, ...], *, ring_bits: int) -> None:
        a = wrap_signed(_random_unsigned(shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed((a * a).sum(dim=-1), ring_bits, device=self.device)
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/c", c, ring_bits=ring_bits)

    def add_mul_vector_scalar_vector_preproc(
        self,
        prefix: str,
        vector_shape: tuple[int, ...],
        scalar_shape: tuple[int, ...],
        *,
        ring_bits: int,
    ) -> None:
        a = wrap_signed(_random_unsigned(vector_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(scalar_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed(_random_unsigned(vector_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b_view = b.unsqueeze(-1)
        ab = wrap_signed(a * b_view, ring_bits, device=self.device)
        ac = wrap_signed(a * c, ring_bits, device=self.device)
        bc = wrap_signed(c * b_view, ring_bits, device=self.device)
        abc = wrap_signed(ab * c, ring_bits, device=self.device)
        for key, value in {
            "a": a,
            "b": b,
            "c": c,
            "ab": ab,
            "ac": ac,
            "bc": bc,
            "abc": abc,
        }.items():
            self._store_shared(f"{prefix}/{key}", value, ring_bits=ring_bits)

    def add_mul_vector_scalar_preproc(
        self,
        prefix: str,
        vector_shape: tuple[int, ...],
        scalar_shape: tuple[int, ...],
        *,
        ring_bits: int,
    ) -> None:
        a = wrap_signed(_random_unsigned(vector_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(scalar_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        ab = wrap_signed(a * b.unsqueeze(-1), ring_bits, device=self.device)
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/ab", ab, ring_bits=ring_bits)

    def add_matmul_triple(
        self,
        prefix: str,
        left_shape: tuple[int, ...],
        right_shape: tuple[int, ...],
        *,
        ring_bits: int,
    ) -> None:
        a = wrap_signed(_random_unsigned(left_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(right_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed(int_matmul(a, b), ring_bits, device=self.device)
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/c", c, ring_bits=ring_bits)

    def add_causal_packed_output_matmul_triple(
        self,
        prefix: str,
        left_shape: tuple[int, ...],
        right_shape: tuple[int, ...],
        *,
        ring_bits: int,
    ) -> None:
        if len(left_shape) < 2 or len(right_shape) < 2:
            raise ValueError("causal packed output matmul expects matrix-shaped operands")
        if int(left_shape[-1]) != int(right_shape[-2]):
            raise ValueError("matmul inner dimensions do not match")
        seq_len = int(left_shape[-2])
        if int(right_shape[-1]) != seq_len:
            raise ValueError("causal packed output matmul expects a square output")
        a = wrap_signed(_random_unsigned(left_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(right_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed(pack_causal_square(int_matmul(a, b)), ring_bits, device=self.device)
        if int(c.shape[-1]) != causal_packed_entry_count(seq_len):
            raise RuntimeError("internal causal packing produced the wrong number of entries")
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/c", c, ring_bits=ring_bits)

    def add_causal_packed_left_matmul_triple(
        self,
        prefix: str,
        left_shape: tuple[int, ...],
        right_shape: tuple[int, ...],
        *,
        seq_len: int,
        ring_bits: int,
    ) -> None:
        seq = int(seq_len)
        if int(left_shape[-1]) != causal_packed_entry_count(seq):
            raise ValueError("causal packed-left matmul expects triangular left_shape[-1]")
        if int(right_shape[-2]) != seq:
            raise ValueError("causal packed-left matmul expects right_shape[-2] == seq_len")
        a = wrap_signed(_random_unsigned(left_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(right_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        c = wrap_signed(int_matmul(scatter_causal_square(a, seq), b), ring_bits, device=self.device)
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/c", c, ring_bits=ring_bits)

    def add_masked_right_matmul_preproc(
        self,
        prefix: str,
        left_shape: tuple[int, ...],
        right_value: torch.Tensor,
        *,
        ring_bits: int,
    ) -> None:
        right_value = right_value.to(torch.int64).to(self.device)
        a = wrap_signed(_random_unsigned(left_shape, ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        b = wrap_signed(_random_unsigned(tuple(right_value.shape), ring_bits, generator=self.rng, device=self.device), ring_bits, device=self.device)
        masked_right = wrap_signed(right_value - b, ring_bits, device=self.device)
        base = wrap_signed(int_matmul(a, right_value), ring_bits, device=self.device)
        self._store_shared(f"{prefix}/a", a, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/b", b, ring_bits=ring_bits)
        self._store_shared(f"{prefix}/base", base, ring_bits=ring_bits)
        self._store_public(f"{prefix}/masked_right", masked_right, ring_bits=ring_bits)
