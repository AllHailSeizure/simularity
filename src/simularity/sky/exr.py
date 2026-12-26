"""Minimal OpenEXR reader for the pinned linear Milky Way panorama.

The NASA Deep Star Maps 2020 Milky Way background is a scanline EXR with
half-float B, G, R channels and ZIP compression. This reader also accepts
uncompressed scanline files so offline tests can round-trip a tiny
synthetic map without extra dependencies.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

_MAGIC = 20000630
_NO_COMPRESSION = 0
_ZIP_COMPRESSION = 3
_HALF = 1
_FLOAT = 2
_ZIP_LINES = 16


def _read_cstr(data: bytes, offset: int) -> tuple[str, int]:
    end = data.index(b"\x00", offset)
    return data[offset:end].decode("ascii"), end + 1


def _parse_header(data: bytes) -> tuple[dict, int]:
    if len(data) < 8:
        raise ValueError("truncated OpenEXR header")
    magic, version = struct.unpack_from("<II", data, 0)
    if magic != _MAGIC:
        raise ValueError("not an OpenEXR file")
    if version & 0x200:
        raise ValueError("tiled OpenEXR files are not supported")
    offset = 8
    attrs: dict[str, tuple[str, bytes]] = {}
    while True:
        if offset >= len(data):
            raise ValueError("truncated OpenEXR header")
        if data[offset] == 0:
            offset += 1
            break
        name, offset = _read_cstr(data, offset)
        typ, offset = _read_cstr(data, offset)
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        attrs[name] = (typ, data[offset : offset + size])
        offset += size
    return attrs, offset


def _channels(blob: bytes) -> list[tuple[str, int]]:
    channels = []
    offset = 0
    while offset < len(blob) and blob[offset] != 0:
        name, offset = _read_cstr(blob, offset)
        pixel_type = struct.unpack_from("<i", blob, offset)[0]
        offset += 4
        offset += 4  # pLinear + reserved
        x_samp, y_samp = struct.unpack_from("<ii", blob, offset)
        offset += 8
        if x_samp != 1 or y_samp != 1:
            raise ValueError("subsampled OpenEXR channels are not supported")
        channels.append((name, pixel_type))
    return channels


def _window(blob: bytes) -> tuple[int, int, int, int]:
    return struct.unpack("<iiii", blob)


def _reconstruct_zip(payload: bytes) -> bytes:
    raw = zlib.decompress(payload)
    if not raw:
        return raw
    delta = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    delta[1:] -= 128
    recon = (np.cumsum(delta) & 255).astype(np.uint8)
    out = np.empty(recon.size, dtype=np.uint8)
    half = (recon.size + 1) // 2
    out[0::2] = recon[:half]
    out[1::2] = recon[half:]
    return out.tobytes()


def _decode_channels(
    payload: bytes, channels: list[tuple[str, int]], width: int, nlines: int
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    offset = 0
    for name, pixel_type in channels:
        if pixel_type == _HALF:
            count = width * nlines
            nbytes = count * 2
            values = np.frombuffer(payload, dtype="<f2", count=count, offset=offset)
            offset += nbytes
        elif pixel_type == _FLOAT:
            count = width * nlines
            nbytes = count * 4
            values = np.frombuffer(payload, dtype="<f4", count=count, offset=offset)
            offset += nbytes
        else:
            raise ValueError(f"unsupported OpenEXR pixel type {pixel_type}")
        arrays[name] = np.asarray(values, dtype=np.float32).reshape(nlines, width)
    return arrays


def read_exr_rgb(path) -> np.ndarray:
    """Read a scanline RGB OpenEXR as linear ``float32`` with shape ``(H, W, 3)``."""
    data = Path(path).read_bytes() if not isinstance(path, (bytes, bytearray)) else bytes(path)
    attrs, offset = _parse_header(data)
    if "channels" not in attrs or "dataWindow" not in attrs or "compression" not in attrs:
        raise ValueError("OpenEXR header is missing required attributes")
    channels = _channels(attrs["channels"][1])
    names = [name for name, _ in channels]
    if not {"R", "G", "B"} <= set(names):
        raise ValueError("OpenEXR file must contain R, G, and B channels")
    compression = attrs["compression"][1][0]
    if compression not in (_NO_COMPRESSION, _ZIP_COMPRESSION):
        raise ValueError(f"unsupported OpenEXR compression {compression}")
    x_min, y_min, x_max, y_max = _window(attrs["dataWindow"][1])
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    if width <= 0 or height <= 0:
        raise ValueError("OpenEXR data window is empty")
    lines_per_chunk = 1 if compression == _NO_COMPRESSION else _ZIP_LINES
    n_chunks = (height + lines_per_chunk - 1) // lines_per_chunk
    offsets = struct.unpack_from("<" + "Q" * n_chunks, data, offset)
    rgb = np.empty((height, width, 3), dtype=np.float32)
    for chunk_offset in offsets:
        y, size = struct.unpack_from("<ii", data, chunk_offset)
        payload = data[chunk_offset + 8 : chunk_offset + 8 + size]
        if compression == _ZIP_COMPRESSION:
            payload = _reconstruct_zip(payload)
        row = y - y_min
        nlines = min(lines_per_chunk, height - row)
        decoded = _decode_channels(payload, channels, width, nlines)
        rgb[row : row + nlines, :, 0] = decoded["R"]
        rgb[row : row + nlines, :, 1] = decoded["G"]
        rgb[row : row + nlines, :, 2] = decoded["B"]
    return rgb


def write_uncompressed_exr_rgb(path, rgb) -> Path:
    """Write a tiny uncompressed half-float RGB scanline EXR for tests."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    height, width, _ = rgb.shape
    path = Path(path)

    def attr(name: str, typ: str, payload: bytes) -> bytes:
        return name.encode("ascii") + b"\x00" + typ.encode("ascii") + b"\x00" + struct.pack("<I", len(payload)) + payload

    channel = b""
    for name in ("B", "G", "R"):
        channel += name.encode("ascii") + b"\x00" + struct.pack("<iB3xii", _HALF, 0, 1, 1)
    channel += b"\x00"
    header = struct.pack("<II", _MAGIC, 2)
    header += attr("channels", "chlist", channel)
    header += attr("compression", "compression", bytes([_NO_COMPRESSION]))
    window = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header += attr("dataWindow", "box2i", window)
    header += attr("displayWindow", "box2i", window)
    header += attr("lineOrder", "lineOrder", b"\x00")
    header += attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += b"\x00"

    scanline_bytes = width * 3 * 2
    offset_table_size = height * 8
    cursor = len(header) + offset_table_size
    offsets = []
    chunks = []
    half = rgb.astype("<f2")
    for y in range(height):
        payload = b"".join(half[y, :, ch].tobytes() for ch in (2, 1, 0))
        chunk = struct.pack("<ii", y, scanline_bytes) + payload
        offsets.append(cursor)
        chunks.append(chunk)
        cursor += len(chunk)
    path.write_bytes(header + struct.pack("<" + "Q" * height, *offsets) + b"".join(chunks))
    return path
