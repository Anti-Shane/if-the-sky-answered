"""Cache matching fine-frequency slices of six Parkes scans from each epoch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen

import fsspec
import h5py
import hdf5plugin  # Registers compression filters for the archived HDF5 products.
import numpy as np

ROOT = "https://bldata.berkeley.edu/ATLAS/"
EPOCHS = {
    "2025-07-31": ("PKS_Jul_31_2025", ".0000.fil", None),
    "2025-09-12": ("PKS_Sep_12_2025", ".0000.h5", 18846),
    "2025-10-05": ("PKS_Oct_05_2025", ".0000.h5", None),
}
TILE = 256
# A frequency interval shared across epochs and contained in one HDF5 chunk.
FIRST = 50_000_384
CHANNELS = 262_144
ROWS = 20
USER_AGENT = {"User-Agent": "CourseProject/1.0 (bounded scientific data range requests)"}


def range_bytes(url, start, stop):
    request = Request(url, headers={**USER_AGENT, "Range": f"bytes={start}-{stop - 1}"})
    with urlopen(request, timeout=30) as reply:
        expected = f"bytes {start}-{stop - 1}/"
        content_range = reply.headers.get("Content-Range", "")
        if reply.status != 206 or not content_range.startswith(expected):
            raise ValueError(f"Archive did not honor byte range for {url}")
        data = reply.read()
        if len(data) != stop - start:
            raise ValueError(f"Truncated byte range for {url}")
        return data, int(content_range.rsplit("/", 1)[1])


def filterbank_header(data):
    field_types = {
        **dict.fromkeys("machine_id telescope_id data_type nchans nbeams ibeam nbits nifs".split(), "<i"),
        **dict.fromkeys("src_raj src_dej az_start za_start fch1 foff tstart tsamp".split(), "<d"),
        **dict.fromkeys("source_name rawdatafile".split(), "string"),
    }
    source = BytesIO(data)

    def field(fmt):
        return struct.unpack(fmt, source.read(struct.calcsize(fmt)))[0]

    def word():
        length = field("<i")
        if not 0 < length < 256:
            raise ValueError("Invalid SIGPROC header field length.")
        return source.read(length).decode("ascii")

    if word() != "HEADER_START":
        raise ValueError("Missing SIGPROC header.")
    values = {}
    key = word()
    while key != "HEADER_END":
        fmt = field_types[key]
        values[key] = word() if fmt == "string" else field(fmt)
        key = word()
    return values, source.tell()


def from_fil(url):
    data, length = range_bytes(url, 0, 1024)
    header, start = filterbank_header(data)
    if header["nbits"] != 32 or header["nifs"] != 1:
        raise ValueError("Expected single-IF float32 Parkes product.")
    n_channels = header["nchans"]
    row_bytes = 4 * n_channels
    available, remainder = divmod(length - start, row_bytes)
    if remainder or available < ROWS or n_channels < FIRST + CHANNELS:
        raise ValueError(f"Unexpected filterbank dimensions for {url}")
    power = []
    for row in range(ROWS):
        left = start + row * row_bytes + FIRST * 4
        raw, _ = range_bytes(url, left, left + CHANNELS * 4)
        power.append(np.frombuffer(raw, dtype="<f4"))
    return np.stack(power), header


def from_h5(url):
    with fsspec.open(url, block_size=2**20, timeout=35) as remote:
        with h5py.File(remote, "r") as file:
            data = file["data"]
            if data.shape[0] < ROWS or data.shape[1] != 1 or data.shape[2] < FIRST + CHANNELS:
                raise ValueError(f"Unexpected HDF5 dimensions {data.shape} for {url}")
            return data[:ROWS, 0, FIRST:FIRST + CHANNELS], dict(data.attrs)


def fetch_one(url):
    power, meta = (from_fil if url.endswith(".fil") else from_h5)(url)
    if not np.all(np.isfinite(power)):
        raise ValueError(f"Nonfinite power in {url}")
    print("Read", url.rsplit("/", 1)[1], power.shape, flush=True)
    return power, meta


def fetch(date, settings, dest, workers):
    folder, suffix, minimum = settings
    site = ROOT + folder + "/blc00/"
    with closing(urlopen(site, timeout=20)) as listing:
        files = sorted(name for name in re.findall(r'href="([^"]+)"', listing.read().decode())
                       if name.endswith(suffix)
                       and (minimum is None or int(name.split("_")[2]) >= minimum))
    roles = [name.split("_")[5] for name in files]
    if roles != list("SRSRSR"):
        raise ValueError(f"{date}: expected chronological source/reference pairs, got {roles}")
    urls = [site + name for name in files]
    with ThreadPoolExecutor(workers) as pool:
        observed = list(pool.map(fetch_one, urls))
    spectra = np.stack([power for power, _ in observed])
    headers = [header for _, header in observed]
    grids = {(meta["fch1"], meta["foff"], meta["tsamp"]) for meta in headers}
    if len(grids) != 1:
        raise ValueError("The scan grids are not aligned.")
    base, step, cadence = grids.pop()
    times = np.array([m["tstart"] for m in headers])
    if not np.all(np.diff(times) * 86400 >= ROWS * cadence - 0.1):
        raise ValueError("Overlapping scans or inconsistent time stamps.")
    hours = (times[:, None] - times[0]) * 24 + cadence * (np.arange(ROWS) + 0.5) / 3600
    ra_dec = np.array([[m["src_raj"], m["src_dej"]] for m in headers])
    if not np.all(np.linalg.norm(ra_dec[::2] - ra_dec[1::2], axis=1) > 0):
        raise ValueError("A reference pointing equals its source pointing.")
    windows = spectra.reshape(6, ROWS, -1, TILE).transpose(2, 0, 1, 3)
    tile_mhz = base + step * (FIRST + TILE * np.arange(len(windows)))
    target = dest / f"parkes-{date}.npz"
    with target.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, power=windows, hours=hours, tile_mhz=tile_mhz,
                            channel_hz=step * 1e6, urls=urls, pointings=ra_dec)
    target.with_suffix(".tmp").replace(target)
    print(date, target, windows.shape, tile_mhz[[0, -1]], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epoch", choices=EPOCHS, action="append")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for date in args.epoch or EPOCHS:
        if not (args.data / f"parkes-{date}.npz").exists():
            fetch(date, EPOCHS[date], args.data, args.workers)


if __name__ == "__main__":
    main()
