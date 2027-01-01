# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recover accepted states of a workspace run from its output journal."""

from dataclasses import asdict, fields, is_dataclass
from hashlib import sha256
from DARCY_WARP_PACKAGE.file_identity import update_digest
import json
import math
import os
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

try:
    import orjson
except ImportError:
    orjson = None

from DARCY_WARP_PACKAGE.physics.sfr import ChannelState


HEAD_HEADER = struct.Struct("<iidd16siii")
_SINGLE_HEAD_HEADER = struct.Struct("<iiff16siii")


def _serialisable_controls(value):
    """Convert resolved controls and small scalar diagnostic records to JSON.

    :param value: Native solver options or effective solver settings.
    """
    # Detailed channel histories contain millions of plain floating point
    # observations. Avoid inspecting dataclass metadata for each scalar.
    if type(value) is float:
        return value if math.isfinite(value) else None
    if type(value) in (int, bool, str) or value is None:
        return value
    if is_dataclass(value):
        return _serialisable_controls(asdict(value))
    if isinstance(value, dict):
        return {key: _serialisable_controls(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serialisable_controls(item) for item in value]
    if isinstance(value, np.generic):
        return _serialisable_controls(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def encode_step(record):
    """Encode finite reach histories directly, preserving null diagnostics."""
    if orjson is not None:
        try:
            # Nonfinite floats become null. Preserve the stdlib path for
            # integer keys, large integers and other legacy records.
            return orjson.dumps(record, default=_serialisable_controls).decode("utf-8")
        except TypeError:
            pass
    try:
        return json.dumps(record, default=_serialisable_controls, allow_nan=False)
    except ValueError:
        # Python floats bypass the encoder's default hook. Normalise rare
        # nonfinite diagnostics without walking every ordinary channel value.
        return json.dumps(_serialisable_controls(record), allow_nan=False)


class HeadRecords:
    """Index regular structured MF6 binary heads in single or double precision."""

    def __init__(self, *, stream, shape):
        self.stream = stream
        self.shape = shape
        self.offsets = {}
        self.times = {}
        nz, ny, nx = shape
        end = stream.seek(0, os.SEEK_END)
        stream.seek(0)
        first = stream.read(HEAD_HEADER.size)
        for header, dtype in ((HEAD_HEADER, '<f8'), (_SINGLE_HEAD_HEADER, '<f4')):
            if len(first) >= header.size:
                record = header.unpack_from(first)
                if record[4].strip() == b'HEAD' and record[5:] == (nx, ny, 1):
                    break
        else:
            raise ValueError('Reference or output head file does not match the structured MF6 grid')
        self.dtype = np.dtype(dtype)
        self.layer_bytes = nx * ny * self.dtype.itemsize
        stream.seek(0)
        while stream.tell() < end:
            layers = []
            for expected_layer in range(1, nz + 1):
                data = stream.read(header.size)
                if len(data) != header.size:
                    raise ValueError('Incomplete MF6 binary head record')
                step, period, _, totim, label, columns, rows, layer = header.unpack(data)
                if label.strip() != b'HEAD' or (columns, rows, layer) != (nx, ny, expected_layer):
                    raise ValueError('Invalid or incomplete MF6 binary head grid')
                if expected_layer == 1:
                    key, time = (step - 1, period - 1), totim
                elif (step - 1, period - 1) != key or totim != time:
                    raise ValueError('Inconsistent time or step across MF6 binary head layers')
                layers.append(stream.tell())
                if stream.seek(self.layer_bytes, os.SEEK_CUR) > end:
                    raise ValueError('Incomplete MF6 binary head array')
            if key in self.offsets:
                raise ValueError('Duplicate MF6 binary head timestep')
            self.offsets[key], self.times[key] = layers, time

    def read(self, *, step):
        """Read the head array for one indexed timestep.

        :param step: Zero-based timestep and period indices.
        :return: Structured head array in the file's precision.
        """
        result = np.empty(self.shape, dtype=self.dtype)
        for destination, offset in zip(result, self.offsets[step], strict=True):
            self.stream.seek(offset)
            destination.flat = np.frombuffer(self.stream.read(self.layer_bytes), dtype=self.dtype)
        return result


def read_accepted_head(*, stream, model, kstp, kper, pertim, totim):
    """Read and validate the next complete DarcyWarp binary head record.

    :param stream: Stream positioned at the start of a timestep.
    :param model: Imported model used to verify the geometry and active mask.
    :param kstp: One-based timestep.
    :param kper: One-based period.
    :param pertim: Elapsed period time.
    :param totim: Elapsed simulation time.
    :return: Active heads and original inactive values, or None at end of file.
    """
    nz, ny, nx = model.shape
    head = np.zeros(model.shape, dtype=np.float64)
    size = nx * ny * head.dtype.itemsize
    for layer in range(nz):
        header = stream.read(HEAD_HEADER.size)
        if len(header) != HEAD_HEADER.size:
            return None
        step, period, period_time, total_time, label, columns, rows, index = HEAD_HEADER.unpack(header)
        if ((step, period, columns, rows, index) != (kstp, kper, nx, ny, layer + 1)
                or label.strip() != b"HEAD"
                or not math.isclose(period_time, pertim, rel_tol=1e-12)
                or not math.isclose(total_time, totim, rel_tol=1e-12)):
            raise ValueError(f"Head history does not match model at period {kper}, step {kstp}")
        data = stream.read(size)
        if len(data) != size:
            return None
        head[layer] = np.frombuffer(data, dtype="<f8").reshape(ny, nx)
    if (not np.all(np.isfinite(head[model.active]) & (np.abs(head[model.active]) < 1e20))
            or not np.all(head[~model.active] == 1e30)):
        raise ValueError(f"Invalid DarcyWarp head history at period {kper}, step {kstp}")
    # The serialized inactive sentinel is not a physical solver head.
    head[~model.active] = model.initial[~model.active]
    return head


def _store_wave_plane(payload, key, plane, live):
    """Store every live and sentinel value and coalesce only identical tails.

    The fill can differ between soils. Test the bits, including signed zero.
    Preserve a full plane for backends that use the unused slots as scratch.
    """
    payload[key] = plane
    prefix = live + 2
    rows, width = plane.shape
    saved = rows * (width - prefix - 1) * plane.itemsize
    if saved < 65536 or plane.dtype != np.float64:
        return False
    bits = plane.view(np.uint64)
    for start in range(0, rows, 8192):
        tail = bits[start:start + 8192, prefix:]
        if not np.all(tail == tail[:, :1]):
            return False
    payload[key] = np.ascontiguousarray(plane[:, :prefix + 1])
    payload["width_" + key] = np.array([width], dtype=np.int64)
    return True


def _restore_wave_plane(plane, width, live):
    """Expand losslessly, including the original trial capacity on restart."""
    if (width.shape != (1,) or width.dtype != np.int64 or plane.ndim != 2
            or plane.dtype != np.float64 or plane.shape[1] != live + 3
            or width[0] < live + 8 or width[0] <= plane.shape[1]):
        raise ValueError("Invalid packed wave checkpoint")
    result = np.empty((plane.shape[0], int(width[0])), dtype=plane.dtype)
    result[:, :live + 2] = plane[:, :-1]
    result[:, live + 2:] = plane[:, -1:]
    return result


class RunCheckpoint:
    """Store the latest accepted state and offsets into the two output files.

    An interruption between writes leaves the previous checkpoint valid.
    Resuming truncates uncommitted tails before appending new timesteps.
    """

    def __init__(self, *, output, model, physical_id, stream_settings, head_interval):
        """Bind accepted state to all physical inputs and its output schedule.

        :param output: Run directory.
        :param model: Validated imported model.
        :param physical_id: Digest of static fields and the entire forcing timeline.
        :param stream_settings: Ordered stream networks and storage options.
        :param head_interval: Output stride for accepted heads.
        :return: None.
        """
        self.path = output / "darcywarp_checkpoint.npz"
        self.journal = output / "darcywarp_steps.jsonl"
        self.model = model
        self.stream_settings = stream_settings
        self.identity = dict(physical_model_id=physical_id, shape=list(model.shape), head_interval=head_interval)
        self.surface_states = None
        self.head_low = None
        self.prefixes = {}

    def _prefix_digest(self, *, name, stream, end):
        """Extend the in-memory hash of the committed stream bytes.

        :param name: Stream identifier.
        :param stream: Open binary update stream.
        :param end: End of the committed range.
        :return: SHA-256 of this prefix.
        """
        offset, digest = self.prefixes.get(name, (0, sha256()))
        stream.seek(offset)
        update_digest(stream=stream, digest=digest, size=end-offset)
        self.prefixes[name] = (end, digest)
        return digest.hexdigest()

    def encoded_steps(self):
        """Reuse committed JSON lines, validating the prefix before publication."""
        if "journal" not in self.prefixes:
            return
        end, expected = self.prefixes["journal"]
        digest = sha256()
        with self.journal.open("rb") as stream:
            while stream.tell() < end:
                line = stream.readline(end-stream.tell())
                if not line.endswith(b"\n"):
                    raise ValueError("Incomplete committed timestep journal")
                digest.update(line)
                yield line[:-1].decode("utf-8")
        if digest.digest() != expected.digest():
            raise ValueError("Timestep journal changed before report publication")

    def head_history(self, *, path):
        """Hash any tail after the last checkpoint, including uncheckpointed CUDA runs."""
        size = path.stat().st_size
        with path.open("rb") as stream:
            digest = self._prefix_digest(name="head", stream=stream, end=size)
        return dict(bytes=size, sha256=digest)

    def save(self, *, stream, journal, record, head, channel_states, head_low=None):
        """Commit one accepted timestep after both output streams are durable.

        :param stream: Binary head-history stream.
        :param journal: Open JSON-lines step-report stream.
        :param record: JSON-compatible accepted timestep diagnostics.
        :param head: Complete accepted groundwater head and storage input.
        :param head_low: Optional remainder of the current accepted head.
        :param channel_states: Accepted channel states in package order.
        :return: None.
        """
        self.save_batch(stream=stream, journal=journal, records=(record,),
                        head=head, channel_states=channel_states, head_low=head_low)

    def save_batch(self, *, stream, journal, records, head, channel_states, head_low=None):
        """Commit consecutive records together using the last accepted state.

        :param stream: Binary head-history stream flushed through the batch.
        :param journal: Open JSON-lines step-report stream.
        :param records: JSON-compatible step records since the last checkpoint.
        :param head: Complete accepted groundwater head of the last step.
        :param head_low: Optional remainder of the current accepted head.
        :param channel_states: Corresponding accepted channel states.
        :return: None.
        """
        for record in records:
            journal.write((encode_step(record) + "\n").encode("utf-8"))
        for handle in (stream, journal):
            handle.flush()
            os.fsync(handle.fileno())
        metadata = dict(version=2, identity=self.identity, head_end=stream.tell(),
                        journal_end=journal.tell(),
                        channels=[state.network_id if state is not None else None
                                  for state in channel_states])
        metadata["head_sha256"] = self._prefix_digest(name="head", stream=stream, end=metadata["head_end"])
        metadata["journal_sha256"] = self._prefix_digest(name="journal", stream=journal, end=metadata["journal_end"])
        payload = dict(head=head)
        if self.surface_states is not None:
            for kind, states in zip(("uzf", "lak"), self.surface_states, strict=True):
                for index, state in enumerate(states):
                    width = None
                    if kind == "uzf" and hasattr(state, "checkpoint_snapshot"):
                        state, width = state.checkpoint_snapshot()
                    live = int(state.nwav.max()) if kind == "uzf" else None
                    for field in fields(state):
                        key = f"{kind}_{index}_{field.name}"
                        value = getattr(state, field.name)
                        if live is not None and field.name in ("dp", "th", "fl", "sp"):
                            if width is not None:
                                payload[key] = value
                                payload["width_" + key] = np.array([width], dtype=np.int64)
                                metadata["version"] = 3
                            elif _store_wave_plane(payload, key, value, live):
                                metadata["version"] = 3
                        else:
                            payload[key] = value
        if head_low is not None:
            payload["head_low"] = head_low
        for index, state in enumerate(channel_states):
            if state is not None:
                payload[f"upstream_{index}"] = state.upstream
                payload[f"downstream_{index}"] = state.downstream
        metadata["state_sha256"] = {key: sha256(np.ascontiguousarray(value)).hexdigest()
                                    for key, value in payload.items()}
        payload["metadata"] = json.dumps(metadata)
        staging = NamedTemporaryFile(dir=self.path.parent, delete=False)
        temporary = Path(staging.name)
        try:
            with staging:
                np.savez(staging, **payload)
                staging.flush()
                os.fsync(staging.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        if os.name == "posix":
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

    def load(self, *, stream, journal):
        """Load accepted states and position the output streams for continuation.

        :param stream: Existing binary head history opened for update.
        :param journal: Existing JSON-lines step report opened for update.
        :return: Accepted reports, groundwater head, and ordered channel states.
        """
        with np.load(self.path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            if metadata["version"] not in (2, 3) or metadata["identity"] != self.identity:
                raise ValueError("Checkpoint does not match the physical model or output policy; legacy checkpoints lack verifiable identity")
            if set(data.files) - {"metadata"} != set(metadata.get("state_sha256", {})):
                raise ValueError("Incomplete committed checkpoint payload")
            # Read each member once. Repeated indexing of an NpzFile
            # re-reads entire wave planes and repeats their CRC checks.
            payload = {}
            for key in metadata["state_sha256"]:
                value = data[key]
                if sha256(np.ascontiguousarray(value)).hexdigest() != metadata["state_sha256"][key]:
                    raise ValueError("Corrupt committed checkpoint state")
                payload[key] = value
            widths = {key for key in payload if key.startswith("width_")}
            if bool(widths) != (metadata["version"] == 3):
                raise ValueError("Missing or unexpected wave checkpoint widths")
            head = payload["head"]
            low = payload.get("head_low")
            if low is not None and (low.shape != head.shape or low.dtype != np.float64
                                    or not np.isfinite(low).all()
                                    or np.any(np.abs(low) > 0.5 * np.abs(np.spacing(head)))):
                raise ValueError("Invalid checkpoint head remainder")
            self.head_low = low
            if any(p.package_type in ("uzf", "lak") for p in self.model.packages):
                from .physics.uzf6 import Uzf6State
                from .physics.lak6 import Lak6State
                restored = []
                for kind, cls in (("uzf", Uzf6State), ("lak", Lak6State)):
                    count = sum(p.package_type == kind for p in self.model.packages)
                    group = []
                    for index in range(count):
                        values = {}
                        for field in fields(cls):
                            key = f"{kind}_{index}_{field.name}"
                            if key not in payload or not np.all(np.isfinite(payload[key])):
                                raise ValueError(f"Invalid checkpoint state {key}")
                            values[field.name] = payload.pop(key)
                        if kind == "uzf" and widths:
                            live = int(values["nwav"].max())
                            for name in ("dp", "th", "fl", "sp"):
                                key = f"width_uzf_{index}_{name}"
                                if key in widths:
                                    widths.remove(key)
                                    values[name] = _restore_wave_plane(values[name], payload[key], live)
                        group.append(cls(**values))
                    restored.append(tuple(group))
                self.surface_states = tuple(restored)
            if widths:
                raise ValueError("Unknown packed checkpoint field")
            states = tuple(
                None if network is None else ChannelState(
                    upstream=payload[f"upstream_{index}"], downstream=payload[f"downstream_{index}"],
                    network_id=network)
                for index, network in enumerate(metadata["channels"]))
        if list(head.shape) != self.identity["shape"] or not np.all(np.isfinite(head)):
            raise ValueError("Invalid checkpoint head grid")
        if np.any(np.abs(head[self.model.active]) >= 1e20):
            raise ValueError("Invalid active checkpoint head")
        for state, settings in zip(states, self.stream_settings, strict=True):
            network = settings["network"]
            if state is None:
                if settings["storage_weight"] is not None:
                    raise ValueError("Missing checkpoint channel storage")
            elif (settings["storage_weight"] is None or state.network_id != network.fingerprint
                  or state.upstream.size != len(network.reaches)):
                raise ValueError("Checkpoint channel network or state shape differs")
        head_end = metadata["head_end"]
        journal_end = metadata["journal_end"]
        if stream.seek(0, os.SEEK_END) < head_end or journal.seek(0, os.SEEK_END) < journal_end:
            raise ValueError("Checkpoint references missing head or journal data")
        self.prefixes.clear()
        for name, handle, end in (("head", stream, head_end), ("journal", journal, journal_end)):
            if type(end) is not int or end < 0 or self._prefix_digest(name=name, stream=handle, end=end) != metadata[name+"_sha256"]:
                raise ValueError(f"Invalid committed {name} prefix")
        journal.seek(0)
        records = [json.loads(line) for line in journal.read(journal_end).splitlines()]
        if not records:
            raise ValueError("Checkpoint references an empty timestep journal")
        from DARCY_WARP_PACKAGE.mf6_import import _checkpoint_position
        _checkpoint_position(model=self.model, steps=records)
        stream.seek(0)
        total = sum(len(lengths) for _, lengths in self.model.periods)
        for index, record in enumerate(records, start=1):
            if record["converged"] is not True:
                raise ValueError("Unaccepted timestep in checkpoint journal")
            if record["kstp"] == 1:
                period_time = 0.
            period_time += record["dt"]
            if index % self.identity["head_interval"] == 0 or index == total or record.get("recovered_from_heads"):
                stored = read_accepted_head(stream=stream, model=self.model, kstp=record["kstp"],
                                            kper=record["kper"], pertim=period_time, totim=record["totim"])
                if stored is None or (index == len(records) and not np.array_equal(
                        stored[self.model.active], head[self.model.active])):
                    raise ValueError("Checkpoint accepted state differs from committed head history")
        if stream.tell() != head_end:
            raise ValueError("Checkpoint output offsets differ from the committed timeline")
        stream.seek(head_end)
        journal.seek(journal_end)
        stream.truncate()
        journal.truncate()
        return records, head, states
