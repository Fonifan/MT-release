import csv
from contextlib import contextmanager
from pathlib import Path


class StepLogger:
    """Process-wide singleton accumulator for per-step diagnostics.

    Every module that wants something on the CSV row calls
    `StepLogger.instance().add(key=value, ...)` or
    `add_per_cause(prefix, values)` to deposit fields into the current step's
    buffer. The episode loop calls `drain()` once per step to retrieve the
    accumulated dict, hands it to HistoryWriter, and the buffer is cleared.

    Single-threaded; no locking. Later writes overwrite earlier ones for the
    same key — use distinct names across modules.

    `muted()` is a context manager that drops all adds. Use it when a module
    is being called for a sub-purpose (lookahead bootstrap, freezing pass,
    etc.) so its in-place logging doesn't overwrite the canonical values
    deposited by the main forward.
    """

    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._buffer = {}
        self._muted = 0

    def add(self, **kwargs):
        if self._muted:
            return
        self._buffer.update(kwargs)

    def add_per_cause(self, prefix, values):
        """Deposit a [K]-shaped tensor/list under `prefix`. HistoryWriter
        auto-detects list values and expands them into prefix_0, prefix_1, ...
        columns."""
        if self._muted:
            return
        if hasattr(values, "detach"):
            values = values.detach()
        if hasattr(values, "tolist"):
            values = values.tolist()
        self._buffer[prefix] = list(values)

    @contextmanager
    def muted(self):
        self._muted += 1
        try:
            yield
        finally:
            self._muted -= 1

    def drain(self):
        out = self._buffer
        self._buffer = {}
        return out

    def reset(self):
        self._buffer = {}
        self._muted = 0


def log_param_norms(module, prefix):
    """Deposit Frobenius norm of each named parameter as
    `param_norm_{prefix}_{name}`."""
    log = StepLogger.instance()
    for name, p in module.named_parameters():
        clean = name.replace(".", "_")
        log.add(**{f"param_norm_{prefix}_{clean}": float(p.data.norm().item())})


def log_grad_norms(module, prefix):
    """Deposit Frobenius norm of each named parameter's grad as
    `grad_norm_{prefix}_{name}`. Call AFTER backward(), BEFORE optimizer.step()."""
    log = StepLogger.instance()
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        clean = name.replace(".", "_")
        log.add(**{f"grad_norm_{prefix}_{clean}": float(p.grad.detach().norm().item())})


def _is_per_cause(value):
    return isinstance(value, (list, tuple))


class HistoryWriter:
    """CSV writer with schema discovered from the first row.

    Per-cause fields (list/tuple values) are expanded into prefix_0..prefix_{k_max-1}
    columns. Scalars become their own column. Subsequent rows that introduce
    new keys are ignored (extrasaction='ignore') — make sure every logger
    fires on the first step so the schema is complete.
    """

    def __init__(self, csv_path, k_max):
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.k_max = k_max
        self._fh = None
        self._writer = None
        self._fieldnames = None
        self._per_cause_keys = None

    def _open_with_schema(self, sample_row):
        per_cause_keys = []
        scalar_keys = []
        for k, v in sample_row.items():
            if _is_per_cause(v):
                per_cause_keys.append(k)
            else:
                scalar_keys.append(k)

        cols = list(scalar_keys)
        for prefix in per_cause_keys:
            for k in range(self.k_max):
                cols.append(f"{prefix}_{k}")

        self._fieldnames = cols
        self._per_cause_keys = set(per_cause_keys)
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(
            self._fh, fieldnames=self._fieldnames, extrasaction="ignore"
        )
        self._writer.writeheader()
        self._fh.flush()

    def write_row(self, row):
        if self._writer is None:
            self._open_with_schema(row)

        out = {}
        for k, v in row.items():
            if k in self._per_cause_keys or _is_per_cause(v):
                vals = v if _is_per_cause(v) else []
                for i in range(self.k_max):
                    out[f"{k}_{i}"] = vals[i] if i < len(vals) else None
            else:
                out[k] = v
        self._writer.writerow(out)
        self._fh.flush()

    def close(self):
        if self._fh is not None:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
