"""Typed command-line overrides for PatientEnvConfig."""

import dataclasses

from .config import PatientEnvConfig


# These fields are controlled by dedicated train.py options or by the runner's protocol.
CONFIG_OVERRIDE_EXCLUDED = {
    "seed",
    "calm_steps",
    "extinction_schedule",
    "acquisition_steps",
    "p_shock_acq",
    "p_shock_reacq",
    "reacq_steps",
    "reacq_delay_steps",
    "actor_state_mode",
    "actor_credit_mode",
    "extinction_steps",
    "x_mean_acq",
    "x_mean_ext",
    "x_noise_std",
    "p_shock_ext",
    "p_shock_calm",
    "reminder_steps",
    "p_shock_reminder",
    "short_delay_steps",
    "sr_delay_steps",
}


def config_field_types():
    return {field.name: field.type for field in dataclasses.fields(PatientEnvConfig)}


def validate_override_names(names):
    fields = config_field_types()
    for name in names:
        if name not in fields:
            choices = ", ".join(sorted(fields))
            raise ValueError(
                f"unknown PatientEnvConfig field {name!r}; choose from: {choices}"
            )
        if name in CONFIG_OVERRIDE_EXCLUDED:
            raise ValueError(
                f"{name!r} has a dedicated training option and cannot be set with --set"
            )


def _parse_bool(value):
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"expected a boolean, got {value!r}")


def parse_config_overrides(items):
    """Parse repeatable FIELD=VALUE overrides against PatientEnvConfig's declared types."""
    field_types = config_field_types()
    overrides = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"config override must be FIELD=VALUE, got {item!r}")
        name, raw_value = item.split("=", 1)
        name = name.strip()
        raw_value = raw_value.strip()
        validate_override_names([name])
        if name in overrides:
            raise ValueError(f"duplicate config override for {name!r}")

        value_type = field_types[name]
        try:
            value = _parse_bool(raw_value) if value_type is bool else value_type(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid value for {name!r}: expected {value_type.__name__}, "
                f"got {raw_value!r}"
            ) from exc
        overrides[name] = value
    return overrides


def cli_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
