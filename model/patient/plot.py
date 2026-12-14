"""Read a HistoryWriter CSV and render the 7-panel diagnostic figure.

Mirrors cell 6259fe83 of the original notebook. AC fields are real columns
(actor_loss, critic_loss, v, td_error, entropy) — not zero placeholders.

Usage:
    python -m model.patient.plot [--csv runs/patient/run.csv] [--out runs/patient/run.png]
"""
import argparse
import csv
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np



def _to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def _k_cols(fieldnames, prefix):
    cols = []
    for c in fieldnames:
        if not c.startswith(prefix):
            continue
        suffix = c[len(prefix):]
        if suffix.isdigit():
            cols.append(c)
    return sorted(cols, key=lambda c: int(c[len(prefix):]))


def _rolling_mean(series, window):
    arr = np.asarray(series, dtype=float)
    if window <= 1 or arr.size == 0:
        return arr.copy()

    window = min(int(window), arr.size)
    cumsum = np.cumsum(arr, dtype=float)
    result = np.empty_like(arr, dtype=float)

    result[:window] = cumsum[:window] / np.arange(1, window + 1, dtype=float)
    if window < arr.size:
        result[window:] = (cumsum[window:] - cumsum[:-window]) / float(window)

    return result


def _dec_mu_dim_cols(fieldnames):
    cols = []
    ks = set()
    dims = set()
    pattern = re.compile(r"^dec_mu_(\d+)_(\d+)$")
    for c in fieldnames:
        m = pattern.match(c)
        if m:
            k = int(m.group(1))
            d = int(m.group(2))
            ks.add(k)
            dims.add(d)
            cols.append((d, k, c))
    if not cols:
        return None
    ks = sorted(list(ks))
    dims = sorted(list(dims))
    k_idx = {k: i for i, k in enumerate(ks)}
    d_idx = {d: i for i, d in enumerate(dims)}
    return cols, dims, ks, d_idx, k_idx


def load_history(csv_path):
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    if not rows:
        raise RuntimeError(f"no rows in {csv_path}")
    k_cols = _k_cols(fieldnames, "q_z_")
    return rows, k_cols


def _phase_boundary_steps(steps, phase):
    """Step values at every phase transition (phase[i] != phase[i-1]). On a single
    training run this is just acq->ext; on a continuous acq->ext->test plot (branch.py)
    it also marks ext->test and reminder->test."""
    if len(phase) == 0:
        return np.array([], dtype=int)
    changes = np.where(np.diff(phase) != 0)[0] + 1
    return steps[changes]


def render(csv_path, out_path):
    rows, k_cols = load_history(csv_path)

    # Diagnostics plot (Expanded for AC Stats)
    steps = np.array([int(r["t"]) + 1 for r in rows])
    gap = np.array([_to_float(r["gap"]) for r in rows])
    split_gap_ema = np.array(
        [_to_float(r.get("split_gap_ema", "nan")) for r in rows], dtype=float
    )
    q_new = np.array([_to_float(r["q_new"]) for r in rows])
    phase = np.array([int(r["phase"]) for r in rows])
    shocks = np.array([_to_float(r["shock"]) for r in rows], dtype=float)
    p_shock_env = np.array([_to_float(r["p_shock_env"]) for r in rows], dtype=float)
    x_mean_series = np.array([_to_float(r["x_mean"]) for r in rows], dtype=float)
    x_std_series = np.array([_to_float(r.get("x_std", "nan")) for r in rows], dtype=float)
    x_norm_series = np.array([_to_float(r.get("x_norm", "nan")) for r in rows], dtype=float)
    x_mean_env = np.array([_to_float(r["x_mean_env"]) for r in rows], dtype=float)
    # Feature obs (standardized) have per-dim mean ~0, so x_mean collapses every CS onto a
    # flat line; in that regime (|mean| < spread) plot x_norm, which separates the CS.
    is_feature_obs = (
        np.isfinite(x_std_series).any()
        and np.nanmedian(np.abs(x_mean_series)) < np.nanmedian(x_std_series)
    )
    ext_progress = np.array([_to_float(r["ext_progress"]) for r in rows], dtype=float)
    split_steps_np = np.array([int(r["t"]) + 1 for r in rows if r["split_now"] == "True"])
    shock_steps = steps[shocks > 0.5]

    # AC specific arrays
    v_series = np.array([_to_float(r["v"]) for r in rows], dtype=float)
    td_error_series = np.array([_to_float(r["td_error"]) for r in rows], dtype=float)
    entropy_series = np.array([_to_float(r["entropy"]) for r in rows], dtype=float)
    actor_loss_series = np.array([_to_float(r["actor_loss"]) for r in rows], dtype=float)
    critic_loss_series = np.array([_to_float(r["critic_loss"]) for r in rows], dtype=float)

    q_mat = np.array([[_to_float(r[c]) for c in k_cols] for r in rows], dtype=float) if k_cols else None

    avg_split_step_plot = float(split_steps_np.mean()) if split_steps_np.size > 0 else None
    phase_shift_steps = _phase_boundary_steps(steps, phase)

    x_ma_window = 15
    x_mean_ma = _rolling_mean(x_mean_series, x_ma_window)

    freezing_series = np.array([_to_float(r["freezing"]) for r in rows], dtype=float)
    recon_series = np.array([_to_float(r["recon"]) for r in rows], dtype=float)
    kl_series = np.array([_to_float(r["kl"]) for r in rows], dtype=float)
    action_series = np.array([_to_float(r["avoid"]) for r in rows], dtype=float)
    obs_std_series = np.array([_to_float(r.get("obs_std", "nan")) for r in rows], dtype=float)
    cause_obs_std_mat, _ = _per_cause_mat(rows, "dec_obs_std")

    fieldnames = list(rows[0].keys())
    dec_mu_cols = _k_cols(fieldnames, "dec_mu_")
    dec_pshock_cols = _k_cols(fieldnames, "dec_pshock_")
    log_p_x_cols = _k_cols(fieldnames, "log_p_x_")
    log_p_r_cols = _k_cols(fieldnames, "log_p_r_")
    dec_mu_mat = np.array([[_to_float(r[c]) for c in dec_mu_cols] for r in rows], dtype=float) if dec_mu_cols else None
    dec_mu_norm_cols = _k_cols(fieldnames, "dec_mu_norm_")
    dec_mu_norm_mat = np.array([[_to_float(r[c]) for c in dec_mu_norm_cols] for r in rows], dtype=float) if dec_mu_norm_cols else None
    dec_pshock_mat = np.array([[_to_float(r[c]) for c in dec_pshock_cols] for r in rows], dtype=float) if dec_pshock_cols else None
    log_p_x_mat = np.array([[_to_float(r[c]) for c in log_p_x_cols] for r in rows], dtype=float) if log_p_x_cols else None
    log_p_r_mat = np.array([[_to_float(r[c]) for c in log_p_r_cols] for r in rows], dtype=float) if log_p_r_cols else None
    # Pre-US predictive belief (drives both action and freezing), overlaid on q_post.
    bpred_cols = _k_cols(fieldnames, "b_pred_")
    bpred_mat = np.array([[_to_float(r[c]) for c in bpred_cols] for r in rows], dtype=float) if bpred_cols else None

    # For feature obs the per-cause decoded mean is ~0 (standardized), so plot the decoded
    # L2-norm instead, which separates the causes' reconstructions. Gaussian obs keep mu_mean.
    if is_feature_obs and dec_mu_norm_mat is not None:
        dec_mu_plot = dec_mu_norm_mat
        mu_label = "mu_norm"
        mu_ylabel = "dec mu L2-norm"
    else:
        dec_mu_plot = dec_mu_mat
        mu_label = "mu_mean"
        mu_ylabel = "dec mu_mean"

    fig, axes = plt.subplots(12, 1, figsize=(14, 31), sharex=True)

    # Panel 0: Gap
    axes[0].plot(steps, gap, color="tab:blue", alpha=0.55, label="raw Eq. 10 gap")
    if np.isfinite(split_gap_ema).any():
        axes[0].plot(steps, split_gap_ema, color="tab:purple", linewidth=1.8,
                     label="accumulated split-gap EMA")
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1,
                    label="raw + accumulated threshold")
    axes[0].set_ylabel("gap")
    axes[0].set_title("Sanity Run & AC Diagnostics")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.2)

    # Panel 1: Actions (avoid / approach)
    axes[1].scatter(steps, action_series, color="tab:orange", s=10, alpha=0.5, zorder=5)
    action_ma_window = 15
    action_ma = _rolling_mean(action_series, action_ma_window)
    axes[1].plot(steps, action_ma, color="tab:red", linewidth=2.0, label=f"avoid rate ({action_ma_window}-step avg)")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].set_ylabel("action")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["approach", "avoid"])
    axes[1].grid(alpha=0.2)

    # Panel 2: Observations (x). For feature obs, x_mean is ~0 for every CS
    # (standardization), so plot x_norm instead — it actually separates the CS.
    if is_feature_obs:
        x_norm_ma = _rolling_mean(x_norm_series, x_ma_window)
        axes[2].plot(steps, x_norm_series, color="tab:gray", alpha=0.4, linewidth=1.0, label="x L2-norm sampled")
        axes[2].plot(steps, x_norm_ma, color="tab:brown", linewidth=2.0, label=f"x L2-norm moving avg ({x_ma_window})")
        axes[2].set_ylabel("x L2-norm")
        ax2_env = axes[2].twinx()
        finite_x_env = np.isfinite(x_mean_env)
        if finite_x_env.any():
            ax2_env.plot(steps[finite_x_env], x_mean_env[finite_x_env], color="black", linestyle="--", linewidth=1.6, label="CS code (x_mean_env)")
        ax2_env.set_ylabel("CS code")
        ax2_env.legend(loc="upper right", fontsize=8)
    else:
        axes[2].plot(steps, x_mean_series, color="tab:gray", alpha=0.4, linewidth=1.0, label="x_mean sampled")
        axes[2].plot(steps, x_mean_ma, color="tab:brown", linewidth=2.0, label=f"x_mean moving avg ({x_ma_window})")
        finite_x_env = np.isfinite(x_mean_env)
        if finite_x_env.any():
            axes[2].plot(steps[finite_x_env], x_mean_env[finite_x_env], color="black", linestyle="--", linewidth=1.6, label="x_mean_env")
        axes[2].set_ylabel("x")
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.2)

    # Panel 3: post-US q_z (solid) versus pre-US b_pred (dashed).
    k_colors = {}
    if q_mat is not None:
        for k in range(q_mat.shape[1]):
            (line,) = axes[3].plot(steps, q_mat[:, k], linewidth=1.2, alpha=0.85, label=f"q_z[{k}] (update)")
            k_colors[k] = line.get_color()
    if bpred_mat is not None:
        for k in range(bpred_mat.shape[1]):
            axes[3].plot(steps, bpred_mat[:, k], linewidth=1.2, alpha=0.7, linestyle="--",
                         color=k_colors.get(k), label=f"b_pred[{k}] (pre-US)")
    axes[3].set_ylabel("belief (update / predict)")
    axes[3].set_ylim(-0.02, 1.02)
    axes[3].legend(loc="upper right", ncol=2, fontsize=7)
    axes[3].grid(alpha=0.2)

    # Panel 4: Freezing = E_b_pred[p(shock | cause)] (raw, uncalibrated).
    axes[4].plot(steps, freezing_series, color="tab:pink", linewidth=1.5,
                 label="Freezing (anticipatory CR = E[shock])")
    axes[4].set_ylabel("freezing")
    axes[4].set_ylim(-0.02, 1.02)
    axes[4].legend(loc="best", fontsize=7)
    axes[4].grid(alpha=0.2)

    # Panel 5: ELBO breakdown (recon + KL)
    axes[5].plot(steps, recon_series, color="tab:blue", linewidth=1.2, label="Recon (log-lik)")
    ax5_twin = axes[5].twinx()
    ax5_twin.plot(steps, kl_series, color="tab:red", linewidth=1.2, label="KL")
    axes[5].set_ylabel("Recon")
    ax5_twin.set_ylabel("KL")
    lines_5a, labels_5a = axes[5].get_legend_handles_labels()
    lines_5b, labels_5b = ax5_twin.get_legend_handles_labels()
    axes[5].legend(lines_5a + lines_5b, labels_5a + labels_5b, loc="best")
    axes[5].grid(alpha=0.2)

    # Panel 6: log_p_x per cause — obs channel log-likelihood
    if log_p_x_mat is not None:
        for k in range(log_p_x_mat.shape[1]):
            axes[6].plot(steps, log_p_x_mat[:, k], linewidth=1.0, alpha=0.85, label=f"log_p_x[{k}]")
    axes[6].set_ylabel("log p(x | z=k)")
    axes[6].legend(loc="best", ncol=2, fontsize=7)
    axes[6].grid(alpha=0.2)

    # Panel 7: log_p_r per cause — reward channel log-likelihood
    if log_p_r_mat is not None:
        for k in range(log_p_r_mat.shape[1]):
            axes[7].plot(steps, log_p_r_mat[:, k], linewidth=1.0, alpha=0.85, label=f"log_p_r[{k}]")
    axes[7].set_ylabel("log p(r | z=k)")
    axes[7].legend(loc="best", ncol=2, fontsize=7)
    axes[7].grid(alpha=0.2)

    # Panel 8: Decoder predictions — per-cause x_mean + obs_std
    if dec_mu_plot is not None:
        for k in range(dec_mu_plot.shape[1]):
            axes[8].plot(steps, dec_mu_plot[:, k], linewidth=1.0, alpha=0.8, label=f"{mu_label}[{k}]")
    axes[8].set_ylabel(mu_ylabel)
    axes[8].grid(alpha=0.2)
    if np.isfinite(obs_std_series).any() or cause_obs_std_mat is not None:
        ax8_twin = axes[8].twinx()
        if cause_obs_std_mat is None:
            ax8_twin.plot(steps, obs_std_series, color="black", linewidth=1.5, linestyle="-", label="obs_std")
        else:
            for k in range(cause_obs_std_mat.shape[1]):
                ax8_twin.plot(steps, cause_obs_std_mat[:, k], linewidth=1.0,
                              linestyle="--", label=f"obs_std[{k}]")
        ax8_twin.set_ylabel("obs_std")
        lines_8a, labels_8a = axes[8].get_legend_handles_labels()
        lines_8b, labels_8b = ax8_twin.get_legend_handles_labels()
        axes[8].legend(lines_8a + lines_8b, labels_8a + labels_8b, loc="best", ncol=3, fontsize=7)
    else:
        axes[8].legend(loc="best", ncol=2, fontsize=7)

    # Panel 9: Decoder predictions — per-cause p_shock
    if dec_pshock_mat is not None:
        for k in range(dec_pshock_mat.shape[1]):
            axes[9].plot(steps, dec_pshock_mat[:, k], linewidth=1.0, alpha=0.6, linestyle="--", label=f"p_shock[{k}]")
        axes[9].set_ylabel("dec p_shock")
        axes[9].set_ylim(-0.05, 1.05)
        axes[9].legend(loc="best", ncol=2, fontsize=7)
        axes[9].grid(alpha=0.2)

    # Panel 10: AC Critic Value and TD Error
    axes[10].plot(steps, v_series, color="tab:orange", linewidth=1.5, label="Critic Value (V)")
    axes[10].plot(steps, td_error_series, color="tab:cyan", alpha=0.7, linewidth=1.0, label="TD Error")
    axes[10].axhline(0.0, color="black", linestyle=":", linewidth=1)
    axes[10].set_ylabel("Value / TD")
    axes[10].legend(loc="best")
    axes[10].grid(alpha=0.2)

    # Panel 11: AC Losses
    axes[11].plot(steps, actor_loss_series, color="tab:red", alpha=0.6, label="Actor Loss")
    axes[11].plot(steps, critic_loss_series, color="tab:brown", alpha=0.6, label="Critic Loss")
    axes[11].set_ylabel("AC Losses")
    axes[11].set_xlabel("step")
    axes[11].legend(loc="best")
    axes[11].grid(alpha=0.2)

    # Apply global annotations (Phase shifts, splits, shock dots) to all base panels
    for ax in axes:
        if split_steps_np.size > 0:
            ax.scatter(split_steps_np, np.interp(split_steps_np, steps, gap) if ax == axes[0] else np.zeros_like(split_steps_np), color="red", s=30, alpha=0.5, zorder=5)
        if avg_split_step_plot is not None:
            ax.axvline(avg_split_step_plot, color="red", linestyle=":", linewidth=2)
        for ps in phase_shift_steps:
            ax.axvline(ps, color="tab:orange", linestyle="-.", linewidth=1.5)

    # Draw shock events as dots on the x-axis for specific panels
    # (gap, action, posterior, freezing, dec_pshock, AC critic)
    for idx in (0, 1, 3, 4, 9, 10):
        if shock_steps.size > 0:
            axes[idx].scatter(
                shock_steps,
                np.zeros_like(shock_steps, dtype=float),
                transform=axes[idx].get_xaxis_transform(),
                marker="o",
                s=14,
                color="tab:red",
                alpha=0.75,
                zorder=6,
                clip_on=False,
            )
            _set_step_ticks(axes, steps)
            plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# --- Extra grouped figures -------------------------------------------------------
# render_extra(csv_path, png_path) produces six grouped diagnostic figures alongside the
# main 12-panel render() output, each focusing on one slice of the StepLogger columns.


def _scalar(rows, name):
    return np.array([_to_float(r.get(name, "nan")) for r in rows], dtype=float)


def _per_cause_mat(rows, prefix):
    fieldnames = list(rows[0].keys())
    cols = _k_cols(fieldnames, prefix + "_")
    if not cols:
        return None, []
    mat = np.array([[_to_float(r[c]) for c in cols] for r in rows], dtype=float)
    return mat, cols


def _norm_cols_by_module(fieldnames, kind, module_prefix):
    full = f"{kind}_norm_{module_prefix}_"
    return sorted(c for c in fieldnames if c.startswith(full))


class _Overlays:
    """Shared overlay state — phase shift, split events, shock markers."""

    def __init__(self, rows, steps):
        phase = np.array([int(r["phase"]) for r in rows])
        shocks = np.array([_to_float(r["shock"]) for r in rows], dtype=float)
        self.phase_shift_steps = _phase_boundary_steps(steps, phase)
        self.split_steps = np.array(
            [int(r["t"]) + 1 for r in rows if r.get("split_now") == "True"]
        )
        self.shock_steps = steps[shocks > 0.5]

    def annotate(self, axes, shock_panel_idxs=()):
        for ax in axes:
            for ps in self.phase_shift_steps:
                ax.axvline(ps, color="tab:orange", linestyle="-.", linewidth=1.2)
            for s in self.split_steps:
                ax.axvline(s, color="red", linestyle=":", linewidth=0.6, alpha=0.4)
        for idx in shock_panel_idxs:
            if self.shock_steps.size > 0 and idx < len(axes):
                axes[idx].scatter(
                    self.shock_steps,
                    np.zeros_like(self.shock_steps, dtype=float),
                    transform=axes[idx].get_xaxis_transform(),
                    marker="o",
                    s=10,
                    color="tab:red",
                    alpha=0.6,
                    zorder=6,
                    clip_on=False,
                )


def _plot_per_cause(ax, steps, mat, label_prefix, ylabel):
    if mat is None:
        ax.set_ylabel(f"{ylabel} (missing)")
        ax.grid(alpha=0.2)
        return
    for k in range(mat.shape[1]):
        ax.plot(steps, mat[:, k], linewidth=1.0, alpha=0.85, label=f"{label_prefix}[{k}]")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", ncol=2, fontsize=7)
    ax.grid(alpha=0.2)


def _set_step_ticks(axes, steps, max_ticks=10):
    """Set readable step tick marks on x-axis for a list/array of axes.

    Chooses up to `max_ticks` evenly spaced step values from `steps` and
    applies them as major xticks on each axis in `axes`.
    """
    if steps is None or len(steps) == 0:
        return
    try:
        flat = list(axes) if not hasattr(axes, 'flat') else list(axes.flat)
    except Exception:
        flat = list(axes)
    n = min(int(max_ticks), len(steps))
    if n <= 0:
        return
    idxs = np.linspace(0, len(steps) - 1, n, dtype=int)
    ticks = np.asarray(steps)[idxs].astype(float)

    def _fmt(x, pos):
        try:
            return str(int(x))
        except Exception:
            return ""

    for ax in flat:
        try:
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(_fmt))
            ax.tick_params(axis="x", which="major", labelrotation=0)
        except Exception:
            # Ignore axes that cannot accept x-axis formatting (rare)
            pass


def _render_inference(rows, steps, ov, out_path):
    fig, axes = plt.subplots(6, 1, figsize=(14, 18), sharex=True)

    logits_mat, _ = _per_cause_mat(rows, "posterior_logits")
    _plot_per_cause(axes[0], steps, logits_mat, "logit", "posterior logits")
    axes[0].set_title("Inference internals")

    for name, color in [
        ("enc_x_norm", "tab:blue"),
        ("enc_s_norm", "tab:orange"),
    ]:
        s = _scalar(rows, name)
        axes[1].plot(steps, s, color=color, linewidth=1.1, label=name)
    axes[1].set_ylabel("encoder input norms")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.2)

    for name, color in [
        ("enc_seq_out_norm", "tab:purple"),
        ("enc_h_norm", "tab:brown"),
    ]:
        s = _scalar(rows, name)
        axes[2].plot(steps, s, color=color, linewidth=1.2, label=name)
    axes[2].set_ylabel("encoder output norms")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(alpha=0.2)

    for name, color in [
        ("enc_lstm_h_norm", "tab:cyan"),
        ("enc_lstm_c_norm", "tab:olive"),
    ]:
        s = _scalar(rows, name)
        axes[3].plot(steps, s, color=color, linewidth=1.2, label=name)
    axes[3].set_ylabel("LSTM state norms")
    axes[3].legend(loc="best", fontsize=8)
    axes[3].grid(alpha=0.2)

    counts_mat, _ = _per_cause_mat(rows, "counts")
    _plot_per_cause(axes[4], steps, counts_mat, "N", "soft counts N_k")

    counts_total = _scalar(rows, "counts_total")
    n_active = _scalar(rows, "n_active")
    axes[5].plot(steps, counts_total, color="tab:blue", linewidth=1.4, label="counts_total")
    ax5_t = axes[5].twinx()
    ax5_t.plot(steps, n_active, color="tab:red", linewidth=1.4, label="n_active")
    ax5_t.set_ylabel("n_active")
    axes[5].set_ylabel("counts_total")
    lines_a, labels_a = axes[5].get_legend_handles_labels()
    lines_b, labels_b = ax5_t.get_legend_handles_labels()
    axes[5].legend(lines_a + lines_b, labels_a + labels_b, loc="best", fontsize=8)
    axes[5].grid(alpha=0.2)
    axes[5].set_xlabel("step")

    ov.annotate(axes, shock_panel_idxs=(0, 4))
    _set_step_ticks(axes, steps)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _render_loss(rows, steps, ov, out_path):
    fig, axes = plt.subplots(7, 1, figsize=(14, 20), sharex=True)

    for name, color in [
        ("recon", "tab:blue"),
        ("kl", "tab:red"),
        ("beta_kl", "tab:orange"),
    ]:
        axes[0].plot(steps, _scalar(rows, name), color=color, linewidth=1.2, label=name)
    axes[0].set_ylabel("ELBO terms")
    axes[0].set_title("Loss decomposition")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.2)

    for name, color in [
        ("elbo", "tab:green"),
        ("loss", "tab:red"),
        ("split_pen", "tab:purple"),
    ]:
        axes[1].plot(steps, _scalar(rows, name), color=color, linewidth=1.2, label=name)
    axes[1].set_ylabel("loss components")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.2)

    inactive = _scalar(rows, "inactive_mass")
    axes[2].plot(steps, inactive, color="tab:gray", linewidth=1.3, label="inactive_mass (Σ q_z[k inactive])")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_ylabel("inactive q_z mass")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(alpha=0.2)

    log_p_x_mat, _ = _per_cause_mat(rows, "log_p_x")
    _plot_per_cause(axes[3], steps, log_p_x_mat, "log_p_x", "log p(x | z=k)")

    log_p_r_mat, _ = _per_cause_mat(rows, "log_p_r")
    _plot_per_cause(axes[4], steps, log_p_r_mat, "log_p_r", "log p(r | z=k)  scaled")

    log_p_r_u_mat, _ = _per_cause_mat(rows, "log_p_r_unscaled")
    _plot_per_cause(axes[5], steps, log_p_r_u_mat, "log_p_r_u", "log p(r | z=k)  unscaled")

    log_p_joint_mat, _ = _per_cause_mat(rows, "log_p_joint")
    _plot_per_cause(axes[6], steps, log_p_joint_mat, "log_p_joint", "log p(x, r | z=k)")
    axes[6].set_xlabel("step")

    ov.annotate(axes, shock_panel_idxs=(2, 3, 4, 6))
    _set_step_ticks(axes, steps)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _render_split(rows, steps, ov, out_path):
    fig, axes = plt.subplots(5, 1, figsize=(14, 15), sharex=True)

    for name, color, ls in [
        ("new_score", "tab:red", "-"),
        ("best_active", "tab:blue", "-"),
    ]:
        axes[0].plot(steps, _scalar(rows, name), color=color, linewidth=1.2, linestyle=ls, label=name)
    axes[0].set_ylabel("scores")
    axes[0].set_title("Split criterion (spawn when raw and accumulated gaps > 0)")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.2)

    gap = _scalar(rows, "gap")
    gap_ema = _scalar(rows, "split_gap_ema")
    axes[1].plot(steps, gap, color="tab:blue", alpha=0.55, linewidth=1.2,
                 label="raw Eq. 10 gap")
    if np.isfinite(gap_ema).any():
        axes[1].plot(steps, gap_ema, color="tab:purple", linewidth=1.8,
                     label="split-gap EMA")
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1,
                    label="raw + accumulated threshold")
    axes[1].set_ylabel("gap")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.2)

    q_new = _scalar(rows, "q_new")
    n_active = _scalar(rows, "n_active")
    axes[2].plot(steps, q_new, color="tab:orange", linewidth=1.3, label="q_new = q_z[new_idx]")
    axes[2].set_ylim(-0.02, 1.02)
    ax2_t = axes[2].twinx()
    ax2_t.plot(steps, n_active, color="tab:red", linewidth=1.3, label="n_active")
    ax2_t.set_ylabel("n_active")
    axes[2].set_ylabel("q_new")
    lines_a, labels_a = axes[2].get_legend_handles_labels()
    lines_b, labels_b = ax2_t.get_legend_handles_labels()
    axes[2].legend(lines_a + lines_b, labels_a + labels_b, loc="best", fontsize=8)
    axes[2].grid(alpha=0.2)

    p_z_mat, _ = _per_cause_mat(rows, "p_z")
    _plot_per_cause(axes[3], steps, p_z_mat, "p_z", "prior p_z[k]")

    log_prior_mat, _ = _per_cause_mat(rows, "log_prior")
    _plot_per_cause(axes[4], steps, log_prior_mat, "log_prior", "log p(z=k)")
    axes[4].set_xlabel("step")

    ov.annotate(axes, shock_panel_idxs=(1, 2))
    _set_step_ticks(axes, steps)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _render_decoders(rows, steps, ov, out_path):
    fig, axes = plt.subplots(7, 1, figsize=(14, 20), sharex=True)

    for i, (prefix, label) in enumerate([
        ("dec_mu", "dec mu mean"),
        ("dec_mu_std", "dec mu std"),
        ("dec_mu_norm", "dec mu norm"),
    ]):
        mat, _ = _per_cause_mat(rows, prefix)
        _plot_per_cause(axes[i], steps, mat, prefix, label)
    axes[0].set_title("Decoder internals")

    mu_min_mat, _ = _per_cause_mat(rows, "dec_mu_min")
    mu_max_mat, _ = _per_cause_mat(rows, "dec_mu_max")
    if mu_min_mat is not None:
        for k in range(mu_min_mat.shape[1]):
            axes[3].plot(steps, mu_min_mat[:, k], linewidth=1.0, alpha=0.6, linestyle="--", label=f"min[{k}]")
    if mu_max_mat is not None:
        for k in range(mu_max_mat.shape[1]):
            axes[3].plot(steps, mu_max_mat[:, k], linewidth=1.0, alpha=0.6, linestyle="-", label=f"max[{k}]")
    axes[3].set_ylabel("dec mu min / max")
    axes[3].legend(loc="best", ncol=2, fontsize=7)
    axes[3].grid(alpha=0.2)

    ax4_t = axes[4].twinx()
    cause_log_std, _ = _per_cause_mat(rows, "dec_log_std")
    cause_obs_std, _ = _per_cause_mat(rows, "dec_obs_std")
    if cause_log_std is None:
        log_std = _scalar(rows, "log_std")
        obs_std = _scalar(rows, "obs_std")
        axes[4].plot(steps, log_std, color="tab:blue", linewidth=1.3, label="log_std")
        ax4_t.plot(steps, obs_std, color="tab:red", linewidth=1.3, label="obs_std")
    else:
        for k in range(cause_log_std.shape[1]):
            axes[4].plot(steps, cause_log_std[:, k], linewidth=1.0,
                          label=f"log_std[{k}]")
            ax4_t.plot(steps, cause_obs_std[:, k], linewidth=1.0,
                       linestyle="--", label=f"obs_std[{k}]")
    ax4_t.set_ylabel("obs_std")
    axes[4].set_ylabel("log_std")
    lines_a, labels_a = axes[4].get_legend_handles_labels()
    lines_b, labels_b = ax4_t.get_legend_handles_labels()
    axes[4].legend(lines_a + lines_b, labels_a + labels_b, loc="best", fontsize=8)
    axes[4].grid(alpha=0.2)

    shock_logit_mat, _ = _per_cause_mat(rows, "shock_logit")
    _plot_per_cause(axes[5], steps, shock_logit_mat, "shock_logit", "shock logits")

    dec_pshock_mat, _ = _per_cause_mat(rows, "dec_pshock")
    _plot_per_cause(axes[6], steps, dec_pshock_mat, "dec_pshock", "p(shock | z)")
    axes[6].set_ylim(-0.05, 1.05)
    axes[6].set_xlabel("step")

    ov.annotate(axes, shock_panel_idxs=(6,))
    _set_step_ticks(axes, steps)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _render_ac(rows, steps, ov, out_path):
    fig, axes = plt.subplots(7, 1, figsize=(14, 20), sharex=True)

    for name, color in [
        ("v", "tab:orange"),
        ("next_v", "tab:green"),
        ("target_v", "tab:red"),
    ]:
        axes[0].plot(steps, _scalar(rows, name), color=color, linewidth=1.2, label=name)
    axes[0].set_ylabel("critic values")
    axes[0].set_title("Actor-Critic deep dive")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.2)

    axes[1].plot(steps, _scalar(rows, "td_error"), color="tab:cyan", linewidth=1.2, label="td_error")
    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=1)
    axes[1].set_ylabel("td_error")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.2)

    axes[2].plot(steps, _scalar(rows, "actor_loss"), color="tab:red", linewidth=1.2, label="actor_loss")
    ax2_t = axes[2].twinx()
    ax2_t.plot(steps, _scalar(rows, "critic_loss"), color="tab:brown", linewidth=1.2, label="critic_loss")
    ax2_t.set_ylabel("critic_loss")
    axes[2].set_ylabel("actor_loss")
    lines_a, labels_a = axes[2].get_legend_handles_labels()
    lines_b, labels_b = ax2_t.get_legend_handles_labels()
    axes[2].legend(lines_a + lines_b, labels_a + labels_b, loc="best", fontsize=8)
    axes[2].grid(alpha=0.2)

    axes[3].plot(steps, _scalar(rows, "entropy"), color="tab:purple", linewidth=1.2, label="entropy")
    ax3_t = axes[3].twinx()
    ax3_t.plot(steps, _scalar(rows, "log_prob_taken"), color="tab:olive", linewidth=1.2, label="log_prob_taken")
    ax3_t.set_ylabel("log_prob_taken")
    axes[3].set_ylabel("entropy")
    lines_a, labels_a = axes[3].get_legend_handles_labels()
    lines_b, labels_b = ax3_t.get_legend_handles_labels()
    axes[3].legend(lines_a + lines_b, labels_a + labels_b, loc="best", fontsize=8)
    axes[3].grid(alpha=0.2)

    for name, color in [
        ("actor_logit_approach", "tab:blue"),
        ("actor_logit_avoid", "tab:orange"),
    ]:
        axes[4].plot(steps, _scalar(rows, name), color=color, linewidth=1.2, label=name)
    axes[4].set_ylabel("actor logits")
    axes[4].legend(loc="best", fontsize=8)
    axes[4].grid(alpha=0.2)

    for name, color in [
        ("action_prob_approach", "tab:blue"),
        ("action_prob_avoid", "tab:orange"),
    ]:
        axes[5].plot(steps, _scalar(rows, name), color=color, linewidth=1.2, label=name)
    axes[5].set_ylim(-0.02, 1.02)
    axes[5].set_ylabel("action probs")
    axes[5].legend(loc="best", fontsize=8)
    axes[5].grid(alpha=0.2)

    axes[6].plot(steps, _scalar(rows, "reward_raw"), color="tab:gray", linewidth=1.2, label="reward_raw")
    axes[6].set_ylabel("reward_raw")
    axes[6].legend(loc="best", fontsize=8)
    axes[6].grid(alpha=0.2)
    axes[6].set_xlabel("step")

    ov.annotate(axes, shock_panel_idxs=(1, 6))
    _set_step_ticks(axes, steps)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


_NORM_MODULES = [
    ("encoder", "Encoder"),
    ("posterior", "Posterior"),
    ("dec_obs", "ObsDecoder"),
    ("dec_rew", "RewardDecoder"),
    ("actor", "Actor"),
    ("critic", "Critic"),
]


def _render_norms(rows, steps, ov, out_path):
    fieldnames = list(rows[0].keys())
    n_modules = len(_NORM_MODULES)
    fig, axes = plt.subplots(n_modules, 2, figsize=(18, 3 * n_modules), sharex=True)

    for row_idx, (prefix, title) in enumerate(_NORM_MODULES):
        for col_idx, kind in enumerate(("grad", "param")):
            ax = axes[row_idx, col_idx] if n_modules > 1 else axes[col_idx]
            cols = _norm_cols_by_module(fieldnames, kind, prefix)
            if not cols:
                ax.set_ylabel(f"{title} {kind} (missing)")
                ax.grid(alpha=0.2)
                continue
            for c in cols:
                series = np.array([_to_float(r.get(c, "nan")) for r in rows], dtype=float)
                # Strip the redundant "<kind>_norm_<prefix>_" prefix for the legend.
                short = c[len(f"{kind}_norm_{prefix}_"):]
                ax.plot(steps, series, linewidth=1.0, alpha=0.85, label=short)
            ax.set_ylabel(f"{title} {kind} norm")
            ax.set_yscale("log")
            ax.legend(loc="best", ncol=2, fontsize=6)
            ax.grid(alpha=0.2, which="both")

    if n_modules > 1:
        axes[-1, 0].set_xlabel("step")
        axes[-1, 1].set_xlabel("step")
        flat_axes = list(axes.flat)
    else:
        flat_axes = list(axes)
    ov.annotate(flat_axes)
    _set_step_ticks(flat_axes, steps)

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def render_extra(csv_path, png_path):
    """Produce six grouped diagnostic figures next to the main figure.

    `<base>_inference.png`, `_loss.png`, `_split.png`, `_decoders.png`,
    `_ac.png`, `_norms.png`, where `<base>` is `png_path` stripped of `.png`.
    """
    rows, _ = load_history(csv_path)
    steps = np.array([int(r["t"]) + 1 for r in rows])
    ov = _Overlays(rows, steps)
    base = png_path.removesuffix(".png")

    _render_inference(rows, steps, ov, f"{base}_inference.png")
    _render_loss(rows, steps, ov, f"{base}_loss.png")
    _render_split(rows, steps, ov, f"{base}_split.png")
    _render_decoders(rows, steps, ov, f"{base}_decoders.png")
    _render_ac(rows, steps, ov, f"{base}_ac.png")
    _render_norms(rows, steps, ov, f"{base}_norms.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="runs/patient/run.csv",
                    help="Single CSV or base path (without _eN.csv) to render all epochs")
    ap.add_argument("--out", default=None,
                    help="Output path (auto-derived from csv if omitted)")
    ap.add_argument("--extra", action="store_true",
                    help="Also produce the grouped diagnostic figures (_inference, _loss, ...)")
    args = ap.parse_args()

    import glob

    csv_base = args.csv.removesuffix(".csv")
    epoch_csvs = sorted(glob.glob(f"{csv_base}_e*.csv"))

    if epoch_csvs:
        for csv_path in epoch_csvs:
            out_path = csv_path.removesuffix(".csv") + ".png"
            render(csv_path, out_path)
            print(f"wrote {out_path}")
            if args.extra:
                render_extra(csv_path, out_path)
                print(f"wrote {out_path.removesuffix('.png')}_*.png")
    else:
        out_path = args.out or csv_base + ".png"
        render(args.csv, out_path)
        print(f"wrote {out_path}")
        if args.extra:
            render_extra(args.csv, out_path)
            print(f"wrote {out_path.removesuffix('.png')}_*.png")


if __name__ == "__main__":
    main()
