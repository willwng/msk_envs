""" Kinematics, contact forces, rewards and muscle mechanics for one episode. """
import bolt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from msk_envs.geometry import FWD_IDX, SIDE_IDX, UP_IDX

from .frame_data import FrameData

COMPONENTS = (("X (forward)", FWD_IDX), ("Y (vertical)", UP_IDX), ("Z (lateral)", SIDE_IDX))


def _axes(ax, times, frame_indices, *, bottom=True, compact=False):
    size = 9 if compact else 11
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.yaxis.set_major_locator(MaxNLocator(3 if compact else 5))
    ax.ticklabel_format(useOffset=False)
    if len(times):
        count = min(len(times), 4 if compact else 5)
        indices = np.linspace(0, len(times) - 1, count).round().astype(int)
        labels = []
        for i in indices:
            labels.append(f"{times[i]:.3f}\n({frame_indices[i]})" if frame_indices is not None else str(times[i]))
        ax.set_xticks(times[indices], labels)
        if times[-1] > times[0]:
            ax.set_xlim(times[0], times[-1])
        else:
            ax.set_xlim(times[0] - .05, times[0] + .05)
    ax.tick_params(labelbottom=bottom, labelsize=size)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_weight("bold")


def _lines(ax, times, series, limits=()):
    for value in limits:
        if np.isfinite(value):
            ax.axhline(value, color="red", lw=1, ls="--")
    for name, values in series.items():
        ax.plot(times, values, label=name, marker="." if len(times) == 1 else None,
                color="black" if name == "Total" else None)


def _grid(title, units, rows, cols, *, legends=False, shared=False):
    height = (2.7 if legends else 2.15) * rows + 1.8 + .4 * shared
    fig = Figure(figsize=(17, height))
    fig.suptitle(title, size=20, weight="bold", y=1 - .27 / height)
    fig.supxlabel("Time (s)  (Frame)", size=14, weight="bold", y=.26 / height)
    fig.supylabel(units, size=13, weight="bold", x=.01)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    fig.subplots_adjust(left=.065, right=.85 if legends else .975, bottom=1.05 / height,
                        top=1 - (.85 + .4 * shared) / height, hspace=.43, wspace=.62 if legends else .32)
    return fig, axes


def _pages(pdf, title, units, times, plots, *, indices=None, legends=False, ylim=None):
    if indices is None:
        indices = np.arange(len(times))
    cols, count = (2, 12) if legends else (4, 32)
    for start in range(0, len(plots), count):
        group = plots[start:start + count]
        labels = list(dict.fromkeys(key for _, series, _ in group for key in series if key))
        shared = bool(labels) and not legends
        rows = (len(group) + cols - 1) // cols
        fig, axes = _grid(title, units, rows, min(cols, len(group)), legends=legends, shared=shared)
        handles = {}
        for i, (name, series, limits) in enumerate(group):
            ax = axes[i]
            ax.set_title(name, size=11, weight="bold")
            _lines(ax, times, series, limits)
            if ylim is not None:
                ax.set_ylim(ylim)
            _axes(ax, times, indices, bottom=i + cols >= len(group), compact=True)
            if legends and series:
                ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False, prop={"weight": "bold", "size": 9})
            elif shared:
                for line in ax.lines:
                    key = line.get_label()
                    if key in labels:
                        line.set_color(f"C{labels.index(key)}")
                        handles[key] = line
        for ax in axes[len(group):]:
            ax.remove()
        if shared:
            fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(labels),
                       bbox_to_anchor=(.5, 1 - .57 / fig.get_figheight()), frameon=False, fontsize=11)
        pdf.savefig(fig)


def _kinematics(pdf, frames, times, indices):
    names = [j.name for j in frames[0].joint_angles]
    names.extend(j.name for j in getattr(frames[0], "joint_velocities", []) if j.name not in names)
    pairs = [(n, n[:-2] + "_l") for n in names if n.endswith("_r") and n[:-2] + "_l" in names]
    paired = [name for pair in pairs for name in pair]
    order = [name for name in names if name not in paired]
    if pairs and len(order) % 2:
        order.append(None)
    order.extend(paired)

    for field, title, units in [
        ("joint_angles", "Joint Positions", "m, rad or quaternion components"),
        ("joint_velocities", "Joint Velocities", "m/s or rad/s"),
    ]:
        coordinates = getattr(frames[0], field, [])
        if not coordinates:
            continue
        values = np.array([[j.value for j in getattr(f, field)] for f in frames])
        columns = {j.name: i for i, j in enumerate(coordinates)}
        cols = min(4, len(order))
        rows = (len(order) + cols - 1) // cols
        fig, axes = _grid(f"{title} ({times[0]:.2f}–{times[-1]:.2f} s)", units, rows, cols)
        plots = {}
        for k, ax in enumerate(axes):
            if k >= len(order) or order[k] not in columns:
                ax.remove()
                continue
            name = order[k]
            plots[name] = ax
            i = columns[name]
            ax.set_title(name, size=11, weight="bold")
            _lines(ax, times, {"": values[:, i]}, coordinates[i].limits or ())
            bottom = not any(n in columns for n in order[k + cols::cols])
            _axes(ax, times, indices, bottom=bottom, compact=True)
        for right, left in pairs:
            if right in plots and left in plots:
                lo, hi = zip(plots[right].get_ylim(), plots[left].get_ylim())
                plots[right].set_ylim(min(lo), max(hi))
                plots[left].set_ylim(min(lo), max(hi))
        pdf.savefig(fig)


def _contacts(times, vertical):
    """ Intervals of vertical force above 1% body weight, clipped to the recorded window. """
    active = np.abs(vertical) >= .01
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
    return times[np.minimum(edges, len(times) - 1)]


def _ground_reaction_forces(pdf, frames, times, indices):
    kinetic = frames[0].kinetic_data
    weight = abs(kinetic.total_mass * kinetic.gravity)
    force = np.array([f.kinetic_data.grf for f in frames]) / (weight or 1.0)
    contacts = _contacts(times, force[:, UP_IDX]) if weight else []
    low, high = min(0, force.min()), max(0, force.max())
    margin = max(.05 * (high - low), .01)

    for start in range(0, max(1, len(contacts)), 12):
        group = contacts[start:start + 12]
        rows = (len(group) + 3) // 4
        cols = (len(group) + rows - 1) // rows if rows else 1
        height = 10 + 3 * rows
        fig = Figure(figsize=(17, height))
        fig.suptitle(f"Ground Reaction Forces ({times[0]:.2f}–{times[-1]:.2f} s)", size=20, weight="bold",
                     y=1 - .27 / height)
        fig.supylabel("Force (BW)" if weight else "Force (N)", size=13, weight="bold", x=.01)
        fig.supxlabel("Time (s)  (Frame)", size=14, weight="bold", y=.22 / height)
        grid = fig.add_gridspec(3 + rows, cols, left=.065, right=.975, top=1 - .92 / height, bottom=.95 / height,
                                hspace=.72, wspace=.32)
        for i, (name, component) in enumerate(COMPONENTS):
            ax = fig.add_subplot(grid[i, :])
            ax.set_title(name, weight="bold")
            ax.axhline(0, color="black", lw=.7)
            ax.plot(times, force[:, component], color=f"C{i}", marker="." if len(times) == 1 else None)
            for j, (a, b) in enumerate(group, start + 1):
                ax.axvspan(a, b, color="black", alpha=.06)
                if component == UP_IDX:
                    ax.text((a + b) / 2, .96, str(j), transform=ax.get_xaxis_transform(), ha="center", va="top")
            if component == UP_IDX:
                ax.margins(y=.2)
            _axes(ax, times, indices, bottom=i == 2)

        for k, (a, b) in enumerate(group):
            ax = fig.add_subplot(grid[3 + k // cols, k % cols])
            ax.set_title(f"Contact {start + k + 1} ({1000 * (b - a):.0f} ms observed)", weight="bold", size=11)
            window = slice(max(0, times.searchsorted(a) - 1), times.searchsorted(b) + 2)
            ax.axvspan(a, b, color="black", alpha=.06)
            ax.axhline(0, color="black", lw=.7)
            for i, (_, component) in enumerate(COMPONENTS):
                ax.plot(times[window], force[window, component], color=f"C{i}", marker=".", ms=4)
            ax.set_ylim(low - margin, high + margin)
            _axes(ax, times[window], indices[window], compact=True)
        pdf.savefig(fig)
    return contacts


def _summary(pdf, frames, times, indices, rewards, control_dt, contacts):
    com = np.array([f.kinetic_data.com for f in frames])
    count = 1 + bool(rewards) + 3 * (len(contacts) > 1)
    fig = Figure(figsize=(13, 3.1 * count + 1.1))
    fig.subplots_adjust(left=.10, right=.95, bottom=.78 / fig.get_figheight(),
                        top=1 - .6 / fig.get_figheight(), hspace=.65)
    axes = iter(fig.subplots(count, 1, squeeze=False)[:, 0])
    if rewards:
        steps = np.arange(1, len(rewards) + 1)
        terms = {key: np.array([r[key] for r in rewards]) for key in rewards[0]}
        total = sum(terms.values(), np.zeros(len(steps)))
        series = {k: v for k, v in terms.items() if v.any()}
        series["Total"] = total
        ax = next(axes)
        ax.set_title(f"Rewards (return {total.sum():.4g})", weight="bold")
        ax.set_xlabel("Time (s)  (Control step)" if control_dt else "Control step", weight="bold")
        t = steps * control_dt if control_dt else steps
        _lines(ax, t, series, (0,))
        _axes(ax, t, steps if control_dt else None)
        ax.legend(ncol=min(len(series), 4))

    ax = next(axes)
    ax.set_title("Center of Mass Displacement (m)", weight="bold")
    displacement = {name: com[:, i] - com[0, i] for name, i in COMPONENTS}
    _lines(ax, times, displacement, (0,))
    _axes(ax, times, indices, bottom=len(contacts) <= 1)
    ax.legend()
    if len(contacts) > 1:
        mid = contacts.mean(axis=1)
        metrics = [
            ("Observed contact duration (s)", contacts[:, 1] - contacts[:, 0]),
            ("Time between contact midpoints (s)", np.diff(mid)),
            ("Forward COM travel between midpoints (m)", np.diff(np.interp(mid, times, com[:, FWD_IDX]))),
        ]
        for ax, (name, values) in zip(axes, metrics):
            ax.set_title(name, weight="bold")
            ax.plot(mid[-len(values):], values, "o-")
            mean, std = values.mean(), values.std()
            ax.axhspan(mean - std, mean + std, color="red", alpha=.1)
            ax.axhline(mean, color="red", ls="--", label=f"Mean {mean:.3f}, SD {std:.3f}")
            ax.legend()
            _axes(ax, times, indices, bottom=ax is fig.axes[-1])
    fig.supxlabel("Time (s)  (Frame)", size=13, weight="bold")
    pdf.savefig(fig)


def _signals(names, values, threshold):
    return {name: v for name, v in zip(names, np.asarray(values).T) if np.any(np.abs(v) >= threshold)}


def _joints(pdf, frames, times, indices):
    first = frames[0]
    fields = ("net_moment", "spring", "muscle", "muscle_passive", "actuator", "limit", "damping")
    moments = []
    for i, j in enumerate(first.joint_moments):
        data = [f.joint_moments[i] for f in frames]
        series = {key.replace("_", " ").capitalize(): [getattr(m, key) for m in data] for key in fields}
        moments.append((j.name, {k: v for k, v in series.items() if np.any(v)}, (0,)))
    _pages(pdf, "Joint Moments and Forces", "Moment (N·m) or force (N)", times, moments, indices=indices)

    muscles = [m.name for m in first.muscles]
    for title, key in [("Active", "active_breakdown"), ("Passive", "passive_breakdown")]:
        plots = []
        for i, j in enumerate(first.joint_muscle_breakdown):
            data = [getattr(f.joint_muscle_breakdown[i], key) for f in frames]
            items = list(_signals(muscles, data, 1e-4).items())
            for start in range(0, len(items), 10):
                group = f" ({start + 1}–{min(start + 10, len(items))} of {len(items)})" if len(items) > 10 else ""
                plots.append((j.name + group, dict(items[start:start + 10]), (0,)))
        _pages(pdf, f"{title} Muscle Contributions", "Moment (N·m) or force (N)", times, plots, indices=indices, legends=True)


def _muscles(pdf, frames, times):
    names = [j.name for j in frames[0].joint_angles]
    activity, lengths, forces, multipliers, arms = [], [], [], [], []
    for i, muscle in enumerate(frames[0].muscles):
        data = [f.muscles[i] for f in frames]
        name = muscle.name
        activity.append((name, {"Activation": [m.activation for m in data],
                                "Excitation": [m.excitation for m in data]}, ()))
        if muscle.optimal_fiber_length > 0:
            lengths.append((name, {"": [m.fiber_length / m.optimal_fiber_length for m in data]},
                            (bolt.MIN_NORM_FIBER_LENGTH, bolt.MAX_NORM_FIBER_LENGTH)))
        forces.append((name, {"Actuation": [m.actuation for m in data]}, (muscle.max_isometric_force,)))
        series = {k.capitalize(): [getattr(m, k + "_multiplier") for m in data]
                  for k in ("length", "velocity", "passive", "damping")}
        multipliers.append((name, series, ()))
        arms.append((name, _signals(names, [m.moment_arm for m in data], 1e-3), (0,)))
    _pages(pdf, "Muscle Activations and Excitations", "Activation or excitation", times, activity, ylim=(-.05, 1.05))
    _pages(pdf, "Normalized Muscle Fiber Lengths", "Fiber length / optimal length", times, lengths)
    _pages(pdf, "Muscle Moment Arms", "Moment arm (m)", times, arms, legends=True)
    _pages(pdf, "Muscle Actuation", "Force (N)", times, forces)
    _pages(pdf, "Muscle Force Multipliers", "Multiplier", times, multipliers)

    actuators = []
    for i, actuator in enumerate(frames[0].actuators):
        data = [f.actuators[i] for f in frames]
        actuators.append((actuator.name, {"Activation": [a.activation for a in data],
                                          "Excitation": [a.excitation for a in data]}, ()))
    _pages(pdf, "Actuator Activations and Excitations", "Activation or excitation", times, actuators)


def create_pdf_output(frame_data: list[FrameData], logged_reward_data: list[dict], out_file: str,
                      interval_plots: bool = False, *, control_dt: float | None = None):
    if not frame_data:
        raise ValueError("A report requires at least one recorded frame")
    times = np.array([frame.time for frame in frame_data])
    indices = np.arange(len(times))
    with PdfPages(out_file) as pdf:
        _kinematics(pdf, frame_data, times, indices)
        contacts = _ground_reaction_forces(pdf, frame_data, times, indices)
        _summary(pdf, frame_data, times, indices, logged_reward_data, control_dt, contacts)
        _joints(pdf, frame_data, times, indices)
        if interval_plots and times[-1] - times[0] > 1:
            for start in np.arange(times[0], times[-1], 1.0):
                window = slice(times.searchsorted(start), times.searchsorted(start + 1, side="right"))
                if len(times[window]):
                    _kinematics(pdf, frame_data[window], times[window], indices[window])
                    _joints(pdf, frame_data[window], times[window], indices[window])
        _muscles(pdf, frame_data, times)
