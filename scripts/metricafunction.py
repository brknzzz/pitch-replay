import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.signal import savgol_filter


def plot_pitch(field_dimen=(106.0, 68.0), field_color='green', linewidth=2, markersize=20):
    """ plot_pitch

    Plots a soccer pitch. All distance units converted to meters.

    Parameters
    -----------
        field_dimen: (length, width) of field in meters. Default is (106,68)
        field_color: color of field. options are {'green','white'}
        linewidth  : width of lines. default = 2
        markersize : size of markers (e.g. penalty spot, centre spot, posts). default = 20

    Returrns
    -----------
       fig,ax : figure and aixs objects (so that other data can be plotted onto the pitch)

    """
    fig, ax = plt.subplots(figsize=(12, 8))  # create a figure
    # decide what color we want the field to be. Default is green, but can also choose white
    if field_color == 'green':
        ax.set_facecolor('mediumseagreen')
        lc = 'whitesmoke'  # line color
        pc = 'w'  # 'spot' colors
    elif field_color == 'white':
        lc = 'k'
        pc = 'k'
    else:
        raise ValueError("field_color harus 'green' atau 'white'")
    # ALL DIMENSIONS IN m
    border_dimen = (3, 3)  # include a border arround of the field of width 3m
    meters_per_yard = 0.9144  # unit conversion from yards to meters
    half_pitch_length = field_dimen[0]/2.  # length of half pitch
    half_pitch_width = field_dimen[1]/2.  # width of half pitch
    signs = [-1, 1]
    # Soccer field dimensions typically defined in yards, so we need to convert to meters
    goal_line_width = 8*meters_per_yard
    box_width = 20*meters_per_yard
    box_length = 6*meters_per_yard
    area_width = 44*meters_per_yard
    area_length = 18*meters_per_yard
    penalty_spot = 12*meters_per_yard
    corner_radius = 1*meters_per_yard
    D_length = 8*meters_per_yard
    D_radius = 10*meters_per_yard
    D_pos = 12*meters_per_yard
    centre_circle_radius = 10*meters_per_yard
    # plot half way line # center circle
    ax.plot([0, 0], [-half_pitch_width, half_pitch_width],
            lc, linewidth=linewidth)
    ax.scatter(0.0, 0.0, marker='o', facecolor=lc, linewidth=0, s=markersize)
    y = np.linspace(-1, 1, 50)*centre_circle_radius
    x = np.sqrt(centre_circle_radius**2-y**2)
    ax.plot(x, y, lc, linewidth=linewidth)
    ax.plot(-x, y, lc, linewidth=linewidth)
    for s in signs:  # plots each line seperately
        # plot pitch boundary
        ax.plot([-half_pitch_length, half_pitch_length],
                [s*half_pitch_width, s*half_pitch_width], lc, linewidth=linewidth)
        ax.plot([s*half_pitch_length, s*half_pitch_length],
                [-half_pitch_width, half_pitch_width], lc, linewidth=linewidth)
        # goal posts & line
        ax.plot([s*half_pitch_length, s*half_pitch_length], [-goal_line_width/2.,
                goal_line_width/2.], pc+'s', markersize=6*markersize/20., linewidth=linewidth)
        # 6 yard box
        ax.plot([s*half_pitch_length, s*half_pitch_length-s*box_length],
                [box_width/2., box_width/2.], lc, linewidth=linewidth)
        ax.plot([s*half_pitch_length, s*half_pitch_length-s*box_length],
                [-box_width/2., -box_width/2.], lc, linewidth=linewidth)
        ax.plot([s*half_pitch_length-s*box_length, s*half_pitch_length-s *
                box_length], [-box_width/2., box_width/2.], lc, linewidth=linewidth)
        # penalty area
        ax.plot([s*half_pitch_length, s*half_pitch_length-s*area_length],
                [area_width/2., area_width/2.], lc, linewidth=linewidth)
        ax.plot([s*half_pitch_length, s*half_pitch_length-s*area_length],
                [-area_width/2., -area_width/2.], lc, linewidth=linewidth)
        ax.plot([s*half_pitch_length-s*area_length, s*half_pitch_length-s *
                area_length], [-area_width/2., area_width/2.], lc, linewidth=linewidth)
        # penalty spot
        ax.scatter(s*half_pitch_length-s*penalty_spot, 0.0,
                   marker='o', facecolor=lc, linewidth=0, s=markersize)
        # corner flags
        y = np.linspace(0, 1, 50)*corner_radius
        x = np.sqrt(corner_radius**2-y**2)
        ax.plot(s*half_pitch_length-s*x, -
                half_pitch_width+y, lc, linewidth=linewidth)
        ax.plot(s*half_pitch_length-s*x, half_pitch_width -
                y, lc, linewidth=linewidth)
        # draw the D
        # D_length is the chord of the circle that defines the D
        y = np.linspace(-1, 1, 50)*D_length
        x = np.sqrt(D_radius**2-y**2)+D_pos
        ax.plot(s*half_pitch_length-s*x, y, lc, linewidth=linewidth)

    # remove axis labels and ticks
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xticks([])
    ax.set_yticks([])
    # set axis limits
    xmax = field_dimen[0]/2. + border_dimen[0]
    ymax = field_dimen[1]/2. + border_dimen[1]
    ax.set_xlim([-xmax, xmax])
    ax.set_ylim([-ymax, ymax])
    ax.set_axisbelow(True)
    return fig, ax


def plot_frame(frame, figax=None, team_colors=('r', 'b'), field_dimen=(106.0, 68.0), include_player_velocities=False, PlayerMarkerSize=10, PlayerAlpha=0.7, annotate=False):
    length, width = field_dimen

    def to_meters(x, y):
        return (x - 0.5) * length, -(y - 0.5) * width
    if figax is None:
        fig, ax = plot_pitch(field_dimen=field_dimen)
    else:
        fig, ax = figax
    for prefix, color in zip(("home_", "away_"), team_colors):
        x_cols = [c for c in frame.index if c.startswith(
            prefix) and c.endswith("_x")]
        y_cols = [c[:-2] + "_y" for c in x_cols]
        xs = pd.to_numeric(frame[x_cols], errors="coerce").to_numpy()
        ys = pd.to_numeric(frame[y_cols], errors="coerce").to_numpy()
        mx, my = to_meters(xs, ys)
        ax.plot(mx, my, color + "o",
                markersize=PlayerMarkerSize, alpha=PlayerAlpha)
        if include_player_velocities:
            vx_cols = [c[:-2] + "_vx" for c in x_cols]
            vy_cols = [c[:-2] + "_vy" for c in x_cols]
            vx = pd.to_numeric(frame[vx_cols], errors="coerce").to_numpy()
            vy = pd.to_numeric(frame[vy_cols], errors="coerce").to_numpy()
            ax.quiver(
                mx, my, vx, -vy,
                color=color, scale_units="inches", scale=10.0,
                width=0.0015, headlength=5, headwidth=3, alpha=PlayerAlpha,
            )
        if annotate:
            for col, x_val, y_val in zip(x_cols, mx, my):
                if np.isfinite(x_val) and np.isfinite(y_val):
                    jersey_num = col.split("_")[1]
                    ax.text(x_val + 0.5, y_val + 0.5,
                            jersey_num, fontsize=10, color=color)
    ball_x = pd.to_numeric(frame["ball_x"], errors="coerce")
    ball_y = pd.to_numeric(frame["ball_y"], errors="coerce")
    if np.isfinite(ball_x) and np.isfinite(ball_y):
        bx, by = to_meters(ball_x, ball_y)
        ax.plot(bx, by, "ko", markersize=6, alpha=1.0, linewidth=0)

    return fig, ax


def save_match_clip(df, fpath=".", fname="clip_test", fps=25, figax=None, team_colors=("r", "b"), field_dimen=(106.0, 68.0), PlayerMarkerSize=10, PlayerAlpha=0.7, dpi=100,):
    length, width = field_dimen

    def to_meters(x, y):
        return (x - 0.5) * length, -(y - 0.5) * width
    if figax is None:
        fig, ax = plot_pitch(field_dimen=field_dimen)
    else:
        fig, ax = figax
    fig.set_tight_layout(True)
    home_x_cols = [c for c in df.columns if c.startswith(
        "home_") and c.endswith("_x")]
    home_y_cols = [c[:-2] + "_y" for c in home_x_cols]
    away_x_cols = [c for c in df.columns if c.startswith(
        "away_") and c.endswith("_x")]
    away_y_cols = [c[:-2] + "_y" for c in away_x_cols]

    home_x, home_y = to_meters(
        df[home_x_cols].apply(pd.to_numeric, errors="coerce").to_numpy(),
        df[home_y_cols].apply(pd.to_numeric, errors="coerce").to_numpy(),
    )
    away_x, away_y = to_meters(
        df[away_x_cols].apply(pd.to_numeric, errors="coerce").to_numpy(),
        df[away_y_cols].apply(pd.to_numeric, errors="coerce").to_numpy(),
    )
    ball_x, ball_y = to_meters(
        pd.to_numeric(df["ball_x"], errors="coerce").to_numpy(),
        pd.to_numeric(df["ball_y"], errors="coerce").to_numpy(),
    )

    (home_line,) = ax.plot(
        [], [], team_colors[0] + "o", markersize=PlayerMarkerSize, alpha=PlayerAlpha
    )
    (away_line,) = ax.plot(
        [], [], team_colors[1] + "o", markersize=PlayerMarkerSize, alpha=PlayerAlpha
    )
    (ball_line,) = ax.plot([], [], "ko", markersize=6, alpha=1.0, linewidth=0)
    time_text = ax.text(-2.5, width / 2.0 + 1.0, "", fontsize=14)

    def update(i):
        home_line.set_data(home_x[i], home_y[i])
        away_line.set_data(away_x[i], away_y[i])

        if np.isfinite(ball_x[i]) and np.isfinite(ball_y[i]):
            ball_line.set_data([ball_x[i]], [ball_y[i]])
        else:
            ball_line.set_data([], [])

        if "timestamp" in df.columns:
            ts = df["timestamp"].iloc[i]
            total_sec = ts.total_seconds() if hasattr(ts, "total_seconds") else float(ts)
            mins = int(total_sec // 60)
            secs = total_sec % 60
            time_text.set_text(f"{mins:02d}:{secs:05.2f}")
        else:
            time_text.set_text(f"Frame {i}")

        return home_line, away_line, ball_line, time_text

    anim = FuncAnimation(fig, update, frames=len(
        df), interval=1000 / fps, blit=False)
    os.makedirs(fpath, exist_ok=True)
    output_path = os.path.join(fpath, f"{fname}.gif")
    print(f"generating GIF to {output_path}...")
    anim.save(output_path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print("done")


def fill_vector_speed(df, home_list, away_list, length=106, width=68, frame=25):
    df = df.copy()
    dt = 1 / frame
    new_cols = {}

    for k in (home_list + away_list):
        vx = (df[f"{k}_x"] * length).diff() / dt
        vy = (df[f"{k}_y"] * -width).diff() / dt
        s = np.sqrt(vx**2 + vy**2)

        new_cols[f"{k}_vx"] = vx
        new_cols[f"{k}_vy"] = vy
        new_cols[f"{k}_s"] = s

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def filter_top_speed(df, players_list, count=5, fps=25, min_speed=7, max_speed=12, min_duration=1, window_length=7, polyorder=1):
    min_frames = int(min_duration * fps)
    all_sprints = []

    for player in players_list:
        col = f"{player}_s"
        if col not in df.columns:
            continue

        # 1. Delete speed beyond max speed
        clean_s = df[col].mask(df[col] >= max_speed, np.nan)

        # 2. Smooth each block with savgol_filter
        valid = clean_s.notna()
        valid_group = (valid != valid.shift()).cumsum()
        smooth_s = pd.Series(np.nan, index=df.index)

        for _, block in clean_s[valid].groupby(valid_group[valid]):
            if len(block) >= window_length:
                smooth_s.loc[block.index] = savgol_filter(
                    block, window_length=window_length, polyorder=polyorder
                )

        # 3. Detect speed sequence
        is_sprint = (smooth_s > min_speed) & (smooth_s < max_speed)
        sprint_group = (is_sprint != is_sprint.shift()).cumsum()

        player_sprints = []
        for _, seq in smooth_s[is_sprint].groupby(sprint_group[is_sprint]):
            if len(seq) >= min_frames:
                avg_ms = seq.mean()
                top_ms = seq.max()
                player_sprints.append({
                    "player": player,
                    "frame_start": seq.index[0],
                    "frame_stop": seq.index[-1],
                    "duration_s": round(len(seq) / fps, 2),
                    "avg_speed_ms": round(avg_ms, 2),
                    "top_speed_ms": round(top_ms, 2),
                    "avg_speed_kmh": round(avg_ms * 3.6, 2),
                    "top_speed_kmh": round(top_ms * 3.6, 2),
                })

        # 4. Take top count speed
        if player_sprints:
            df_player = (
                pd.DataFrame(player_sprints)
                .sort_values("top_speed_ms", ascending=False)
                .head(count)
            )
            all_sprints.append(df_player)

    if not all_sprints:
        return pd.DataFrame(columns=[
            "player", "frame_start", "frame_stop", "duration_s",
            "avg_speed_ms", "top_speed_ms", "avg_speed_kmh", "top_speed_kmh",
        ])

    return pd.concat(all_sprints, ignore_index=True)


def save_player_track(df, start_frame, end_frame, player, annotate=False, show_other_players=False, show_speed_mode=0, fpath=".", fname=None, fps=25, field_dimen=(106.0, 68.0), dpi=100,):
    # gif animation with track
    length, width = field_dimen
    sub_df = df.iloc[start_frame:end_frame]

    x_col, y_col, s_col = f"{player}_x", f"{player}_y", f"{player}_s"
    if x_col not in sub_df.columns or y_col not in sub_df.columns:
        raise ValueError(
            f"Kolom {x_col} / {y_col} tidak ditemukan di DataFrame.")

    # Konversi koordinat 0..1 ke meter untuk pemain target
    px = (pd.to_numeric(sub_df[x_col],
          errors="coerce").to_numpy() - 0.5) * length
    py = -(pd.to_numeric(sub_df[y_col],
           errors="coerce").to_numpy() - 0.5) * width
    ps = (
        pd.to_numeric(sub_df[s_col], errors="coerce").to_numpy()
        if s_col in sub_df.columns
        else None
    )

    # Siapkan teks timeframe untuk tiap frame
    has_ts = "timestamp" in sub_df.columns
    has_period = "period_id" in sub_df.columns
    timestamps = sub_df["timestamp"].to_numpy() if has_ts else None
    periods = sub_df["period_id"].to_numpy() if has_period else None

    def format_timeframe(i):
        if has_ts and pd.notna(timestamps[i]):
            val = timestamps[i]
            if hasattr(val, "total_seconds"):
                total_sec = val.total_seconds()
            elif isinstance(val, np.timedelta64):
                total_sec = pd.Timedelta(val).total_seconds()
            else:
                total_sec = float(val)
        else:
            total_sec = (start_frame + i) / fps
        mins = int(total_sec // 60)
        secs = total_sec % 60
        time_str = f"{mins:02d}:{secs:05.2f}"
        if has_period and pd.notna(periods[i]):
            return f"Half {int(periods[i])} | {time_str}"
        return time_str

    # Siapkan koordinat pemain lain & bola (jika mode aktif)
    if show_other_players:
        oh_x_cols = [c for c in sub_df.columns if c.startswith(
            "home_") and c.endswith("_x") and c != x_col]
        oa_x_cols = [c for c in sub_df.columns if c.startswith(
            "away_") and c.endswith("_x") and c != x_col]

        oh_x = (sub_df[oh_x_cols].apply(pd.to_numeric, errors="coerce").to_numpy(
        ) - 0.5) * length if oh_x_cols else None
        oh_y = -(sub_df[[c[:-2] + "_y" for c in oh_x_cols]].apply(pd.to_numeric,
                 errors="coerce").to_numpy() - 0.5) * width if oh_x_cols else None
        oa_x = (sub_df[oa_x_cols].apply(pd.to_numeric, errors="coerce").to_numpy(
        ) - 0.5) * length if oa_x_cols else None
        oa_y = -(sub_df[[c[:-2] + "_y" for c in oa_x_cols]].apply(pd.to_numeric,
                 errors="coerce").to_numpy() - 0.5) * width if oa_x_cols else None

        has_ball = "ball_x" in sub_df.columns and "ball_y" in sub_df.columns
        bx = (pd.to_numeric(sub_df["ball_x"], errors="coerce").to_numpy(
        ) - 0.5) * length if has_ball else None
        by = -(pd.to_numeric(sub_df["ball_y"],
               errors="coerce").to_numpy() - 0.5) * width if has_ball else None

    # Warna otomatis ikut tim (home=merah, away=biru)
    color = "r" if player.startswith("home_") else "b"
    jersey_num = player.split("_")[1] if "_" in player else player

    # Gambar lapangan sekali di awal
    fig, ax = plot_pitch(field_dimen=field_dimen)
    fig.set_tight_layout(True)

    # Objek pemain lain & bola (digambar lebih dulu biar di layer belakang)
    if show_other_players:
        (other_home_dots,) = ax.plot([], [], "ro", markersize=8, alpha=0.3)
        (other_away_dots,) = ax.plot([], [], "bo", markersize=8, alpha=0.3)
        (ball_dot,) = ax.plot([], [], "ko", markersize=6, alpha=0.8)

    # Objek pemain target (di layer paling depan)
    (trail_line,) = ax.plot([], [], color + "-", linewidth=2.2, alpha=0.75)
    (player_dot,) = ax.plot([], [], color + "o", markersize=11,
                            markeredgecolor="white", markeredgewidth=1.5)
    label_text = ax.text(
        0, 0, "",
        fontsize=8.5,
        color="black",
        fontweight="bold",
        ha="center",
        va="bottom",
        visible=False,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.85),
    )
    title_text = ax.text(0, width / 2.0 + 1.2, "",
                         fontsize=13, ha="center", fontweight="bold")

    if show_speed_mode == 0:
        speed_mult, speed_unit = 1.0, "m/s"
    elif show_speed_mode == 1:
        speed_mult, speed_unit = 3.6, "km/h"
    else:
        raise ValueError("show_speed_mode harus 0 (m/s) atau 1 (km/h).")

    def update(i):
        # Update pemain lain & bola
        if show_other_players:
            if oh_x is not None:
                other_home_dots.set_data(oh_x[i], oh_y[i])
            if oa_x is not None:
                other_away_dots.set_data(oa_x[i], oa_y[i])
            if has_ball and np.isfinite(bx[i]) and np.isfinite(by[i]):
                ball_dot.set_data([bx[i]], [by[i]])
            else:
                ball_dot.set_data([], [])

        # Update jejak & titik pemain target
        trail_line.set_data(px[: i + 1], py[: i + 1])

        if np.isfinite(px[i]) and np.isfinite(py[i]):
            player_dot.set_data([px[i]], [py[i]])
            if annotate:
                if ps is not None and np.isfinite(ps[i]):
                    speed_val = ps[i] * speed_mult
                    label_text.set_text(
                        f"{speed_val:.1f} {speed_unit}\n#{jersey_num}")
                else:
                    label_text.set_text(f"#{jersey_num}")
                label_text.set_position((px[i], py[i] + 1.8))
                label_text.set_visible(True)
            else:
                label_text.set_visible(False)
        else:
            player_dot.set_data([], [])
            label_text.set_visible(False)

        title_text.set_text(f"{player} | {format_timeframe(i)}")

    anim = FuncAnimation(fig, update, frames=len(
        sub_df), interval=1000 / fps, blit=False)

    os.makedirs(fpath, exist_ok=True)
    if fname is None:
        fname = f"track_{player}_{start_frame}_{end_frame}"
    output_path = os.path.join(fpath, f"{fname}.gif")

    print(f"Generating player track GIF to {output_path}...")
    anim.save(output_path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print("done")
