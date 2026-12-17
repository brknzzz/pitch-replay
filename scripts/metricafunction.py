import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from matplotlib.animation import FuncAnimation, PillowWriter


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
