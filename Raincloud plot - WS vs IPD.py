# -*- coding: utf-8 -*-
"""
Author: Luke de Schot
Updated: October 2025

Purpose:
--------
This script creates a 'raincloud'-style plot showing walking speed
as a function of inter-person distance for an experiment.

The plot combines three visual elements for each condition:
    1. A HALF-VIOLIN (on the left): shows the distribution shape (KDE).
    2. A BOX PLOT (in the middle): shows median, quartiles, and spread.
    3. A JITTERED SWARM (on the right): shows individual data points.

Layout Summary:
---------------
- The violin is slightly offset to the left of the boxplot.
- The swarm of points is placed to the right of the box.
- Each distribution has a random jitter spread for a more natural look.

This version uses a custom manual KDE to reproduce the detail of PtitPrince-style
rainclouds, but without requiring that external library.
"""

# ---------------------------------------------------------------------
# Import required libraries
# ---------------------------------------------------------------------
import pandas as pd                    # For reading and handling tabular data
import numpy as np                     # For numerical operations
import matplotlib.pyplot as plt        # For plotting
from scipy.stats import gaussian_kde   # For computing kernel density (smooth violin shape)


# ---------------------------------------------------------------------
# Helper functions (for jitter and adaptive width control)
# ---------------------------------------------------------------------
def _swarm_jitter_x(values, center, min_off=0.02, max_off=0.14, side="right"):
    """
    Creates horizontal jitter for the scatter (swarm) points so that
    overlapping points become visible.

    Parameters
    ----------
    values : array-like
        The y-values (data points) that need horizontal jitter.
    center : float
        The x-position (center line) of the condition in the plot.
    min_off, max_off : float
        The minimum and maximum horizontal offset distance from the center.
    side : str
        "right" or "left" — controls whether the jitter goes to the right or left side.

    Returns
    -------
    x : array
        The new x-positions for the points, randomly offset for visibility.
    """
    values = np.asarray(values)
    n = len(values)
    offs = np.random.uniform(min_off, max_off, n)   # Random uniform offsets for natural spread
    if side == "left":
        offs = -offs                               # Flip to left-hand side if requested
    return center + offs                           # Final x-positions for scatter points


def _auto_swarm_band(n, min_band=0.04, max_band=0.20, lo_n=10, hi_n=35):
    """
    Adjusts how wide the jitter (swarm) can spread based on the number of samples.

    Smaller groups → narrower spread
    Larger groups → slightly wider spread

    Parameters
    ----------
    n : int
        Number of samples (data points) for that condition.
    min_band, max_band : float
        Minimum and maximum allowable jitter width.
    lo_n, hi_n : int
        Lower and upper bounds for sample size scaling.

    Returns
    -------
    (float, float)
        Minimum and maximum offset to be used for swarm jitter.
    """
    if n <= lo_n:
        width = min_band
    elif n >= hi_n:
        width = max_band
    else:
        # Linear interpolation between min and max widths
        frac = (n - lo_n) / float(hi_n - lo_n)
        width = min_band + frac * (max_band - min_band)
    base = 0.02
    return base, base + width


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
# Read data from a CSV file. Ensure the file path and column names match your dataset.
df = pd.read_csv("Expt1-IPD-WS1.csv")

# Remove rows where "Walking speed" is missing (NaN)
df = df.dropna(subset=["Walking speed"]).copy()

# Define which columns to use for plotting
x_col = "Inter-person distance"   # X-axis (categorical variable)
y_col = "Walking speed"           # Y-axis (continuous variable)


# ---------------------------------------------------------------------
# Prepare the figure and axes
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))  # Create a figure and one subplot (8x6 inches)

# Determine global min/max for setting plot limits later
vals_all = df[y_col].to_numpy()
ymin, ymax = float(np.nanmin(vals_all)), float(np.nanmax(vals_all))
pad = 0.08 * (ymax - ymin if ymax > ymin else 1.0)  # Add padding around data for better appearance

# Identify all unique inter-person distance levels (x-axis categories)
ipd_levels = sorted(df[x_col].unique())

# Define color palette (uses matplotlib’s default color cycle)
palette = plt.rcParams["axes.prop_cycle"].by_key().get("color",
            ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
color_map = {val: palette[i % len(palette)] for i, val in enumerate(ipd_levels)}  # Assign colors to each level


# ---------------------------------------------------------------------
# Plot half-violin (LHS) + box (center) + jittered swarm (RHS)
# ---------------------------------------------------------------------
for idx, ipd in enumerate(ipd_levels, start=1):  # Loop through each distance condition
    # Extract walking speeds for this distance
    sub = df[df[x_col] == ipd][y_col].dropna().values
    if sub.size == 0:
        continue  # Skip empty groups

    color = color_map[ipd]  # Color for this group

    # --- Create KDE (Kernel Density Estimate) for the violin shape ---
    kde = gaussian_kde(sub, bw_method=0.25)  # Smaller bandwidth → more detail (less smoothing)
    y_eval = np.linspace(sub.min(), sub.max(), 500)  # Evaluate KDE at 500 evenly spaced points
    density = kde.evaluate(y_eval)                   # Calculate probability density for each point

    # Scale the density width so all violins are visually similar in size
    max_width = 0.25    # Controls how "wide" the half-violin is drawn
    offset = 0.10       # Distance from the boxplot center
    density = density / density.max() * max_width

    # --- Draw half-violin on the LEFT side of the boxplot ---
    ax.fill_betweenx(
        y_eval, idx - offset, idx - offset - density,  # X-range (shifted left by offset)
        facecolor=color, alpha=0.35, linewidth=1.2
    )
    ax.plot(idx - offset - density, y_eval, color=color, linewidth=1.2)

    # --- Box plot in the middle ---
    # Shows median line, quartiles, and whiskers for the data distribution.
    ax.boxplot([sub], positions=[idx], widths=0.12, vert=True,
               patch_artist=False, showfliers=False)

    # --- Mean and median markers ---
    mean_val = np.mean(sub)
    median_val = np.median(sub)
    ax.plot(idx, mean_val, marker="o", color="black", markersize=6)   # Mean as a black circle
    ax.hlines(median_val, idx - 0.06, idx + 0.06, colors="black", linewidth=2)  # Median as a short black line

    # --- Jittered swarm (individual data points) on the RIGHT ---
    n = sub.size
    min_off, max_off = _auto_swarm_band(n)  # Determine how wide the jitter can be
    x_swarm = _swarm_jitter_x(sub, center=idx, min_off=min_off, max_off=max_off, side="right")
    y_swarm = sub + np.random.uniform(-0.05, 0.05, size=n)  # Add small vertical jitter for visual separation
    ax.scatter(x_swarm, y_swarm, color=color, alpha=0.5, s=24, edgecolors="none")  # Plot the points


# ---------------------------------------------------------------------
# Format and label the axes
# ---------------------------------------------------------------------
ax.set_xticks(range(1, len(ipd_levels) + 1))                        # Position tick marks for each group
ax.set_xticklabels([f"{v:.1f}" for v in ipd_levels])                # Label ticks with numeric distances
ax.set_xlim(0.5, len(ipd_levels) + 0.5)                             # Add horizontal margins
ax.set_ylim(ymin - pad, ymax + pad)                                 # Add vertical margins
ax.set_xlabel("Inter-person distance [m]", fontsize=13)             # X-axis label
ax.set_ylabel("Walking speed [m/s]", fontsize=13)                   # Y-axis label
ax.set_title("Walking speed by inter-person distance", fontsize=14) # Figure title
ax.grid(True, axis="y", alpha=0.3)                                  # Light horizontal gridlines

# Adjust spacing and save figure
fig.tight_layout()
fig.savefig("Expt1_IPD_vs_WalkingSpeed.png",
            dpi=300, bbox_inches="tight")
fig.savefig("Expt1_IPD_vs_WalkingSpeed.pdf",
            dpi=300, bbox_inches="tight")

# Display on screen
plt.show()

print("Saved: Expt1_IPD_vs_WalkingSpeed.*")
