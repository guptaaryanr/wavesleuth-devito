"""Diagnostic plots keep held-out scenario labels separate from the decision."""

import numpy as np


def render_history(path, rows, images):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.ticker import FixedLocator

    ink, grey = "#14283e", "#42566a"
    palette = LinearSegmentedColormap.from_list("loss", [
        (0., "#a44124"), (.25, "#ed9565"), (.50, "#f6f6f0"),
        (.65, "#a4d8d1"), (.83, "#137f84"), (1., "#133b61")], N=257)
    norm = TwoSlopeNorm(vmin=-40, vcenter=0, vmax=80)
    fig, axes = plt.subplots(3, len(rows), figsize=(15.2, 7.0), squeeze=False)
    fig.subplots_adjust(left=.103, right=.987, top=.78, bottom=.194, wspace=.10, hspace=.09)
    fig.text(.018, .925, "Crosswell monitoring", color=ink, size=19, weight="bold")
    fig.text(.018, .87, "Seven repeat surveys relative to day 0    /    depth increases downwards    /    "
             "each panel spans 29 × 25 m", color=grey, size=11)
    for i, label in enumerate(("Prescribed\nchange", "Raw\ninversion", "Corrected\ninversion")):
        fig.text(.018, axes[i, 0].get_position().y0 + .093, label, color=ink, size=11,
                 weight="semibold", va="center")
    colours = {"detected": "#00695d", "inconclusive": "#98410e", "no detection": grey}
    for j, (row, fields) in enumerate(zip(rows, images, strict=True)):
        panel = axes[0, j].get_position()
        x = (panel.x0+panel.x1)/2
        fig.text(x, .798, f"Day {row['day']}", ha="center", size=12, color=ink, weight="bold")
        for ax, a in zip(axes[:, j], fields, strict=True):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#d7dfe3")
            if a is None:
                ax.set_facecolor("#eff2f5")
                ax.text(.5, .5, "Withheld", color=grey, ha="center", va="center", transform=ax.transAxes)
            else:
                image = ax.imshow(a[10:39, 8:33].T, cmap=palette, norm=norm, interpolation="nearest",
                                  aspect="auto")
        outcome = row["outcome"]
        fig.text(x, .145, outcome.capitalize(), weight="bold", ha="center", color=colours[outcome], size=10)
        detail = (f"{row['nominal_p']:.3f} / {row['p_value']:.3f}" if row["p_value"] is not None
                  else "Low coverage")
        fig.text(x, .112, detail, size=10, color=grey, ha="center")
    fig.text(.018, .037, "P-wave speed decrease (m/s)", color=ink, size=10)
    cbar = fig.colorbar(image, cax=fig.add_axes([.19, .045, .30, .015]), orientation="horizontal", extend="both")
    cbar.locator = FixedLocator([-40, -20, 0, 20, 40, 60, 80])
    cbar.update_ticks()
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=9, colors=grey, length=2)
    fig.text(.986, .037, "Per-visit p-values   •   nominal / conservative   •   5% threshold",
             ha="right", color=grey, size=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)
