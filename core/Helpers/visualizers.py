"""The engine's figure helpers: the one saver of a figure (``save_figure``) and the prior's corner plot
(``visualize_dist``)."""
from os import PathLike

import corner
import torch
from matplotlib import pyplot as plt


def save_figure(fig: "plt.Figure", target, **kwargs) -> None:
    """``fig.savefig`` with the SAVED BACKGROUND PINNED TO THE FIGURE'S OWN COLOURS.

    ⚠ USE THIS, NOT ``fig.savefig``, WHEREVER THE FIGURE SETTINGS COULD CHANGE BETWEEN BUILD AND SAVE.

    matplotlib reads ``savefig.facecolor`` at SAVE time, while every artist's colour is baked at BUILD
    time. Anything that rewrites the settings between the two splits one figure across two palettes.
    The window used to do exactly that: it rewrote the GLOBAL rcParams at every change of appearance,
    and a multi-day run straddled one easily. It now writes its light figure settings once, when the
    application is built, and the command line writes none, so nothing in PRISM changes them mid-run;
    this function stays as the guard for anything that ever does.

    The result is not subtle and it is not cosmetic. Measured on the 2026-08-25 retrain: dark axes on a
    light page, the grounds of the window's dark and light appearances then, with ``text.color`` still
    light -- so every tick label, axis label, title and table cell rendered light-on-light at a
    contrast ratio of **1.06:1**. 14 of the 15 figures were unreadable, and the parameter tables
    carrying the actual best-fit numbers were blank.

    ``fig.get_facecolor()`` is what the figure was CONSTRUCTED with, so passing it explicitly pins the
    save to the settings the artists were drawn under, whatever the global has become since.
    """
    kwargs.setdefault("facecolor", fig.get_facecolor())
    kwargs.setdefault("edgecolor", fig.get_edgecolor())
    fig.savefig(target, **kwargs)


# === DISTRIBUTION VISUALIZERS ===
def visualize_dist(dist: torch.distributions.Distribution, labels: list, n_samples: int = 10000, save_path: str | PathLike[str] = None, title: str = "Distribution", sink=None) -> "plt.Figure":
    """Corner plot of a distribution. Returns the Figure. ``sink`` (title, fig)->None handles display
    for a GUI; when None, falls back to blocking ``plt.show()`` (unchanged for a caller that passes
    no sink)."""
    # sample from distribution
    samples = dist.sample((n_samples,)).cpu().numpy()

    # generate the corner plot
    figure = corner.corner(samples, labels=labels, show_titles=True, title_fmt=".2f", plot_datapoints=False, plot_density=True, fill_contours=True, smooth=1.0, color=plt.rcParams["text.color"])

    # Size + de-clutter by PARAMETER COUNT. At corner's default a 10-13 parameter grid renders each panel
    # small enough that the tick numbers and the per-column titles overlap into an unreadable smear.
    n_p = samples.shape[-1]
    side = min(24.0, max(8.0, 1.35 * n_p))
    figure.set_size_inches(side, side)
    from matplotlib.ticker import MaxNLocator
    for ax in figure.axes:
        try:
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.tick_params(axis="both", labelsize=7)
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(30)
                lbl.set_horizontalalignment("right")
            if ax.title.get_text():
                ax.title.set_fontsize(8)
        except Exception:                          # noqa: BLE001 -- cosmetic only, never fatal
            continue

    # save distribution visualization, then display it (sink for GUI, else blocking show)
    if save_path is not None:
        save_figure(figure, save_path)
    if sink is not None:
        sink(title, figure)
    else:
        plt.show()
    return figure
