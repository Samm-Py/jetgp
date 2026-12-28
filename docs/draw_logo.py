"""The JetGP logo, drawn by JetGP.

The blue curve is the posterior mean of a derivative-enhanced GP trained on five points, each with a value
and a slope: where the curve touches the J, the e, the G (twice) and the P. At each one the curve and the letter
share value and slope, i.e. the same 1-jet. Hyperparameters are learned by maximum likelihood; the thin lines
are the posterior mean +/- 0.5, 1, 1.5 and 2 standard deviations, not rescaled.

JetGP_logo and JetGP_logo_small come in light and dark versions, for the docs. JetGP_logo_auto, for the README, is
the full logo that follows the page's colour scheme. JetGP_icon is the browser tab's: the J, its contact and the curve
up to the next one.

    python docs/draw_logo.py [output folder]      (needs jetgp and rsvg-convert; default: docs/source/_static)
"""
import os
import sys
from pathlib import Path
import numpy as np
from jetgp.full_degp.degp import degp

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "source" / "_static")
W = 10.0                                             # stroke width of the letters and the curve
# Centreline ellipses of the round letters: cx, cy, rx, ry, slant (image coordinates, y down)
J, E, G = (216.5, 541, 48.5, 51.3, 0.0), (364.2, 532, 54.7, 61, 0.0), (620, 514.3, 82.6, 79.5, -0.034)
G_TIP, P_BAR = (684.0, 457.0), (737.0, 522.0)
# Slopes dy/dx at the five contacts: the design choice that sets how tall the wave is
S_J, S_E, S_G, S_TIP, S_P = -3.20, 3.52, -3.99, 1.90, 0.0


def tangent_point(ellipse, slope, side):
    """Point on the right (+1) or left (-1) half of a letter where its outline has this slope."""
    cx, cy, rx, ry, k = ellipse
    t = np.linspace(-np.pi / 2, np.pi / 2, 200001)
    dx, dy = -side * rx * np.sin(t) + k * ry * np.cos(t), ry * np.cos(t)
    i = np.argmin(np.abs(dx * slope - dy) / np.hypot(dx, dy))
    return cx + side * rx * np.cos(t[i]) + k * ry * np.sin(t[i]), cy + ry * np.sin(t[i])


contacts = np.array([(*tangent_point(J, S_J, +1), S_J), (*tangent_point(E, S_E, +1), S_E),
                     (*tangent_point(G, S_G, -1), S_G), (*G_TIP, S_TIP), (*P_BAR, S_P)])

# --- the GP (heights are -y, since image coordinates point down) ---
np.random.seed(0)
model = degp(contacts[:, :1], [-contacts[:, 1:2], -contacts[:, 2:3]], n_order=1, n_bases=1,
             der_indices=[[[[1, 1]]]], derivative_locations=[list(range(len(contacts)))],
             normalize=True, kernel="SE", kernel_type="anisotropic")
params = model.optimize_hyperparameters()
x = np.linspace(contacts[0, 0], contacts[-1, 0], 500)
mean, var = model.predict(x[:, None], params, calc_cov=True)
y, sd = -np.ravel(mean), np.sqrt(np.clip(np.ravel(var), 0, None))


# --- the drawing ---
def line(xs, ys, colour, width):
    d = "M" + " L".join(f"{a:.2f},{b:.2f}" for a, b in zip(xs, ys))
    return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}"/>'


def arc(ellipse, start, stop):
    cx, cy, rx, ry, k = ellipse
    t = np.radians(np.linspace(start, stop, 120))
    return cx + rx * np.cos(t) - k * ry * np.sin(t), cy - ry * np.sin(t)


def letters(colour, width):
    jx, jy = arc(J, 0, -180)
    strokes = [line(np.r_[265.3, jx], np.r_[433, jy], colour, width), line(*arc(E, -0.7, 327), colour, width),
               line(*arc(G, 45, 322), colour, width)]
    for d in ("M314,527.7 L421,527.7", "M475.6,433.5 L469.6,566 C468.7,584 480,592.5 507.5,586.5",
              "M448,475.5 L514,475.5", "M620,521.7 L690,521.7 L682.5,595",
              "M728.5,595 L747.5,437.7 L815,437.7 C867,437.7 866,521.7 811,521.7 L737,521.7"):
        strokes.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}"/>')
    return "".join(strokes)


def circles(colour, r):
    return "".join(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{r}" fill="{colour}"/>' for a, b, _ in contacts)


def save(name, body, box, px=None):
    svg = OUT / f"{name}.svg"
    svg.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{" ".join(map(str, box))}">'
                   f"<title>JetGP</title>{body}</svg>\n")
    if px is None:
        return
    # posix_spawn, not subprocess: with pyoti imported, fork() can fail for lack of memory
    pid = os.posix_spawnp("rsvg-convert", ["rsvg-convert", "-w", str(px), str(svg), "-o", str(svg.with_suffix(".png"))],
                          os.environ)
    if os.waitpid(pid, 0)[1] != 0:
        raise RuntimeError(f"rsvg-convert failed on {svg}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    top, bottom = (y - 2 * sd).min(), (y + 2 * sd).max()
    full = (145, round(top - 18), 735, round(bottom - top + 36))
    light, dark = ("#0f406f", "#4a8fbc", "#8fb1c1"), ("#e6eef5", "#6db3e0", "#54788e")
    for suffix, (navy, blue, thin) in (("", light), ("_dark", dark)):
        fan = "".join(line(x, y + k * sd, thin, 1.4) for k in (-2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2))
        gap = (f'<mask id="gap" maskUnits="userSpaceOnUse" x="0" y="0" width="1024" height="1024">'
               f'<rect width="1024" height="1024" fill="#fff"/>{circles("#000", 10)}</mask>')
        logo = (f'{gap}<g mask="url(#gap)">{fan}{line(x, y, blue, W)}{letters(navy, W)}</g>{circles(navy, 7.2)}')
        save("JetGP_logo" + suffix, logo, full, 1470)
        if not suffix:
            rules = "".join(f'[stroke="{a}"]{{stroke:{b}}}[fill="{a}"]{{fill:{b}}}' for a, b in zip(light, dark))
            save("JetGP_logo_auto", f"<style>@media (prefers-color-scheme: dark){{{rules}}}</style>{logo}", full)
        save("JetGP_logo_small" + suffix, line(x, y, blue, 15) + letters(navy, 15), (145, 340, 735, 345), 735)
    wave = x <= contacts[1, 0]
    side = 347
    save("JetGP_icon", f'<rect x="116" y="306" width="{side}" height="{side}" rx="{0.2 * side:.0f}" fill="{light[0]}"/>'
         + line(x[wave], y[wave], dark[1], 24) + line(np.r_[265.3, arc(J, 0, -180)[0]], np.r_[433, arc(J, 0, -180)[1]], "#fff", 24)
         + f'<circle cx="{contacts[0, 0]:.2f}" cy="{contacts[0, 1]:.2f}" r="22" fill="#fff"/>', (116, 306, side, side), 64)
    ell = contacts[:, 0].std() / 10 ** params[0]
    peaks = [y[x < contacts[1, 0]].min(), y[(x > contacts[1, 0]) & (x < contacts[2, 0])].max(), y[x > contacts[2, 0]].min()]
    print(f"learned length scale {ell:.1f} px; peak, trough, peak at y = {np.round(peaks, 1)}; "
          f"largest standard deviation {sd.max():.1f} px")
    at = model.predict(contacts[:, :1], params, return_deriv=True)
    at = np.asarray(at[0] if isinstance(at, tuple) else at).reshape(2, -1)
    print("largest misfit at the contacts: value %.1e px, slope %.1e" % (np.abs(at[0] + contacts[:, 1]).max(), np.abs(at[1] + contacts[:, 2]).max()))
