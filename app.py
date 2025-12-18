# app.py
import gradio as gr
import numpy as np
import matplotlib.pyplot as plt

plt.switch_backend('Agg')  # for server environments

def cumtrapz_uniform(y, dx):
    """Return cumulative trapezoid of y with uniform spacing dx, same length as y (first element 0)."""
    # integral at index i = sum_{k=0}^{i-1} (y[k]+y[k+1])/2 * dx
    if len(y) == 0:
        return np.array([])
    if len(y) == 1:
        return np.array([0.0])
    s = np.cumsum((y[:-1] + y[1:]) * 0.5) * dx
    return np.concatenate(([0.0], s))

def bending_moment_distribution(x, case, L, P, w, a):
    """Return bending moment M(x) (signed) for supported cases."""
    if case == "Simply supported: point load (P at a)":
        b = L - a
        R1 = P * b / L
        R2 = P * a / L
        M = np.where(x < a, R1 * x, R1 * x - P * (x - a))
        return M
    elif case == "Simply supported: uniform load (w over L)":
        # q = w (force per length)
        # Reaction = w*L/2; M(x)=R*x - w*x^2/2 = w*x*(L - x)/2
        M = w * x * (L - x) / 2.0
        return M
    elif case == "Cantilever: end point load (P at free end)":
        # fixed at x=0, free at x=L. For a point load at free end, bending moment at x = P*(L - x)
        # sign convention: we'll take M = -P*(L - x) (so deflection sign downward becomes negative)
        M = -P * (L - x)
        return M
    elif case == "Cantilever: uniform load (w over L)":
        # For cantilever with q across length, M(x) = -q*(L - x)**2 / 2  (taking x measured from fixed end)
        M = -w * (L - x)**2 / 2.0
        return M
    else:
        return np.zeros_like(x)

def compute_deflection(case, L, E, I, P, w, a, n_points=301, return_arrays=False):
    """
    Numerically compute deflection y(x) using y'' = -M(x)/(E*I), integrate twice and apply boundary conditions.
    Returns x (m), y (m) arrays and (max_deflection (m), x_at_max).
    """
    # safety / validation
    L = float(L)
    if L <= 0:
        raise ValueError("Beam length must be > 0")
    x = np.linspace(0.0, L, int(n_points))
    dx = x[1] - x[0]

    M = bending_moment_distribution(x, case, L, P, w, a)
    # y'' = -M/(E*I)
    ypp = -M / (E * I)

    # integrate ypp once -> y' (slope). integrate again -> y (deflection)
    yprime_part = cumtrapz_uniform(ypp, dx)  # this is integral from 0 to x of y''
    y_part = cumtrapz_uniform(yprime_part, dx)  # integral from 0 to x of integral y''

    # general solution: y(x) = y_part(x) + C1*x + C2
    # enforce boundary conditions per case to find C1, C2

    if case.startswith("Simply supported"):
        # BC: y(0)=0 and y(L)=0
        # y(0) => C2 = 0
        C2 = 0.0
        yL = y_part[-1]
        C1 = -yL / L
    elif case.startswith("Cantilever"):
        # BC at fixed end x=0: y(0)=0 and y'(0)=0
        # y(0) => C2 = 0
        # y'(0) => yprime_part(0) + C1 = 0 and yprime_part(0) is zero by construction => C1 = 0
        C2 = 0.0
        C1 = 0.0
    else:
        C1 = 0.0
        C2 = 0.0

    y = y_part + C1 * x + C2

    # find maximum absolute deflection
    abs_y = np.abs(y)
    idx_max = np.argmax(abs_y)
    max_deflection = y[idx_max]  # signed
    x_at_max = x[idx_max]

    if return_arrays:
        return x, y, max_deflection, x_at_max, M
    else:
        return x, y, max_deflection, x_at_max

def pretty_units(val_m):
    # convert meters to mm for human-friendly output
    return val_m * 1000.0

def run_beam(case, L, E, I, load_value, a, n_points, units_out):
    """
    Gradio wrapper: load_value acts as P (N) for point loads and as w (N/m) for UDL.
    """
    # parse numeric input
    try:
        L = float(L)
        E = float(E)
        I = float(I)
        n_points = int(n_points)
        if n_points < 3:
            n_points = 301
    except Exception as e:
        return f"Input error: {e}", None, None

    P = 0.0
    w = 0.0
    if "point load" in case.lower():
        P = float(load_value)
    else:
        w = float(load_value)

    # validate a
    if "point load" in case.lower():
        if a is None:
            a = L / 2.0
        else:
            a = float(a)
            if a < 0:
                a = 0.0
            if a > L:
                a = L

    x, y, max_deflection, x_at_max = compute_deflection(case, L, E, I, P, w, a, n_points=n_points)

    # prepare plot
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(x, y, linewidth=2)
    ax.axhline(0, linestyle='--', linewidth=0.8)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("deflection (m)")
    ax.set_title("Beam deflection")
    ax.grid(True)
    plt.tight_layout()

    # convert output units if requested
    if units_out == "mm":
        display_max = pretty_units(max_deflection)
        display_y = y * 1000.0
        ax.clear()
        ax.plot(x, display_y, linewidth=2)
        ax.axhline(0, linestyle='--', linewidth=0.8)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("deflection (mm)")
        ax.set_title("Beam deflection")
        ax.grid(True)
        plt.tight_layout()
    else:
        display_max = max_deflection

    # text summary
    txt = (
        f"Case: {case}\n"
        f"Length L = {L:.4g} m, E = {E:.4g} Pa, I = {I:.4g} m^4\n"
    )
    if "point load" in case.lower():
        txt += f"Point load P = {P:.4g} N at a = {a:.4g} m\n"
    else:
        txt += f"UDL w = {w:.4g} N/m\n"
    if units_out == "mm":
        txt += f"Max deflection = {display_max:.6g} mm at x = {x_at_max:.4g} m\n"
    else:
        txt += f"Max deflection = {display_max:.6g} m at x = {x_at_max:.4g} m\n"

    return txt, fig, (x_at_max, float(display_max))

# Gradio UI
beam_cases = [
    "Simply supported: point load (P at a)",
    "Simply supported: uniform load (w over L)",
    "Cantilever: end point load (P at free end)",
    "Cantilever: uniform load (w over L)",
]

with gr.Blocks() as demo:
    gr.Markdown("## Beam deflection calculator (Gradio)\n"
                "Compute deflection numerically by integrating bending moment M(x). Units: meters, N, Pa, m⁴.\n"
                "- For point loads give P in N and a (position) in m.\n"
                "- For UDL give w in N/m.\n")
    with gr.Row():
        with gr.Column(scale=2):
            case = gr.Radio(beam_cases, value=beam_cases[0], label="Beam case")
            L = gr.Number(value=2.0, label="Beam length L (m)")
            E = gr.Number(value=2.1e11, label="Young's modulus E (Pa)")
            I = gr.Number(value=1.0e-6, label="Moment of inertia I (m^4)")
            load_value = gr.Number(value=1000.0, label="Load value: P (N) for point load or w (N/m) for UDL")
            a = gr.Number(value=1.0, label="Point load position a (m) — only used for point load")
            n_points = gr.Slider(101, 2001, value=501, step=10, label="Number of sample points")
            units_out = gr.Radio(["m", "mm"], value="mm", label="Output units for deflection")
            run = gr.Button("Compute & Plot")
        with gr.Column(scale=3):
            output_text = gr.Textbox(label="Summary", lines=5)
            plot_out = gr.Plot(label="Deflection plot")
            result_info = gr.LinePlot()  # placeholder - will use optional return slot

    run.click(fn=run_beam,
              inputs=[case, L, E, I, load_value, a, n_points, units_out],
              outputs=[output_text, plot_out, gr.JSON(label="(x_at_max, max_deflection)")])

    gr.Markdown(
        "### Notes\n"
        "- This app uses numerical integration of M(x) to produce slope and deflection — robust for many load positions.\n"
        "- Units: input SI units recommended. Convert as necessary."
    )

if __name__ == "__main__":
    demo.launch()