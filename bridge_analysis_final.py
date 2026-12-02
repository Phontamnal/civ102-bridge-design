import numpy as np
import matplotlib.pyplot as plt

L = 1200
x = np.arange(0, L + 1, 1.0)
N = len(x)
t = 1.27

axle_offsets = np.array([52, 228, 392, 568, 732, 908], dtype=float)
train_length = 960

E = 4000
mu = 0.2
sig_t = 30
sig_c = 6
tau_m = 4
tau_g = 2
K = np.pi**2 * E / (12 * (1 - mu**2))

H_final = 120
web_spacing = 65
tab_width = 10
tab_inward_start = 986
plate_start = 1000
plate_height = (H_final - 2 * t) / 3
layer_starts = np.array([150, 300])
dia_final = np.array([0, 100, 200, 400, 600, 800, 1000, 1100, 1200], dtype=float)
dia_0 = np.array([0, 400, 800, 1200], dtype=float)

load_lc1 = np.ones(6) * 400 / 6
loco_weight = 182
freight_weight = 135
load_lc2 = np.array([loco_weight, loco_weight, freight_weight, freight_weight, freight_weight, freight_weight]) / 2
all_loads = [load_lc1, load_lc2]
train_weight = [load_lc1.sum(), load_lc2.sum()]

V_env = np.zeros((2, N))
M_env = np.zeros((2, N))

for k in range(2):
    P = all_loads[k]
    for front in range(0, L + train_length + 1):
        for direction in range(2):
            if direction == 0:
                axle_x = front - axle_offsets
            else:
                axle_x = (L - front) + axle_offsets
            on_bridge = (axle_x >= 0) & (axle_x <= L)
            P_on = P[on_bridge]
            x_on = axle_x[on_bridge]
            R_B = np.sum(P_on * x_on) / L
            R_A = np.sum(P_on) - R_B
            V = R_A * np.ones(N)
            M = R_A * x
            for i in range(len(x_on)):
                V = V - P_on[i] * (x > x_on[i])
                M = M - P_on[i] * np.maximum(x - x_on[i], 0)
            V_env[k] = np.maximum(V_env[k], np.abs(V))
            M_env[k] = np.maximum(M_env[k], M)

mode_names = ["Flexural tension", "Flexural compression",
              "Deck buckling, between webs", "Deck buckling, tips",
              "Web buckling", "Matboard shear", "Glue shear", "Shear buckling"]
e = 1e-12

for d in range(2):
    if d == 0:
        analysis_name = "Design 0 - Load Case 1"
        V = V_env[0]
        M = M_env[0]
        W = train_weight[0]
        dia_pos = dia_0
        file_tag = "design0_LC1"
    else:
        analysis_name = "Final design - Load Case 2 base case"
        V = V_env[1]
        M = M_env[1]
        W = train_weight[1]
        dia_pos = dia_final
        file_tag = "final_LC2"

    ybar = np.zeros(N)
    I = np.zeros(N)
    Q_cent = np.zeros(N)
    Q_glue = np.zeros(N)
    ytop = np.zeros(N)
    b3 = np.zeros(N)
    b_glue = np.zeros(N)
    sigma_buck1 = np.zeros(N)
    sigma_buck2 = np.zeros(N)
    sigma_buck3 = np.zeros(N)
    tau_buck = np.zeros(N)

    for i in range(N):
        if d == 0:
            rects = [[100, t, 75],
                     [2 * 5, t, 75 - t],
                     [2 * t, 75 - t, t],
                     [80, t, 0]]
            H = 75 + t
            b_glue[i] = 2 * (5 + t)
            t_flange = t
            b1 = 80 - t
            b2 = 10 + t / 2
            web_top = 75 + t - t / 2
            h_web = 75
        else:
            n = int(np.sum((layer_starts <= x[i]) & (x[i] <= L - layer_starts)))
            inward = x[i] >= tab_inward_start
            if inward:
                layer_width = web_spacing - 2 * t - 2 * tab_width
            else:
                layer_width = web_spacing - 2 * t
            rects = [[100, t, H_final - t]]
            for k in range(1, n + 1):
                rects.append([layer_width, t, H_final - (k + 1) * t])
            rects += [[2 * tab_width, t, H_final - 2 * t],
                      [2 * t, H_final - 2 * t, t],
                      [web_spacing, t, 0]]
            if x[i] >= plate_start:
                rects.append([2 * t, plate_height, t])
            H = H_final
            b_glue[i] = 2 * (tab_width + t)
            t_flange = (n + 1) * t
            b1 = web_spacing - t
            if inward:
                b2 = (100 - web_spacing) / 2 + t / 2
            else:
                b2 = (100 - web_spacing) / 2 - tab_width
            web_top = H_final - t
            h_web = H_final - 2 * t

        R = np.array(rects, dtype=float)
        b = R[:, 0]
        h = R[:, 1]
        yb = R[:, 2]
        A = b * h
        yc = yb + h / 2
        ybar[i] = np.sum(A * yc) / np.sum(A)
        I[i] = np.sum(b * h**3 / 12 + A * (yc - ybar[i])**2)

        Qc = 0.0
        for r in range(len(b)):
            bottom_edge = yb[r]
            top_edge = min(yb[r] + h[r], ybar[i])
            if top_edge > bottom_edge:
                Qc += b[r] * (top_edge - bottom_edge) * (ybar[i] - (bottom_edge + top_edge) / 2)
        Q_cent[i] = Qc
        Q_glue[i] = A[0] * (yc[0] - ybar[i])

        ytop[i] = H - ybar[i]
        b3[i] = web_top - ybar[i]

        if x[i] >= L:
            a = L - np.max(dia_pos[dia_pos < L])
        else:
            a = np.min(dia_pos[dia_pos > x[i]]) - np.max(dia_pos[dia_pos <= x[i]])

        sigma_buck1[i] = 4 * K * (t_flange / b1)**2
        sigma_buck2[i] = 0.425 * K * (t / b2)**2
        sigma_buck3[i] = 6 * K * (t / b3[i])**2
        tau_buck[i] = 5 * K * ((t / h_web)**2 + (t / a)**2)

    sigma_top = M * ytop / I
    sigma_bot = M * ybar / I
    sigma_web = M * b3 / I
    tau_cent = V * Q_cent / (I * 2 * t)
    tau_glue = V * Q_glue / (I * b_glue)

    FOS = np.array([sig_t / (sigma_bot + e),
                    sig_c / (sigma_top + e),
                    sigma_buck1 / (sigma_top + e),
                    sigma_buck2 / (sigma_top + e),
                    sigma_buck3 / (sigma_web + e),
                    tau_m / (tau_cent + e),
                    tau_g / (tau_glue + e),
                    tau_buck / (tau_cent + e)])

    print("\n================================================================")
    print(f"{analysis_name}  (train = {W:.0f} N)")
    print("================================================================")
    iV = int(np.argmax(V))
    iM = int(np.argmax(M))
    V_max = V[iV]
    M_max = M[iM]
    print(f"V_max = {V_max:.2f} N at x = {x[iV]:.0f} mm")
    print(f"M_max = {M_max:.0f} N*mm at x = {x[iM]:.0f} mm")
    print(f"Section at support (x = 0): ybar = {ybar[0]:.2f} mm, I = {I[0]:.0f} mm^4, "
          f"Q_cent = {Q_cent[0]:.0f} mm^3, Q_glue = {Q_glue[0]:.0f} mm^3")
    print(f"Section at midspan (x = 600): ybar = {ybar[600]:.2f} mm, I = {I[600]:.0f} mm^4, "
          f"Q_cent = {Q_cent[600]:.0f} mm^3, Q_glue = {Q_glue[600]:.0f} mm^3")
    print(f"Capacities (MPa) at midspan: buck1 = {sigma_buck1[600]:.2f}, buck2 = {sigma_buck2[600]:.2f}, "
          f"buck3 = {sigma_buck3[600]:.2f}, tau_buck = {tau_buck[600]:.3f}")

    fos_min = FOS.min(axis=1)
    i_min = FOS.argmin(axis=1)
    print(f"\n{'Failure mode':30s} {'min FOS':>8s} {'at x (mm)':>10s}")
    for k in range(8):
        print(f"{mode_names[k]:30s} {fos_min[k]:8.3f} {x[i_min[k]]:10.0f}")
    gov_mode = int(np.argmin(fos_min))
    gov_fos = fos_min[gov_mode]
    print(f"\nGoverning: {mode_names[gov_mode]}, FOS = {gov_fos:.3f}  ->  "
          f"predicted failure load = {gov_fos * W:.0f} N")

    plt.figure()
    plt.plot(x, V, "k", linewidth=2)
    plt.plot(x, FOS[5] * V, "r")
    plt.plot(x, FOS[6] * V, "b")
    plt.plot(x, FOS[7] * V, "g")
    plt.ylim(0, 3 * FOS[5].min() * V_max)
    plt.grid(True)
    plt.title(analysis_name + ": shear capacity")
    plt.xlabel("x (mm)")
    plt.ylabel("V (N)")
    plt.legend(["Shear force envelope", "Matboard shear", "Glue shear", "Shear buckling"])
    plt.savefig(file_tag + "_shear.png", dpi=150)

    inside = slice(1, N - 1)
    plt.figure()
    plt.plot(x, M, "k", linewidth=2)
    plt.plot(x[inside], FOS[0, inside] * M[inside], "r")
    plt.plot(x[inside], FOS[1, inside] * M[inside], "b")
    plt.plot(x[inside], FOS[2, inside] * M[inside], "g")
    plt.plot(x[inside], FOS[3, inside] * M[inside], "m")
    plt.plot(x[inside], FOS[4, inside] * M[inside], "c")
    plt.ylim(0, 2.5 * fos_min[:5].min() * M_max)
    plt.grid(True)
    plt.title(analysis_name + ": moment capacity")
    plt.xlabel("x (mm)")
    plt.ylabel("M (N*mm)")
    plt.legend(["Bending moment envelope", "Flexural tension", "Flexural compression",
                "Deck buckling, between webs", "Deck buckling, tips", "Web buckling"])
    plt.savefig(file_tag + "_moment.png", dpi=150)

g_per_area = 750 / (813 * 1016)
bridge_length = 1260
u_piece_width = 2 * tab_width + 2 * 117.5 + web_spacing
piece_area = np.array([bridge_length * 100,
                       bridge_length * u_piece_width,
                       (L - 2 * layer_starts[0]) * 62.5 - 64 * 20,
                       (L - 2 * layer_starts[1]) * 62.5,
                       6 * 82.5 * 117.5 + 82.5 * 116.2 + 3 * 82.5 * 114.9 + 80 * 114.9,
                       2 * (98.73 + 98.73 + 27.46) * plate_height + 60 * 60])
piece_names = ["Deck", "U-piece (webs, bottom, tabs)", "2nd deck layer",
               "3rd deck layer", "Diaphragms", "Splice plates"]
piece_mass = piece_area * g_per_area
total_mass = piece_mass.sum()
bridge_weight = total_mass / 1000 * 9.81

print("\n================================================================")
print("Final design - mass and strength-to-weight")
print("================================================================")
for k in range(len(piece_names)):
    print(f"{piece_names[k]:30s} {piece_mass[k]:6.1f} g  ({100 * piece_mass[k] / total_mass:4.1f}%)")
print(f"Total mass = {total_mass:.0f} g  (weight = {bridge_weight:.2f} N), "
      f"uses {100 * piece_area.sum() / (813 * 1016):.0f}% of the sheet area")
print(f"Strength-to-weight = {gov_fos * W:.0f} N / {bridge_weight:.2f} N = {gov_fos * W / bridge_weight:.0f}")
