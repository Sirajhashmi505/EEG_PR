import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from scipy.interpolate import griddata

# -----------------------------------------------------------
# 1. Define EEG electrode coordinates (approximate 10-20 system)
# -----------------------------------------------------------
electrodes = {
    'Fp1': (-0.3,  0.9), 'Fp2': (0.3,  0.9),
    'F7':  (-0.7,  0.5), 'F8':  (0.7,  0.5),
    'F3':  (-0.4,  0.6), 'F4':  (0.4,  0.6),
    'C3':  (-0.4,  0.0), 'C4':  (0.4,  0.0),
    'P3':  (-0.4, -0.5), 'P4':  (0.4, -0.5),
    'O1':  (-0.3, -0.9), 'O2':  (0.3, -0.9),
    'Fz':  (0.0,  0.7), 'Cz':  (0.0, 0.0), 'Pz':  (0.0, -0.6)
}

nodes = list(electrodes.keys())
coords = np.array([electrodes[n] for n in nodes])

# -----------------------------------------------------------
# 2. Build adjacency matrix using Gaussian kernel
# -----------------------------------------------------------
dist = cdist(coords, coords, 'euclidean')
sigma = np.mean(dist)
W = np.exp(-dist**2 / (2 * sigma**2))
np.fill_diagonal(W, 0)

# -----------------------------------------------------------
# 3. Normalized graph Laplacian
# -----------------------------------------------------------
D = np.diag(W.sum(axis=1))
L = D - W
D_inv_sqrt = np.diag(1.0 / np.sqrt(W.sum(axis=1)))
L_norm = D_inv_sqrt @ L @ D_inv_sqrt

# -----------------------------------------------------------
# 4. Compute first 6 eigenvectors (graph harmonics)
# -----------------------------------------------------------
eigvals, eigvecs = eigh(L_norm)
u = eigvecs[:, :6]

# -----------------------------------------------------------
# 5. Helper: Draw head outline, nose, and ears
# -----------------------------------------------------------
def draw_head(ax):
    # Head circle
    head = plt.Circle((0, 0), 1.02, color='k', fill=False, lw=2)
    ax.add_artist(head)
    # Nose
    ax.plot([0, 0.08, -0.08, 0], [1.0, 1.1, 1.1, 1.0], color='k', lw=2)
    # Ears
    ax.plot([1.0, 1.07, 1.0], [0.2, 0.0, -0.2], color='k', lw=2)
    ax.plot([-1.0, -1.07, -1.0], [0.2, 0.0, -0.2], color='k', lw=2)

# -----------------------------------------------------------
# 6. Create interpolated scalp maps
# -----------------------------------------------------------
grid_x, grid_y = np.mgrid[-1:1:200j, -1:1:200j]

fig, axes = plt.subplots(2, 3, figsize=(12, 8), facecolor='white')
fig.suptitle("Graph Harmonics $u_1$ to $u_6$ on the Scalp", fontsize=16, weight='bold')

for i, ax in enumerate(axes.flat):
    # Interpolate harmonic values to grid
    zi = griddata(coords, u[:, i], (grid_x, grid_y), method='cubic', fill_value=np.nan)

    # Mask outside the head circle
    mask = grid_x**2 + grid_y**2 <= 1.0
    zi_masked = np.where(mask, zi, np.nan)

    im = ax.imshow(zi_masked.T, extent=(-1, 1, -1, 1), origin='lower',
                   cmap='RdBu_r', vmin=-np.nanmax(abs(zi)), vmax=np.nanmax(abs(zi)))

    # Draw head and electrodes
    draw_head(ax)
    ax.scatter(coords[:, 0], coords[:, 1], s=60, color='k', edgecolor='white', zorder=3)
    for name, (x, y) in electrodes.items():
        ax.text(x, y + 0.05, name, fontsize=8, ha='center', color='k', weight='bold')

    ax.set_title(f"$u_{i+1}$ (λ={eigvals[i]:.3f})", fontsize=12)
    ax.axis('off')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.95])

# 🔽 Save the figure
plt.savefig("graph_harmonics_scalp_smooth.png", dpi=400, bbox_inches='tight')
print("✅ Saved as 'graph_harmonics_scalp_smooth.png'")

plt.show()
