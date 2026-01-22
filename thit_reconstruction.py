"""
2D Reconstruction from TCluster pre-computed clusters

Using pre-computed clusters from TCluster tree in ROOT file.

Usage: python thit_reconstruction.py <rootfile> [tree_name]
  rootfile  - path to ROOT file
  tree_name - optional, defaults to TCluster;2
"""

import sys
import os
import uproot
import awkward as ak
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# =========================
# Config
# =========================

if len(sys.argv) < 2:
    print("Usage: python thit_reconstruction.py <rootfile> [tree_name]")
    print("Example: python thit_reconstruction.py output20250506atnov8_dataTree01.root")
    sys.exit(1)

ROOTFILE = sys.argv[1]
TCLUSTER_TREE = sys.argv[2] if len(sys.argv) > 2 else "TCluster;2"

TRACKER_IDS = [0, 1, 2, 3]

# Histogram settings
XRANGE = (-50.0, 50.0)
YRANGE = (-50.0, 50.0)
NBINS = 50

# =========================
# Load TCluster DATA
# =========================

def load_tcluster_data():
    """Load pre-computed cluster data from TCluster tree."""
    print("\nLoading TCluster data...")
    f = uproot.open(ROOTFILE)
    tree = f[TCLUSTER_TREE]

    cl_evtID = tree['evtID'].array()
    cl_detID = tree['detID'].array()
    cl_planeID = tree['planeID'].array()
    cl_posX = tree['clustPosX'].array()
    cl_posY = tree['clustPosY'].array()
    cl_adc = tree['clustADCs'].array()

    print(f"Loaded {len(cl_evtID)} events")

    return cl_evtID, cl_detID, cl_planeID, cl_posX, cl_posY, cl_adc

# =========================
# Reconstruct 2D positions
# =========================

def reconstruct_from_tcluster():
    """Reconstruct 2D positions from TCluster data."""
    print(f"\n{'='*70}")
    print(f"TCluster RECONSTRUCTION")
    print(f"{'='*70}")

    # Load data
    cl_evtID, cl_detID, cl_planeID, cl_posX, cl_posY, cl_adc = load_tcluster_data()

    # Flatten for analysis
    flat_det = ak.to_numpy(ak.flatten(cl_detID))
    flat_plane = ak.to_numpy(ak.flatten(cl_planeID))
    flat_posX = ak.to_numpy(ak.flatten(cl_posX))
    flat_posY = ak.to_numpy(ak.flatten(cl_posY))
    flat_adc = ak.to_numpy(ak.flatten(cl_adc))

    # Get event indices for each cluster
    event_indices = []
    for evt_idx in range(len(cl_evtID)):
        n_clusters = len(cl_detID[evt_idx])
        event_indices.extend([evt_idx] * n_clusters)
    event_indices = np.array(event_indices)

    print(f"Total clusters: {len(flat_det)}")

    # Reconstruct 2D positions by pairing clusters from plane 0 and plane 1
    detector_2d = {d: {'X': [], 'Y': []} for d in TRACKER_IDS}

    print("\nReconstructing 2D positions...")
    for D in TRACKER_IDS:
        det_mask = (flat_det == D)

        # Plane 0 -> Y position (narrow beam direction)
        p0_mask = det_mask & (flat_plane == 0)
        # Plane 1 -> X position (wide direction)
        p1_mask = det_mask & (flat_plane == 1)

        # Find events with clusters in both planes
        p0_events = set(event_indices[p0_mask])
        p1_events = set(event_indices[p1_mask])
        both_events = p0_events & p1_events

        for evt in both_events:
            evt_p0_mask = p0_mask & (event_indices == evt)
            evt_p1_mask = p1_mask & (event_indices == evt)

            p0_idx = np.where(evt_p0_mask)[0]
            p1_idx = np.where(evt_p1_mask)[0]

            if len(p0_idx) > 0 and len(p1_idx) > 0:
                # Select cluster with highest ADC from each plane
                best_p0 = p0_idx[np.argmax(flat_adc[p0_idx])]
                best_p1 = p1_idx[np.argmax(flat_adc[p1_idx])]

                # Coordinate mapping:
                # - X (wide) = clustPosY from plane 1
                # - Y (narrow beam) = clustPosX from plane 0
                x_mm = flat_posY[best_p1]
                y_mm = flat_posX[best_p0]

                detector_2d[D]['X'].append(x_mm)
                detector_2d[D]['Y'].append(y_mm)

        print(f"  Det {D}: {len(detector_2d[D]['X'])} 2D points")

    # Convert to numpy and center
    for det in TRACKER_IDS:
        X = np.array(detector_2d[det]['X'])
        Y = np.array(detector_2d[det]['Y'])
        if len(X) > 0:
            X = X - np.mean(X)
            Y = Y - np.mean(Y)
        detector_2d[det]['X'] = X
        detector_2d[det]['Y'] = Y

    # Statistics
    print("\nReconstruction Results:")
    for det in TRACKER_IDS:
        X = detector_2d[det]['X']
        Y = detector_2d[det]['Y']
        n = len(X)
        if n > 0:
            print(f"  Det {det}: {n:5d} 2D points")
            print(f"           X: mean={X.mean():6.2f}mm, std={X.std():5.2f}mm")
            print(f"           Y: mean={Y.mean():6.2f}mm, std={Y.std():5.2f}mm")

    return detector_2d

# =========================
# Plotting
# =========================

def gaussian(x, A, mu, sigma):
    """Gaussian function for fitting."""
    return A * np.exp(-(x - mu)**2 / (2 * sigma**2))

def plot_results(detector_2d):
    """Generate all three figures: left (2D), middle (X dist), right (Y dist with fit)."""
    base_name = os.path.splitext(os.path.basename(ROOTFILE))[0]

    # Left: 2D Hitmap
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    # First pass: compute all histograms and find global max
    histograms = {}
    global_max = 0
    for det in TRACKER_IDS:
        X = detector_2d[det]['X']
        Y = detector_2d[det]['Y']
        if len(X) > 0:
            H, xedges, yedges = np.histogram2d(X, Y, bins=NBINS, range=[XRANGE, YRANGE])
            histograms[det] = (H, xedges, yedges)
            global_max = max(global_max, H.max())
        else:
            histograms[det] = None

    # Second pass: plot with global color scale
    for i, det in enumerate(TRACKER_IDS):
        ax = axs[i // 2, i % 2]
        X = detector_2d[det]['X']
        Y = detector_2d[det]['Y']
        n_points = len(X)

        if histograms[det] is not None:
            H, xedges, yedges = histograms[det]
            im = ax.imshow(H.T, extent=[XRANGE[0], XRANGE[1], YRANGE[0], YRANGE[1]],
                          origin='lower', aspect='auto', cmap='viridis', interpolation='nearest',
                          vmin=0, vmax=global_max)
            fig.colorbar(im, ax=ax, label='Counts')

        ax.set_title(f'Det {det}: 2D Hit Position ({n_points} points)')
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        ax.set_xlim(XRANGE)
        ax.set_ylim(YRANGE)

    plt.tight_layout()
    filename_left = f'fig5_left_{base_name}.png'
    plt.savefig(filename_left, dpi=150, bbox_inches='tight')
    print(f"Saved: {filename_left}")
    plt.close()

    # Middle: X Distribution
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    for i, det in enumerate(TRACKER_IDS):
        ax = axs[i // 2, i % 2]
        X = detector_2d[det]['X']

        if len(X) > 0:
            ax.hist(X, bins=NBINS, range=XRANGE, color='red', alpha=0.7, edgecolor='darkred')

        ax.set_title(f'Det {det}: X Distribution')
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('Counts')
        ax.set_xlim(XRANGE)

    plt.tight_layout()
    filename_middle = f'fig5_middle_{base_name}.png'
    plt.savefig(filename_middle, dpi=150, bbox_inches='tight')
    print(f"Saved: {filename_middle}")
    plt.close()

    # Right: Y Distribution with Gaussian Fit
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    for i, det in enumerate(TRACKER_IDS):
        ax = axs[i // 2, i % 2]
        Y = detector_2d[det]['Y']

        if len(Y) > 0:
            counts, bins, _ = ax.hist(Y, bins=NBINS, range=YRANGE, color='lightblue',
                                       alpha=0.7, edgecolor='blue', label='Data')

            # Fit Gaussian
            bin_centers = (bins[:-1] + bins[1:]) / 2
            try:
                p0 = [counts.max(), np.mean(Y), np.std(Y)]
                popt, _ = curve_fit(gaussian, bin_centers, counts, p0=p0, maxfev=5000)

                x_fit = np.linspace(YRANGE[0], YRANGE[1], 200)
                ax.plot(x_fit, gaussian(x_fit, *popt), 'r-', linewidth=2, label='Gaussian fit')

                ax.text(0.95, 0.95, f'Mean: {popt[1]:.2f} mm\nSigma: {abs(popt[2]):.2f} mm',
                       transform=ax.transAxes, fontsize=10, verticalalignment='top',
                       horizontalalignment='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                ax.legend(loc='upper left')
            except Exception as e:
                print(f"  Det {det}: Gaussian fit failed - {e}")

        ax.set_title(f'Det {det}: Y Distribution')
        ax.set_xlabel('y (mm)')
        ax.set_ylabel('Counts')
        ax.set_xlim(YRANGE)

    plt.tight_layout()
    filename_right = f'fig5_right_{base_name}.png'
    plt.savefig(filename_right, dpi=150, bbox_inches='tight')
    print(f"Saved: {filename_right}")
    plt.close()

# =========================
# Main
# =========================

if __name__ == "__main__":
    data = reconstruct_from_tcluster()
    plot_results(data)

    print("\n" + "="*70)
    print("DONE")
    print("="*70)
