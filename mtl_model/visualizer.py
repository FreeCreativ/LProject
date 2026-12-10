import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from matplotlib.patches import Patch


def _colorize_mask(mask, color_map):
    """Converts an integer [H, W] mask into an RGBA overlay image."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for class_id, rgb in color_map.items():
        rgba[mask == class_id] = (*rgb, 0.45)  # 45% opacity overlay
    return rgba


@torch.no_grad()
def visualize_patient_prediction(model, study, device, img_size=(256, 256), threshold=0.5, save_path=None):
    """
    Runs inference on a single patient study dict and plots:
    - Sagittal MRI + predicted L3-L4, L4-L5, L5-S1 mask overlay
    - All 3 Axial MRIs + predicted Disc & Spinal Canal mask overlays
    - Predicted vs. Ground-Truth pathology probabilities per level
    """
    model.eval()

    def load_disp_and_tensor(p):
        im = Image.open(p).convert("L").resize(img_size, Image.Resampling.BILINEAR)
        arr = np.array(im, dtype=np.float32)
        norm = (arr - arr.mean()) / (arr.std() + 1e-8)
        return arr, norm

    sag_disp, sag_norm = load_disp_and_tensor(study["sag_img"])
    ax_disps, ax_norms = zip(*[load_disp_and_tensor(p) for p in study["ax_imgs"]])

    sag_t = torch.from_numpy(sag_norm).unsqueeze(0).unsqueeze(0).to(device)
    ax_t = torch.from_numpy(np.stack(ax_norms, axis=0)).unsqueeze(0).to(device)

    sag_logits, ax_logits, path_logits = model(sag_t, ax_t)
    pred_sag_mask = torch.argmax(sag_logits, dim=1).squeeze(0).cpu().numpy()
    pred_ax_masks = torch.argmax(ax_logits, dim=2).squeeze(0).cpu().numpy()
    probs = torch.sigmoid(path_logits).squeeze(0).cpu().numpy()

    # Color maps (R, G, B in 0..1)
    sag_colors = {
        1: (1.0, 0.2, 0.2),  # Red: L3-L4
        2: (0.2, 0.9, 0.2),  # Green: L4-L5
        3: (0.2, 0.5, 1.0),  # Blue: L5-S1
    }
    ax_colors = {
        1: (1.0, 0.8, 0.1),  # Yellow: Intervertebral Disc
        2: (0.1, 0.9, 0.9),  # Cyan: Spinal Canal / Thecal Sac
    }

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(f"Patient ID: {study['patient_id']} — Multi-View Segmentation & Pathology Report", fontsize=13,
                 fontweight="bold")

    # Panel 1: Sagittal View + Overlay
    axes[0].imshow(sag_disp, cmap="gray")
    axes[0].imshow(_colorize_mask(pred_sag_mask, sag_colors))
    axes[0].set_title("Sagittal View (L3-S1)")
    axes[0].axis("off")
    axes[0].legend(
        handles=[
            Patch(color=sag_colors[1], label="L3-L4"),
            Patch(color=sag_colors[2], label="L4-L5"),
            Patch(color=sag_colors[3], label="L5-S1"),
        ],
        loc="lower right", fontsize=8
    )

    # Panels 2–4: Axial Views (L3-L4, L4-L5, L5-S1) + Disorder Readout
    levels = ["L3-L4", "L4-L5", "L5-S1"]
    disorders = ["Herniation", "LSS", "Bulge"]
    gt_labels = study["labels"]

    for i, lvl in enumerate(levels):
        ax = axes[i + 1]
        ax.imshow(ax_disps[i], cmap="gray")
        ax.imshow(_colorize_mask(pred_ax_masks[i], ax_colors))
        ax.axis("off")

        # Format predicted probabilities vs ground truth in subplot title
        lines = [f"Axial {lvl}"]
        for j, d_name in enumerate(disorders):
            p_val = probs[i, j]
            flag = "POS" if p_val >= threshold else "neg"
            gt_flag = "POS" if gt_labels[i, j] == 1 else "neg"
            lines.append(f"{d_name}: {p_val:.2f} [{flag}] (GT: {gt_flag})")

        ax.set_title("\n".join(lines), fontsize=9.5)

    axes[3].legend(
        handles=[
            Patch(color=ax_colors[1], label="Disc"),
            Patch(color=ax_colors[2], label="Spinal Canal"),
        ],
        loc="lower right", fontsize=8
    )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
