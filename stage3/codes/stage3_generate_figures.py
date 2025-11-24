"""
Stage 3: Generate Fig 3 Schematics for Paper

Generates:
- Fig 3A: Transformer Architecture Schematic
- Fig 3B: Training Paradigms Schematic
- Fig 3C: Multi-task Heads Schematic
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE3_DIR = PROJECT_ROOT / "stage3"
FIGURES_DIR = STAGE3_DIR / "figures"

# Ensure figures dir exists
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Paper style settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.0


def create_fig3a_transformer_architecture():
    """
    Fig 3A: Transformer Architecture Schematic

    Shows: Input ECG → Patch Embedding → Transformer Encoder → Multi-task Heads
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(5, 11.5, 'ECG Transformer Architecture', ha='center', va='top',
           fontsize=13, fontweight='bold')

    # Colors
    color_input = '#E8F4F8'
    color_encoder = '#B3D9E6'
    color_head = '#FFE5B4'

    y_pos = 10

    # 1. Input ECG
    box = FancyBboxPatch((0.5, y_pos-0.8), 9, 0.8, boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color_input, linewidth=1.5)
    ax.add_patch(box)
    ax.text(5, y_pos-0.4, '12-lead ECG (12 × 2500)', ha='center', va='center',
           fontsize=10)

    # Arrow
    ax.arrow(5, y_pos-0.8, 0, -0.4, head_width=0.3, head_length=0.2,
            fc='black', ec='black')

    y_pos -= 1.5

    # 2. Patch Embedding
    box = FancyBboxPatch((1.5, y_pos-0.8), 7, 0.8, boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color_encoder, linewidth=1.5)
    ax.add_patch(box)
    ax.text(5, y_pos-0.4, 'Patch Embedding (Conv1D)', ha='center', va='center',
           fontsize=10)
    ax.text(5, y_pos-0.7, 'patch_size=50, stride=25', ha='center', va='center',
           fontsize=8, style='italic')

    # Arrow
    ax.arrow(5, y_pos-0.8, 0, -0.4, head_width=0.3, head_length=0.2,
            fc='black', ec='black')

    y_pos -= 1.5

    # 3. Positional Encoding
    box = FancyBboxPatch((1.5, y_pos-0.6), 7, 0.6, boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color_encoder, linewidth=1.5)
    ax.add_patch(box)
    ax.text(5, y_pos-0.3, 'Positional Encoding', ha='center', va='center',
           fontsize=10)

    # Arrow
    ax.arrow(5, y_pos-0.6, 0, -0.4, head_width=0.3, head_length=0.2,
            fc='black', ec='black')

    y_pos -= 1.3

    # 4. Transformer Encoder (multiple layers)
    for i in range(3):
        alpha = 1.0 - i*0.25
        offset = i * 0.15
        box = FancyBboxPatch((1.5+offset, y_pos-1.2+offset), 7-offset*2, 1.2,
                           boxstyle="round,pad=0.05",
                           edgecolor='black', facecolor=color_encoder,
                           linewidth=1.5, alpha=alpha)
        ax.add_patch(box)

    ax.text(5, y_pos-0.6, 'Transformer Encoder', ha='center', va='center',
           fontsize=10, fontweight='bold')
    ax.text(5, y_pos-0.9, '6 layers, 8 heads, d_model=256', ha='center', va='center',
           fontsize=8, style='italic')

    # Arrow
    ax.arrow(5, y_pos-1.2, 0, -0.4, head_width=0.3, head_length=0.2,
            fc='black', ec='black')

    y_pos -= 2.0

    # 5. Global Pooling
    box = FancyBboxPatch((2, y_pos-0.6), 6, 0.6, boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color_encoder, linewidth=1.5)
    ax.add_patch(box)
    ax.text(5, y_pos-0.3, 'Global Pooling (Mean)', ha='center', va='center',
           fontsize=10)

    # Arrow
    ax.arrow(5, y_pos-0.6, 0, -0.4, head_width=0.3, head_length=0.2,
            fc='black', ec='black')

    y_pos -= 1.3

    # 6. Multi-task Heads (3 parallel heads)
    head_width = 2.5
    head_spacing = 0.3

    # SHD head
    x_shd = 1
    box = FancyBboxPatch((x_shd, y_pos-1.0), head_width, 1.0,
                         boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color_head, linewidth=1.5)
    ax.add_patch(box)
    ax.text(x_shd+head_width/2, y_pos-0.3, 'SHD Head', ha='center', va='center',
           fontsize=9, fontweight='bold')
    ax.text(x_shd+head_width/2, y_pos-0.6, 'MI, LVH, BBB', ha='center', va='center',
           fontsize=7)
    ax.text(x_shd+head_width/2, y_pos-0.85, 'CD, STTC', ha='center', va='center',
           fontsize=7)

    # Arrow to SHD
    ax.arrow(4, y_pos+0.4, x_shd+head_width/2-4, -0.35, head_width=0.2, head_length=0.15,
            fc='black', ec='black', linestyle='--')

    # VA head
    x_va = x_shd + head_width + head_spacing
    box = FancyBboxPatch((x_va, y_pos-1.0), head_width, 1.0,
                         boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color_head, linewidth=1.5)
    ax.add_patch(box)
    ax.text(x_va+head_width/2, y_pos-0.3, 'VA Head', ha='center', va='center',
           fontsize=9, fontweight='bold')
    ax.text(x_va+head_width/2, y_pos-0.6, 'PRESENT', ha='center', va='center',
           fontsize=7)
    ax.text(x_va+head_width/2, y_pos-0.85, 'VT, VF, PVC', ha='center', va='center',
           fontsize=7)

    # Arrow to VA
    ax.arrow(5, y_pos+0.4, x_va+head_width/2-5, -0.35, head_width=0.2, head_length=0.15,
            fc='black', ec='black', linestyle='--')

    # Rhythm head
    x_rhythm = x_va + head_width + head_spacing
    box = FancyBboxPatch((x_rhythm, y_pos-1.0), head_width, 1.0,
                         boxstyle="round,pad=0.05",
                         edgecolor='black', facecolor=color_head, linewidth=1.5)
    ax.add_patch(box)
    ax.text(x_rhythm+head_width/2, y_pos-0.3, 'Rhythm Head', ha='center', va='center',
           fontsize=9, fontweight='bold')
    ax.text(x_rhythm+head_width/2, y_pos-0.6, 'AF, AFL', ha='center', va='center',
           fontsize=7)
    ax.text(x_rhythm+head_width/2, y_pos-0.85, 'Sinus, Brady', ha='center', va='center',
           fontsize=7)

    # Arrow to Rhythm
    ax.arrow(6, y_pos+0.4, x_rhythm+head_width/2-6, -0.35, head_width=0.2, head_length=0.15,
            fc='black', ec='black', linestyle='--')

    plt.tight_layout()
    fig_path = FIGURES_DIR / "Fig3_A_Transformer_Architecture_for_paper.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Created: {fig_path}")


def create_fig3b_training_paradigms():
    """
    Fig 3B: Training Paradigms Schematic

    Shows: Single-domain, Pooled, AdaBN, DANN, LODO
    """
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))

    paradigms = [
        'Single-domain ERM',
        'Pooled ERM',
        'Pooled + AdaBN',
        'DANN'
    ]

    for idx, (ax, paradigm) in enumerate(zip(axes, paradigms)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        ax.set_title(paradigm, fontsize=11, fontweight='bold', pad=10)

        if paradigm == 'Single-domain ERM':
            # Single center → Model
            box1 = FancyBboxPatch((1, 7), 3, 1.5, boxstyle="round,pad=0.1",
                                 edgecolor='#4472C4', facecolor='#E8F4F8', linewidth=2)
            ax.add_patch(box1)
            ax.text(2.5, 7.75, 'Center A', ha='center', va='center', fontsize=9)

            ax.arrow(2.5, 7, 0, -1.5, head_width=0.4, head_length=0.3,
                    fc='black', ec='black', linewidth=1.5)

            box2 = FancyBboxPatch((1, 3), 3, 2, boxstyle="round,pad=0.1",
                                 edgecolor='black', facecolor='#FFE5B4', linewidth=2)
            ax.add_patch(box2)
            ax.text(2.5, 4, 'Model A', ha='center', va='center', fontsize=9, fontweight='bold')

        elif paradigm == 'Pooled ERM':
            # Multiple centers → Shared model
            centers = ['A', 'B', 'C', 'D']
            x_positions = [0.5, 3, 5.5, 8]
            for x, center in zip(x_positions, centers):
                box = FancyBboxPatch((x, 7), 1.5, 1.5, boxstyle="round,pad=0.05",
                                   edgecolor='#4472C4', facecolor='#E8F4F8', linewidth=1.5)
                ax.add_patch(box)
                ax.text(x+0.75, 7.75, f'C{center}', ha='center', va='center', fontsize=8)

                ax.arrow(x+0.75, 7, 0, -1.2, head_width=0.3, head_length=0.2,
                        fc='black', ec='black', linewidth=1.0)

            box2 = FancyBboxPatch((2, 3), 6, 2, boxstyle="round,pad=0.1",
                                 edgecolor='black', facecolor='#FFE5B4', linewidth=2)
            ax.add_patch(box2)
            ax.text(5, 4, 'Shared Model', ha='center', va='center',
                   fontsize=9, fontweight='bold')

        elif paradigm == 'Pooled + AdaBN':
            # Multiple centers → Model with AdaBN
            centers = ['A', 'B', 'C', 'D']
            x_positions = [0.5, 3, 5.5, 8]
            for x, center in zip(x_positions, centers):
                box = FancyBboxPatch((x, 7), 1.5, 1.5, boxstyle="round,pad=0.05",
                                   edgecolor='#4472C4', facecolor='#E8F4F8', linewidth=1.5)
                ax.add_patch(box)
                ax.text(x+0.75, 7.75, f'C{center}', ha='center', va='center', fontsize=8)

                ax.arrow(x+0.75, 7, 0, -1.2, head_width=0.3, head_length=0.2,
                        fc='black', ec='black', linewidth=1.0)

            box2 = FancyBboxPatch((2, 3), 6, 2, boxstyle="round,pad=0.1",
                                 edgecolor='black', facecolor='#FFE5B4', linewidth=2)
            ax.add_patch(box2)
            ax.text(5, 4.3, 'Shared Model', ha='center', va='center',
                   fontsize=9, fontweight='bold')
            ax.text(5, 3.7, '+ AdaBN', ha='center', va='center',
                   fontsize=8, style='italic', color='#C00000')

        elif paradigm == 'DANN':
            # Multiple centers → Model with domain classifier
            centers = ['A', 'B', 'C', 'D']
            x_positions = [0.5, 3, 5.5, 8]
            for x, center in zip(x_positions, centers):
                box = FancyBboxPatch((x, 7), 1.5, 1.5, boxstyle="round,pad=0.05",
                                   edgecolor='#4472C4', facecolor='#E8F4F8', linewidth=1.5)
                ax.add_patch(box)
                ax.text(x+0.75, 7.75, f'C{center}', ha='center', va='center', fontsize=8)

                ax.arrow(x+0.75, 7, 0, -1.2, head_width=0.3, head_length=0.2,
                        fc='black', ec='black', linewidth=1.0)

            # Model
            box2 = FancyBboxPatch((2, 4.5), 6, 1.3, boxstyle="round,pad=0.1",
                                 edgecolor='black', facecolor='#FFE5B4', linewidth=2)
            ax.add_patch(box2)
            ax.text(5, 5.15, 'Task Model', ha='center', va='center',
                   fontsize=9, fontweight='bold')

            # Domain classifier
            box3 = FancyBboxPatch((2, 2.5), 6, 1.3, boxstyle="round,pad=0.1",
                                 edgecolor='#C00000', facecolor='#FFD9D9', linewidth=2)
            ax.add_patch(box3)
            ax.text(5, 3.15, 'Domain Classifier', ha='center', va='center',
                   fontsize=8, fontweight='bold', color='#C00000')
            ax.text(5, 2.75, '(Gradient Reversal)', ha='center', va='center',
                   fontsize=7, style='italic')

            # Arrow between
            ax.arrow(5, 4.5, 0, -0.5, head_width=0.4, head_length=0.2,
                    fc='#C00000', ec='#C00000', linewidth=1.5, linestyle='--')

    plt.tight_layout()
    fig_path = FIGURES_DIR / "Fig3_B_Training_Paradigms_for_paper.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Created: {fig_path}")


def create_fig3c_multitask_heads():
    """
    Fig 3C: Multi-task Output Structure

    Shows shared encoder feeding multiple task heads
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(5, 9.5, 'Multi-Task Output Structure', ha='center', va='top',
           fontsize=12, fontweight='bold')

    # Shared encoder
    box_encoder = FancyBboxPatch((2, 6), 6, 2, boxstyle="round,pad=0.1",
                                edgecolor='black', facecolor='#B3D9E6', linewidth=2)
    ax.add_patch(box_encoder)
    ax.text(5, 7, 'Shared Encoder', ha='center', va='center',
           fontsize=11, fontweight='bold')
    ax.text(5, 6.5, '(Transformer / ResNet / CNN-BiLSTM)', ha='center', va='center',
           fontsize=8, style='italic')

    # Representation
    ax.text(5, 5.7, 'Features (d=256)', ha='center', va='center',
           fontsize=9, style='italic')

    # Arrows to heads
    y_heads = 3.5
    head_width = 2.5

    # SHD head
    x_shd = 1
    ax.arrow(4, 6, x_shd+head_width/2-4, -1.8, head_width=0.3, head_length=0.2,
            fc='black', ec='black', linewidth=1.5)

    box_shd = FancyBboxPatch((x_shd, y_heads-1), head_width, 1.8,
                            boxstyle="round,pad=0.1",
                            edgecolor='#4472C4', facecolor='#E8F4F8', linewidth=2)
    ax.add_patch(box_shd)
    ax.text(x_shd+head_width/2, y_heads+0.5, 'SHD Head', ha='center', va='center',
           fontsize=10, fontweight='bold')
    ax.text(x_shd+head_width/2, y_heads+0.1, '(Multi-label)', ha='center', va='center',
           fontsize=7, style='italic')
    ax.text(x_shd+head_width/2, y_heads-0.3, 'MI, LVH', ha='center', va='center',
           fontsize=8)
    ax.text(x_shd+head_width/2, y_heads-0.6, 'BBB, CD', ha='center', va='center',
           fontsize=8)
    ax.text(x_shd+head_width/2, y_heads-0.9, 'STTC', ha='center', va='center',
           fontsize=8)

    # VA head
    x_va = 3.75
    ax.arrow(5, 6, x_va+head_width/2-5, -1.8, head_width=0.3, head_length=0.2,
            fc='black', ec='black', linewidth=1.5)

    box_va = FancyBboxPatch((x_va, y_heads-1), head_width, 1.8,
                           boxstyle="round,pad=0.1",
                           edgecolor='#FFC000', facecolor='#FFF4CC', linewidth=2)
    ax.add_patch(box_va)
    ax.text(x_va+head_width/2, y_heads+0.5, 'VA Head', ha='center', va='center',
           fontsize=10, fontweight='bold')
    ax.text(x_va+head_width/2, y_heads+0.1, '(Multi-label)', ha='center', va='center',
           fontsize=7, style='italic')
    ax.text(x_va+head_width/2, y_heads-0.3, 'PRESENT', ha='center', va='center',
           fontsize=8)
    ax.text(x_va+head_width/2, y_heads-0.6, 'VT, VF', ha='center', va='center',
           fontsize=8)
    ax.text(x_va+head_width/2, y_heads-0.9, 'PVC', ha='center', va='center',
           fontsize=8)

    # Rhythm head
    x_rhythm = 6.5
    ax.arrow(6, 6, x_rhythm+head_width/2-6, -1.8, head_width=0.3, head_length=0.2,
            fc='black', ec='black', linewidth=1.5)

    box_rhythm = FancyBboxPatch((x_rhythm, y_heads-1), head_width, 1.8,
                               boxstyle="round,pad=0.1",
                               edgecolor='#70AD47', facecolor='#E2EFDA', linewidth=2)
    ax.add_patch(box_rhythm)
    ax.text(x_rhythm+head_width/2, y_heads+0.5, 'Rhythm Head', ha='center', va='center',
           fontsize=10, fontweight='bold')
    ax.text(x_rhythm+head_width/2, y_heads+0.1, '(Auxiliary)', ha='center', va='center',
           fontsize=7, style='italic')
    ax.text(x_rhythm+head_width/2, y_heads-0.3, 'AF, AFL', ha='center', va='center',
           fontsize=8)
    ax.text(x_rhythm+head_width/2, y_heads-0.6, 'Sinus', ha='center', va='center',
           fontsize=8)
    ax.text(x_rhythm+head_width/2, y_heads-0.9, 'Brady, Tachy', ha='center', va='center',
           fontsize=8)

    # Loss functions
    ax.text(5, 1, 'L_total = w_SHD × L_SHD + w_VA × L_VA + w_rhythm × L_rhythm',
           ha='center', va='center', fontsize=9, style='italic',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    fig_path = FIGURES_DIR / "Fig3_C_MultiTask_Heads_for_paper.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Created: {fig_path}")


def main():
    """Generate all Fig 3 schematics"""
    print("="*70)
    print("GENERATING FIG 3 SCHEMATICS FOR PAPER")
    print("="*70)

    create_fig3a_transformer_architecture()
    create_fig3b_training_paradigms()
    create_fig3c_multitask_heads()

    print("\n" + "="*70)
    print("ALL FIG 3 SCHEMATICS CREATED")
    print("="*70)


if __name__ == "__main__":
    main()
