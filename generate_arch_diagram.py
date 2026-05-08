"""Generate a model architecture block diagram for the Hurricane MLP."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis('off')

# ── colour palette ────────────────────────────────────────────────────────────
C_IN   = '#4A90D9'   # input  – blue
C_H1   = '#E67E22'   # hidden – orange
C_H2   = '#27AE60'   # hidden – green
C_H3   = '#8E44AD'   # hidden – purple
C_OUT  = '#C0392B'   # output – red
C_TEXT = 'white'

def draw_block(ax, x, y, w, h, title, subtitle_lines, color):
    rect = mpatches.FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.08", linewidth=1.5,
        edgecolor='#333333', facecolor=color, zorder=3
    )
    ax.add_patch(rect)
    ax.text(x, y + h/2 - 0.28, title, ha='center', va='top',
            fontsize=11, fontweight='bold', color=C_TEXT, zorder=4)
    for i, line in enumerate(subtitle_lines):
        ax.text(x, y + h/2 - 0.62 - i*0.32, line, ha='center', va='top',
                fontsize=8.5, color=C_TEXT, zorder=4)

def draw_arrow(ax, x1, x2, y=3.5):
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='->', color='#555555',
                                lw=2.0), zorder=2)

# ── block definitions  (x-centre, y-centre, width, height) ───────────────────
BH = 5.5   # block height
BW = 2.35  # block width
CY = 3.5   # centre y

blocks = [
    (1.3,  CY, BW, BH, 'Input Layer',
     ['10 features', '', 'lat_norm, lon_norm', 'doy_sin, doy_cos',
      'Rainf_tavg', 'Wind_f_inst', 'Psurf_f_inst',
      'SWdown_f_tavg', 'LWdown_f_tavg', 'Wind_dir_p1000'],
     C_IN),
    (4.0,  CY, BW, BH, 'Hidden Layer 1',
     ['256 units', '', 'Linear(10→256)', 'BatchNorm1d(256)',
      'ReLU', 'Dropout(p=0.30)'],
     C_H1),
    (6.7,  CY, BW, BH, 'Hidden Layer 2',
     ['128 units', '', 'Linear(256→128)', 'BatchNorm1d(128)',
      'ReLU', 'Dropout(p=0.30)'],
     C_H2),
    (9.4,  CY, BW, BH, 'Hidden Layer 3',
     ['64 units', '', 'Linear(128→64)', 'BatchNorm1d(64)',
      'ReLU', 'Dropout(p=0.20)'],
     C_H3),
    (12.1, CY, BW, BH, 'Output Layer',
     ['4 targets', '', 'Linear(64→4)', '(no activation)', '',
      'Rain_{t+7}', 'WindSpd_{t+7}', 'Pressure_{t+7}', 'WindDir_{t+7}'],
     C_OUT),
]

# draw blocks
for (x, y, w, h, title, subs, color) in blocks:
    draw_block(ax, x, y, w, h, title, subs, color)

# draw arrows between blocks
xs = [b[0] for b in blocks]
for i in range(len(xs) - 1):
    draw_arrow(ax, xs[i] + BW/2, xs[i+1] - BW/2, y=CY)

# ── loss / optimiser annotation ───────────────────────────────────────────────
ax.text(7.0, 0.25,
        'Loss: MSELoss  |  Optimiser: Adam (lr=0.001, wd=1e-4)  |'
        '  Scheduler: ReduceLROnPlateau  |  Early Stopping (patience=12)',
        ha='center', va='bottom', fontsize=9, color='#333333',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECF0F1',
                  edgecolor='#BDC3C7', linewidth=1))

ax.set_title('Hurricane MLP Architecture  (45,124 trainable parameters)',
             fontsize=13, fontweight='bold', pad=10)

plt.tight_layout()
plt.savefig('model_architecture.png', dpi=150, bbox_inches='tight',
            facecolor='white')
print('Saved model_architecture.png')

