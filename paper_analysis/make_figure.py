"""Overview figure (draw.io-style panels, MIDL-like palette). Writes figures/overview.pdf/.png and the two inset plots."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Circle
from pathlib import Path

R = Path(__file__).resolve().parent
OUT = R.parent / 'figures'
BLUE, BLUEF, ORG, ORGF, TEAL, GRAY, DARK = '#3C6FB6', '#BCD3F2', '#E07B39', '#F7C9A3', '#2A9D8F', '#8A8F98', '#262626'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'cm'})

fig = plt.figure(figsize=(7.2, 5.3), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 73.6); ax.axis('off')
H0 = 31.0  # bottom of the top panel; bottom panels occupy 0.8..H0-1.5

def panel(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='none', ec=GRAY, lw=0.9, ls=(0, (4, 3))))
    ax.text(x + 1.4, y + h - 2.0, title, fontsize=7.6, style='italic', color='#444', va='center', ha='left')

def box(x, y, w, h, text, fc='white', ec=DARK, fs=6.0, bold=False, lw=1.0, tc=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.9', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha='center', va='center', color=tc, fontweight='bold' if bold else 'normal', linespacing=1.25)

def arrow(x0, y0, x1, y1, color=DARK, lw=1.0, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}'))

def cuboid(x, y, w, h, d, fc, ec):
    """front face (x,y,w,h) with a small oblique depth d (draw.io-style 3D block)."""
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True, fc=fc, ec=ec, lw=0.8, alpha=0.75))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True, fc=fc, ec=ec, lw=0.8, alpha=0.55))
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.9))

def stage(x, y, n):
    ax.add_patch(Circle((x, y), 1.15, fc=DARK, ec='none')); ax.text(x, y - 0.05, str(n), fontsize=5.8, color='white', ha='center', va='center', fontweight='bold')

TOP = 71.4
panel(0.8, H0, 98.4, TOP + 1.6 - H0, 'Selective evidence transfer: frozen evidence, a support decision, and a response model')

# ---- stage 1: BindingDB table icon
yy = 59.8
ax.add_patch(FancyBboxPatch((2.6, yy - 6.0), 11.0, 12.0, boxstyle='round,pad=0,rounding_size=0.9', fc='#EEF1F5', ec=GRAY, lw=1.0))
for r in range(4):
    ax.add_patch(Rectangle((3.6, yy + 3.4 - 2.4 * r), 9.0, 1.7, fc='white' if r else '#D5DAE1', ec=GRAY, lw=0.5))
ax.text(8.1, yy - 7.2, 'BindingDB', fontsize=5.6, ha='center', va='center')
stage(2.6, yy + 6.4, 1)
# ---- stage 2: frozen encoders as 3D stacks
cuboid(18.0, yy + 1.2, 5.5, 4.2, 1.1, BLUEF, BLUE); cuboid(18.0, yy - 3.4, 5.5, 4.2, 1.1, BLUEF, BLUE)
ax.text(21.9, yy + 8.6, 'MolFormer\n(drug)', fontsize=5.4, ha='center', va='center', linespacing=1.1)
cuboid(29.4, yy + 1.2, 5.5, 4.2, 1.1, ORGF, ORG); cuboid(29.4, yy - 3.4, 5.5, 4.2, 1.1, ORGF, ORG)
ax.text(33.3, yy + 8.6, 'ESM-2\n(protein)', fontsize=5.4, ha='center', va='center', linespacing=1.1)
ax.text(27.5, yy - 7.8, '❄ frozen', fontsize=5.8, style='italic', color='#335', ha='center')
stage(17.0, yy + 6.4, 2)
arrow(13.8, yy, 17.6, yy, lw=1.0)
# ---- stage 3: pair encoder
cuboid(39.5, yy - 4.5, 6.0, 9.0, 1.3, '#DDE3EA', GRAY)
ax.text(42.5, yy, 'pair\nencoder', fontsize=5.6, ha='center', va='center', linespacing=1.1)
ax.text(42.5, yy - 7.2, 'trained on IC50', fontsize=5.0, style='italic', color='#555', ha='center', va='center')
stage(38.6, yy + 6.4, 3)
arrow(35.8, yy, 39.2, yy)
# ---- stage 4: pathway evidence strips (13 slots)
ax.text(60.2, yy + 8.6, 'pathway evidence $e_{d,k}$', fontsize=5.8, ha='center')
def strip(x, y, cov, label):
    for k in range(13):
        ax.add_patch(Rectangle((x + 0.8 * k, y), 0.75, 1.9, fc=TEAL if k in cov else '#E6E9ED', ec=GRAY, lw=0.35))
    ax.text(x - 0.5, y + 0.95, label, fontsize=5.0, ha='right', va='center')
strip(54.2, yy + 3.0, {0, 1, 2, 3, 4, 5, 6, 7, 8}, 'sorafenib')
strip(54.2, yy - 0.6, {2, 3, 4, 6, 9, 10}, 'sunitinib')
strip(54.2, yy - 4.2, {5}, 'tamoxifen')
ax.text(60.7, yy - 7.2, '13 slots; $q(d)$ = number covered', fontsize=5.0, style='italic', color='#555', ha='center', va='center')
stage(50.0, yy + 6.4, 4)
arrow(46.4, yy, 49.0, yy)
# ---- stage 5: support rule switch
ax.add_patch(Polygon([(74.5, yy + 6.0), (82.5, yy), (74.5, yy - 6.0), (66.5, yy)], closed=True, fc='#F2F4F7', ec=DARK, lw=1.4))
ax.text(74.5, yy + 0.9, '$q(d)\\leq\\tau\\,?$', fontsize=6.4, ha='center', va='center')
ax.text(74.5, yy - 1.9, 'support rule', fontsize=5.4, ha='center', va='center', fontweight='bold')
stage(67.4, yy + 5.8, 5)
arrow(64.9, yy, 66.3, yy, lw=0.9)
ax.text(86.0, yy + 3.2, 'yes: admit', fontsize=5.5, color=TEAL, ha='left', fontweight='bold'); arrow(82.7, yy, 90.0, yy, color=TEAL, lw=1.2)
ax.text(75.5, yy - 7.2, 'no: $e\\leftarrow0,\\ c\\leftarrow0$', fontsize=5.5, color=ORG, ha='left', va='center', fontweight='bold')
ax.text(74.5, yy + 7.6, '$\\tau=\\max_{train}q(d)$', fontsize=5.4, ha='center', color='#444')

# ---- response branch (row B)
yb = 44.0
ax.add_patch(FancyBboxPatch((2.6, yb - 3.8), 11.0, 8.6, boxstyle='round,pad=0,rounding_size=0.9', fc='#EEF1F5', ec=GRAY, lw=1.0))
rng = np.random.default_rng(3)
for k in range(13):
    hh = 1.2 + 4.2 * rng.random(); ax.add_patch(Rectangle((3.4 + 0.75 * k, yb - 3.0), 0.55, hh, fc=BLUE, ec='none', alpha=0.8))
ax.text(8.1, yb + 3.5, 'expression $s_k$', fontsize=5.4, ha='center')
ax.text(8.1, yb - 5.4, 'cell line', fontsize=5.2, style='italic', color='#555', ha='center')
# drug fragments mini graph
ax.add_patch(FancyBboxPatch((17.0, yb - 3.8), 11.0, 8.6, boxstyle='round,pad=0,rounding_size=0.9', fc='#EEF1F5', ec=GRAY, lw=1.0))
pts = [(19.4, yb), (21.8, yb + 2.6), (24.2, yb + 0.2), (26.0, yb - 2.4), (21.4, yb - 2.2)]
for (i, j) in [(0, 1), (1, 2), (2, 3), (0, 4), (4, 2)]:
    ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=GRAY, lw=0.8)
for (px, py) in pts: ax.add_patch(Circle((px, py), 0.75, fc=ORGF, ec=ORG, lw=0.7))
ax.text(22.5, yb + 3.5, 'drug fragments', fontsize=5.4, ha='center')
ax.text(22.5, yb - 5.4, 'trainable', fontsize=5.2, style='italic', color='#555', ha='center')
# fusion node
ax.add_patch(Circle((50.5, yb), 3.2, fc=BLUEF, ec=BLUE, lw=1.6)); ax.text(50.5, yb + 0.2, '$\\oplus$', fontsize=11, ha='center', va='center')
ax.text(50.5, yb - 5.0, 'gated fusion', fontsize=5.6, ha='center', fontweight='bold')
ax.text(50.5, yb - 7.4, '$h_k=s_k+\\beta a_kW_ee_{d,k}$', fontsize=5.4, ha='center')
stage(54.8, yb + 3.2, 6)
arrow(28.2, yb - 0.2, 47.3, yb - 0.2, lw=0.9)
# evidence enters fusion through the switch (teal), expression bus above the fragment box
ax.plot([82.7, 92.0, 92.0, 50.5], [yy, yy, yb + 7.4, yb + 7.4], color=TEAL, lw=1.2, solid_joinstyle='miter')
arrow(50.5, yb + 7.4, 50.5, yb + 3.4, color=TEAL, lw=1.2)
ax.plot([8.1, 8.1, 40.0], [yb + 4.8, yb + 6.0, yb + 6.0], color=DARK, lw=0.9)
arrow(40.0, yb + 6.0, 47.9, yb + 2.0, lw=0.9)
# interaction graph + readout + prediction
gx, gy = 66.5, yb
gpts = [(gx, gy + 3.2), (gx + 3.4, gy + 3.6), (gx + 6.6, gy + 2.4), (gx + 1.0, gy - 2.4), (gx + 4.4, gy - 3.4), (gx + 7.4, gy - 2.0)]
for (i, j) in [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5), (1, 4), (2, 5), (0, 4)]:
    ax.plot([gpts[i][0], gpts[j][0]], [gpts[i][1], gpts[j][1]], color=GRAY, lw=0.8)
for idx, (px, py) in enumerate(gpts): ax.add_patch(Circle((px, py), 0.85, fc=BLUEF if idx < 3 else ORGF, ec=BLUE if idx < 3 else ORG, lw=0.7))
ax.text(gx + 3.7, yb - 6.0, 'interaction graph', fontsize=5.4, ha='center')
arrow(54.0, yb, 64.8, yb); stage(65.0, yb + 5.4, 7)
box(79.5, yb - 3.2, 8.5, 6.4, 'set-transf.\nreadout', fc='#EEF1F5', ec=GRAY, fs=5.4)
arrow(74.8, yb, 79.3, yb)
box(91.0, yb - 3.2, 7.2, 6.4, 'response\n$\\hat y$', fc=TEAL, ec=TEAL, fs=5.8, tc='white', bold=True)
arrow(88.2, yb, 90.8, yb)

# ---- the two reference comparisons
ax.add_patch(FancyBboxPatch((2.6, H0 + 0.6), 94.8, 4.6, boxstyle='round,pad=0,rounding_size=0.8', fc='#F7F8FA', ec='#C9CDD3', lw=0.7))
ax.text(4.0, H0 + 2.9, '$U_{\\mathrm{train}}$: AUC of this model $-$ AUC of an independently trained no-evidence model', fontsize=5.7, ha='left', va='center')
ax.text(54.0, H0 + 2.9, '$U_{\\mathrm{off}}$: AUC of this model $-$ AUC of the same checkpoint with $e=0$', fontsize=5.7, ha='left', va='center')
ax.plot([52.6, 52.6], [H0 + 1.1, H0 + 4.7], color='#C9CDD3', lw=0.7)

# ---------------- bottom-left: worst-drug utility ----------------
panel(0.8, 0.8, 49.0, 28.4, 'Ungated fusion causes large single-drug losses')
s = pd.read_csv(R / 'summary.csv')
meths = [('static', 'static'), ('concat', 'concat'), ('attention', 'attention'), ('unnormalized', 'learned gate'),
         ('provenance', 'provenance'), ('ood_abstention', 'support rule')]
axl = fig.add_axes([0.17, 0.095, 0.30, 0.255])
ys = np.arange(len(meths))[::-1]
for j, (proto, col, lab) in enumerate([('heldout3', BLUE, 'held-out-drug'), ('scaffold3', ORG, 'scaffold-disjoint')]):
    v = [s[(s.protocol == proto) & (s.method == m)].worst_utility.values[0] for m, _ in meths]
    axl.barh(ys + (0.18 if j == 0 else -0.18), v, height=0.34, color=col, label=lab)
axl.set_yticks(ys); axl.set_yticklabels([l for _, l in meths], fontsize=5.8)
axl.axvline(0, color=DARK, lw=0.7)
axl.tick_params(axis='x', labelsize=5.6, length=2); axl.tick_params(axis='y', length=0)
axl.set_xlabel('worst-drug utility $U$ (AUC)', fontsize=6.0, labelpad=1)
axl.legend(fontsize=5.2, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.03), handlelength=1)
for sp in ('top', 'right'): axl.spines[sp].set_visible(False)
axl.set_xlim(-0.28, 0.01)

# ---------------- bottom-right: paired difference ----------------
panel(51.0, 0.8, 48.2, 28.4, 'The gain over a learned gate comes from one drug')
p = pd.read_csv(R / 'per_drug.csv')
axr = fig.add_axes([0.60, 0.125, 0.375, 0.225])
drugs = ['dasatinib', 'erlotinib', 'gefitinib', 'pazopanib', 'pemetrexed', 'sorafenib', 'sunitinib', 'tamoxifen']
for j, (proto, col, lab) in enumerate([('heldout3', BLUE, 'held-out-drug'), ('scaffold3', ORG, 'scaffold-disjoint')]):
    t = p[p.protocol == proto].pivot_table(index='drug', columns='method', values='utility').loc[drugs]
    d = (t.ood_abstention - t.unnormalized).values
    axr.bar(np.arange(8) + (-0.2 if j == 0 else 0.2), d, width=0.38, color=col, label=lab)
axr.set_xticks(range(8)); axr.set_xticklabels(drugs, fontsize=5.0, rotation=40, ha='right')
axr.axhline(0, color=DARK, lw=0.7)
axr.tick_params(axis='y', labelsize=5.6, length=2)
axr.set_ylabel('rule $-$ learned gate ($U$)', fontsize=6.0, labelpad=1)
axr.annotate('sorafenib: $q=9>\\tau$', xy=(4.7, 0.17), xytext=(0.3, 0.14), fontsize=5.8, arrowprops=dict(arrowstyle='-', color=GRAY, lw=0.6))
axr.legend(fontsize=5.2, frameon=False, loc='upper left', handlelength=1)
for sp in ('top', 'right'): axr.spines[sp].set_visible(False)

# connectors between panels
fig.savefig(OUT / 'overview.png', dpi=300); fig.savefig(OUT / 'overview.pdf')
print('ok')
