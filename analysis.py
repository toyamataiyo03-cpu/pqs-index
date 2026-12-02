"""PQS-Index の解析を再現するスクリプト

使い方:  python analysis.py [pqs_data.csv]
必要なもの: Python 3.9 以上, numpy, scipy, pandas

論文中の数値（記述統計，EFA，CFA，信頼性，AVE，既知集団妥当性，MID）を
この1本で計算する。乱数を使う平行分析は seed を固定している。
"""
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

ITEMS = ["Q4", "Q5", "Q6", "Q7", "Q8"]
NAMES = {"Q4": "アクセス性", "Q5": "緊急体制", "Q6": "相談の受容性",
         "Q7": "継続指導", "Q8": "情報信頼性"}
REGIONS = {1: "大都市型", 2: "地方都市型", 3: "過疎地域型"}


def section(title):
    print("\n" + "=" * 8 + " " + title + " " + "=" * 8)


# ---------------------------------------------------------------- データ
path = sys.argv[1] if len(sys.argv) > 1 else "pqs_data.csv"
d = pd.read_csv(path)
X = d[ITEMS].astype(float)
n, p = X.shape

# PQS スコア：各項目を z 標準化し，100 × 0.2 × Σz（式 1）
z = (X - X.mean()) / X.std(ddof=1)
d["pqs"] = 100 * 0.2 * z.sum(axis=1)

section("記述統計（3.1，表1・表2・表3）")
print(f"n = {n}，欠測 = {int(X.isna().sum().sum())}")
for q in ITEMS:
    print(f"{q} {NAMES[q]}: 平均 {X[q].mean():.2f}（SD {X[q].std(ddof=1):.2f}）")
print(f"PQS 全体: 平均 {d.pqs.mean():.2f}，SD {d.pqs.std(ddof=1):.1f}")
print(f"3地域を等しい重みにした全体平均: {d.groupby('region').pqs.mean().mean():.1f}")
for r, g in d.groupby("region"):
    print(f"{REGIONS[r]}: n = {len(g)}，PQS 平均 {g.pqs.mean():+.2f}，"
          f"SD {g.pqs.std(ddof=1):.1f}，中央値 {g.pqs.median():+.1f}")
    print("   項目平均 " + "，".join(f"{q} {g[q].mean():.2f}" for q in ITEMS))
    for q in ITEMS:
        pct = g[q].value_counts(normalize=True).reindex(range(1, 6), fill_value=0) * 100
        print(f"   {q} " + " ".join(f"{k}点 {pct[k]:.0f}%" for k in range(1, 6))
              + f"  3点以下 {(g[q] <= 3).mean() * 100:.0f}%")

# ---------------------------------------------------------------- EFA
section("EFA（3.2）")
R = np.corrcoef(X.values, rowvar=False)
Rinv = np.linalg.inv(R)
partial = -Rinv / np.sqrt(np.outer(np.diag(Rinv), np.diag(Rinv)))
off = ~np.eye(p, dtype=bool)
kmo = (R[off] ** 2).sum() / ((R[off] ** 2).sum() + (partial[off] ** 2).sum())
chi_b = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
df_b = p * (p - 1) // 2
print(f"KMO = {kmo:.3f}")
print(f"Bartlett χ²({df_b}) = {chi_b:.1f}，p = {stats.chi2.sf(chi_b, df_b):.2e}")
eig = np.sort(np.linalg.eigvalsh(R))[::-1]
print("固有値 = " + ", ".join(f"{e:.3f}" for e in eig)
      + f"（第1固有値の分散説明率 {eig[0] / p * 100:.1f}%）")
# 平行分析（Horn 法）：無相関の正規乱数 5,000 回，95 パーセンタイル
rng = np.random.default_rng(2025)
sim = np.empty((5000, p))
for i in range(5000):
    Z = rng.standard_normal((n, p))
    sim[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False)))[::-1]
p95 = np.percentile(sim, 95, axis=0)
print("平行分析 95パーセンタイル = " + ", ".join(f"{v:.3f}" for v in p95))
print(f"因子数（固有値 > 1）= {(eig > 1).sum()}，平行分析 = {(eig > p95).sum()}")

# ---------------------------------------------------------------- CFA
section("CFA：1因子モデル，最尤法（3.3，表4・表5）")
S = np.cov(X.values, rowvar=False, ddof=0)  # ML の標本共分散


def f_ml(theta):
    lam, psi = theta[:p], np.exp(theta[p:])
    sig = np.outer(lam, lam) + np.diag(psi)
    return (np.linalg.slogdet(sig)[1] + np.trace(S @ np.linalg.inv(sig))
            - np.linalg.slogdet(S)[1] - p)


start = np.r_[np.sqrt(np.diag(S)) * 0.8, np.log(np.diag(S) * 0.3)]
res = optimize.minimize(f_ml, start, method="BFGS", options={"gtol": 1e-10})
lam, psi = res.x[:p], np.exp(res.x[p:])
if lam.sum() < 0:
    lam = -lam
df_m = p * (p + 1) // 2 - 2 * p
chi = (n - 1) * res.fun
# 独立モデル
chi0 = (n - 1) * (-np.linalg.slogdet(R)[1])
df0 = p * (p - 1) // 2
cfi = 1 - max(chi - df_m, 0) / max(chi0 - df0, chi - df_m, 0)
tli = ((chi0 / df0) - (chi / df_m)) / ((chi0 / df0) - 1)
rmsea = np.sqrt(max(chi - df_m, 0) / (df_m * (n - 1)))


def rmsea_bound(q):
    """RMSEA の 90% 信頼区間（非心 χ² 分布による）"""
    f = lambda nc: stats.ncx2.cdf(chi, df_m, nc) - q if nc > 0 else stats.chi2.cdf(chi, df_m) - q
    if f(1e-9) < 0:
        return 0.0
    nc = optimize.brentq(f, 1e-9, 1000)
    return np.sqrt(nc / (df_m * (n - 1)))


sig = np.outer(lam, lam) + np.diag(psi)
sd = np.sqrt(np.diag(S))
resid = (S - sig) / np.outer(sd, sd)
srmr = np.sqrt((resid[np.tril_indices(p, -1)] ** 2).mean())  # 対角を除く
print(f"χ²({df_m}) = {chi:.3f}，p = {stats.chi2.sf(chi, df_m):.3f}")
print(f"CFI = {cfi:.3f}，TLI = {tli:.4f}，SRMR = {srmr:.3f}")
print(f"RMSEA = {rmsea:.3f} [90%CI: {rmsea_bound(0.95):.3f}, {rmsea_bound(0.05):.3f}]")
std_lam = lam / np.sqrt(lam ** 2 + psi)
for q, l in zip(ITEMS, std_lam):
    print(f"{q} {NAMES[q]}: λ = {l:.3f}，独自性 = {1 - l ** 2:.3f}")

# ---------------------------------------------------------------- 信頼性
section("内的整合性・AVE（3.4，3.5，表4・表6）")


def alpha(M):
    k = M.shape[1]
    return k / (k - 1) * (1 - M.var(axis=0, ddof=1).sum() / M.sum(axis=1).var(ddof=1))


Xv = X.values
omega = lam.sum() ** 2 / (lam.sum() ** 2 + psi.sum())
total = Xv.sum(axis=1)
citc = [np.corrcoef(Xv[:, i], total - Xv[:, i])[0, 1] for i in range(p)]
a_del = [alpha(np.delete(Xv, i, axis=1)) for i in range(p)]
r_sh = np.corrcoef(X[["Q4", "Q6", "Q8"]].sum(axis=1), X[["Q5", "Q7"]].sum(axis=1))[0, 1]
print(f"Cronbach's α = {alpha(Xv):.3f}，McDonald's ω = {omega:.3f}")
print(f"Spearman-Brown（奇数 Q4,Q6,Q8 / 偶数 Q5,Q7）= {2 * r_sh / (1 + r_sh):.3f}")
print("CITC = " + ", ".join(f"{c:.3f}" for c in citc))
print("項目削除時の α = " + ", ".join(f"{a:.3f}" for a in a_del))
print(f"AVE = {(std_lam ** 2).mean():.3f}")
print("項目間相関（Pearson）")
print(pd.DataFrame(R, index=ITEMS, columns=ITEMS).round(3).to_string())
print(f"平均項目間相関 = {R[off].mean():.3f}")

# ---------------------------------------------------------------- 既知集団妥当性
section("既知集団妥当性（3.6，表7・図2）")
groups = [g.pqs.values for _, g in d.groupby("region")]
for r, g in zip(REGIONS, groups):
    w, pv = stats.shapiro(g)
    print(f"Shapiro-Wilk {REGIONS[r]}: W = {w:.3f}，p = {pv:.3f}")
lev = stats.levene(*groups, center="median")
print(f"Levene（中央値基準）: p = {lev.pvalue:.3f}")

# Welch's ANOVA
k = len(groups)
ns = np.array([len(g) for g in groups])
ms = np.array([g.mean() for g in groups])
vs = np.array([g.var(ddof=1) for g in groups])
w = ns / vs
mw = (w * ms).sum() / w.sum()
lam_w = ((1 - w / w.sum()) ** 2 / (ns - 1)).sum()
F = ((w * (ms - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam_w)
df2 = (k ** 2 - 1) / (3 * lam_w)
print(f"Welch's ANOVA: F[{k - 1}, {df2:.1f}] = {F:.1f}，p = {stats.f.sf(F, k - 1, df2):.2e}")

gm = d.pqs.mean()
ssb = (ns * (ms - gm) ** 2).sum()
sst = ((d.pqs - gm) ** 2).sum()
msw = (sst - ssb) / (n - k)
print(f"η² = {ssb / sst:.3f}，ω² = {(ssb - (k - 1) * msw) / (sst + msw):.3f}")
H, pk = stats.kruskal(*groups)
print(f"Kruskal-Wallis: H(2) = {H:.1f}，p = {pk:.2e}")

print("Games-Howell 事後検定")
for i, j in [(0, 1), (0, 2), (1, 2)]:
    diff = ms[i] - ms[j]
    se2 = vs[i] / ns[i] + vs[j] / ns[j]
    se = np.sqrt(se2)
    t = diff / se
    dfgh = se2 ** 2 / ((vs[i] / ns[i]) ** 2 / (ns[i] - 1) + (vs[j] / ns[j]) ** 2 / (ns[j] - 1))
    pgh = stats.studentized_range.sf(abs(t) * np.sqrt(2), k, dfgh)
    sp = np.sqrt(((ns[i] - 1) * vs[i] + (ns[j] - 1) * vs[j]) / (ns[i] + ns[j] - 2))
    a, b = REGIONS[i + 1], REGIONS[j + 1]
    print(f"  {a} vs {b}: 差 {diff:.1f}，SE {se:.2f}，t {t:.3f}，df {dfgh:.1f}，"
          f"p {pgh:.3f}，Cohen's d {diff / sp:.3f}")

# ---------------------------------------------------------------- MID
section("MID（3.6）")
mid = 0.5 * d.pqs.std(ddof=1)
print(f"分布基準 MID（0.5 SD）= {mid:.1f}")
for i, j in [(0, 2), (0, 1), (1, 2)]:
    print(f"  {REGIONS[i + 1]} − {REGIONS[j + 1]}: {(ms[i] - ms[j]) / mid:.2f} 倍")
