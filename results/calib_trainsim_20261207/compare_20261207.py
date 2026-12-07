r"""2026-12-07 (SIMPAT): diferencias con la QMIP (posiciones y puntos, IC 95 % como la Tabla P.1) en el simulador de
evaluacion (coeficientes 2021-2024, results/world2024_v10g_20261031) y en el de entrenamiento (2021-2023, --world none,
results/calib_trainsim_20261207, corrido con reproduce/calib_trainsim_20261207.sh).
    python results/calib_trainsim_20261207/compare_20261207.py
"""
import glob, os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
ALGOS = ['DQN', 'A2C', 'TRPO', 'PPO', 'RecurrentPPO']
def load(d):
    x = pd.concat([pd.read_csv(f).assign(GP=os.path.basename(f)[:-4]) for f in sorted(glob.glob(f'{R}/{d}/*.csv'))])
    x['i'] = x.groupby(['GP', 'algo']).cumcount(); x['pts'] = x.final_position.map(lambda p: PTS.get(int(p), 0))
    return x
def avg(x):
    g = x.groupby('GP'); return g.mean().mean(), 1.96 * np.sqrt((g.var() / g.count()).sum()) / g.ngroups
rows = []
for fig, a, b in [('Fig. 6', 'world2024_v10g_20261031/fig6_2024_realdnf', 'calib_trainsim_20261207/fig6_none_realdnf'),
                  ('Fig. 7', 'world2024_v10g_20261031/fig7_2024', 'calib_trainsim_20261207/fig7_none')]:
    for sim, d in [('evaluation 2021-24', a), ('training 2021-23', b)]:
        x = load(d)
        for v in ['final_position', 'pts']:
            P = x.pivot_table(index=['GP', 'i'], columns='algo', values=v)
            for al in ALGOS:
                m, c = avg(P[al] - P['QMIP']); rows.append((fig, sim, v, al, round(m, 3), round(c, 3)))
df = pd.DataFrame(rows, columns=['fig', 'simulator', 'metric', 'algo', 'diff_vs_qmip', 'ci95'])
df.to_csv(f'{R}/calib_trainsim_20261207/compare_20261207.csv', index=False)
print(df.pivot_table(index=['fig', 'metric', 'algo'], columns='simulator', values='diff_vs_qmip').round(2))
