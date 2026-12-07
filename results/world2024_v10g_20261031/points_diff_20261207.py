r"""Diferencia media de puntos de campeonato por carrera frente a la QMIP (2026-12-07, SIMPAT, frase de §6.3.2).
Mismos CSV de 500 carreras que ci_table_v10g_20261111.py (Tabla P.1); puntos 2024 (25-18-15-12-10-8-6-4-2-1, sin vuelta rapida).
IC 95 % del promedio de los 8 GP con la misma formula que la Tabla P.1 (diferencias pareadas por carrera i).
    python results/world2024_v10g_20261031/points_diff_20261207.py
"""
import glob, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
PTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
for fig in ['fig6_2024_realdnf', 'fig7_2024']:
    d = pd.concat([pd.read_csv(f).assign(GP=os.path.basename(f)[:-4]) for f in sorted(glob.glob(f'{HERE}/{fig}/*.csv'))])
    d['pts'] = d.final_position.map(lambda p: PTS.get(int(p), 0))
    d['i'] = d.groupby(['GP', 'algo']).cumcount()
    P = d.pivot_table(index=['GP', 'i'], columns='algo', values='pts')
    print(fig)
    for a in [c for c in P.columns if c != 'QMIP']:
        x = (P[a] - P['QMIP']).groupby('GP')
        ci = 1.96 * np.sqrt((x.var() / x.count()).sum()) / x.ngroups
        print(f'  {a:13s} {x.mean().mean():+.3f} +/- {ci:.3f} points per race vs QMIP; by GP {x.mean().round(2).to_dict()}')
