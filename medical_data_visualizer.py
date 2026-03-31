import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Daten importieren
df = pd.read_csv('medical_examination.csv')

# 2. 'overweight' Spalte hinzufügen
# BMI = Gewicht (kg) / (Größe (m) ^ 2). Größe ist in cm, also / 100.
bmi = df['weight'] / ((df['height'] / 100) ** 2)
df['overweight'] = (bmi > 25).astype(int)

# 3. Daten normalisieren (0 = gut, 1 = schlecht)
# Wenn cholesterol oder gluc == 1 -> 0, sonst 1
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)

# 4. Categorical Plot
def draw_cat_plot():
    # 5. DataFrame für cat plot mit pd.melt erstellen
    df_cat = pd.melt(df, id_vars=['cardio'], value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])

    # 6. Gruppieren und formatieren
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')
    
    # 7. Chart erstellen mit sns.catplot()
    fig = sns.catplot(x='variable', y='total', hue='value', col='cardio', data=df_cat, kind='bar').fig

    # 8. Rückgabe des Figures
    return fig

# 10. Heat Map
def draw_heat_map():
    # 11. Daten bereinigen
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) & 
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Korrelationsmatrix berechnen
    corr = df_heat.corr()

    # 13. Maske für das obere Dreieck generieren
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14. Matplotlib Figure einstellen
    fig, ax = plt.subplots(figsize=(12, 12))

    # 15. Heatmap plotten
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', center=0, vmin=-0.1, vmax=0.25, square=True, linewidths=.5, cbar_kws={'shrink': .5})

    return fig
