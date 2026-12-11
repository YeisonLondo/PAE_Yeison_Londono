from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
LIMPIOS = BASE / "datasets_limpios"
GRAFICOS = Path(__file__).resolve().parent / "graficos"
GRAFICOS.mkdir(exist_ok=True)



RESULTADOS = ["Consultas_total", "IRA_alta", "Asma", "EPOC"]
EXPOSICIONES = {"Temp_media": "+1 °C", "Hum_media": "+5 % de humedad"}
UNIDAD = {"Temp_media": 1, "Hum_media": 5}
CONTROLES = "C(Dia_semana) + Festivo + C(Anno)"      
VALIDACION = {
    "Modelo principal": ("todos", CONTROLES),
    "Sin 2020-2021 (pandemia)": ("desde2022", CONTROLES),
    "Controlando año y mes": ("todos", "C(Dia_semana) + Festivo + C(AnnoMes)"),
}
COLORES = ["#2a78d6", "#eb6834", "#1baf7a"]

pd.set_option("display.width", 160)


def festivos_colombia(anno):
    """Festivos de Colombia (Ley 51 de 1983). Misma función del análisis exploratorio."""
    a, b, c = anno % 19, anno // 100, anno % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * l) // 433
    mes_p = (h + l - 7 * m + 90) // 25
    pascua = pd.Timestamp(anno, mes_p, (h + l - 7 * m + 33 * mes_p + 19) % 32)
    dia_ = pd.Timedelta(days=1)
    fijos = [pd.Timestamp(anno, mm, dd) for mm, dd in [(1, 1), (5, 1), (7, 20), (8, 7), (12, 8), (12, 25)]]
    fijos += [pascua - 3 * dia_, pascua - 2 * dia_]
    moviles = [pd.Timestamp(anno, mm, dd) for mm, dd in [(1, 6), (3, 19), (6, 29), (8, 15), (10, 12), (11, 1), (11, 11)]]
    moviles += [pascua + n * dia_ for n in (39, 60, 68)]
    lunes = [x + ((7 - x.day_of_week) % 7) * dia_ for x in moviles]
    return set(fijos + lunes)


def modelo(datos, resultado, exposicion, controles):
    """Ajusta la binomial negativa y devuelve el cambio % de consultas y su intervalo de confianza del 95 %."""
    datos = datos.dropna(subset=[resultado, exposicion]) 
    res = smf.negativebinomial(f"{resultado} ~ {exposicion} + {controles}", data=datos).fit(disp=0, maxiter=500)
    beta, (li, ls) = res.params[exposicion], res.conf_int().loc[exposicion]
    cambio = lambda x: 100 * (np.exp(x * UNIDAD[exposicion.replace("_prom7", "")]) - 1)
    return cambio(beta), cambio(li), cambio(ls), int(res.nobs)


def texto(cambio, li, ls):
    hay = "SÍ" if li > 0 or ls < 0 else "NO"
    return f"{cambio:+6.1f} %  [{li:+6.1f}; {ls:+6.1f}]  relación: {hay}"


dia = pd.read_csv(LIMPIOS / "dataset_analisis.csv", parse_dates=["Fecha"]).sort_values("Fecha")
festivos = set().union(*[festivos_colombia(a) for a in dia["Anno"].unique()])
dia["Festivo"] = dia["Fecha"].isin(festivos).astype(int)
dia["AnnoMes"] = dia["Fecha"].dt.strftime("%Y-%m")
for v in EXPOSICIONES:     
    dia[f"{v}_prom7"] = dia.groupby("Periodo")[v].transform(lambda s: s.rolling(8, min_periods=6).mean())
datos = dia[dia["Mes_subregistro"] == 0]              


print("=" * 80)
print("1. POR QUÉ BINOMIAL NEGATIVA (P1, Consultas_total)")
print("=" * 80)
p1 = datos[datos["Periodo"] == "P1"].dropna(subset=["Temp_media_prom7"])
f = f"Consultas_total ~ Temp_media_prom7 + {CONTROLES}"
nb, po = smf.negativebinomial(f, data=p1).fit(disp=0, maxiter=500), smf.poisson(f, data=p1).fit(disp=0, maxiter=500)
print(f"AIC Poisson = {po.aic:,.0f} | AIC binomial negativa = {nb.aic:,.0f} (menor es mejor)")
print(f"alpha = {nb.params['alpha']:.2f} (> 0: la varianza supera a la media, hay sobredispersión)")


print("\n" + "=" * 80)
print("2. MODELO PRINCIPAL: ¿CUÁNTO CAMBIAN LAS CONSULTAS SI LA ÚLTIMA SEMANA FUE MÁS CÁLIDA O MÁS HÚMEDA?")
print("=" * 80)
print("Cambio % de consultas  [intervalo de confianza 95 %]. Si el intervalo incluye el 0, no hay relación.")
principal = []
for periodo in ["P1", "P2"]:
    for v, unidad in EXPOSICIONES.items():
        print(f"\n{periodo} - por cada {unidad} (promedio de la última semana):")
        for r in RESULTADOS:
            c, li, ls, n = modelo(datos[datos["Periodo"] == periodo], r, f"{v}_prom7", CONTROLES)
            principal.append({"Periodo": periodo, "Exposicion": v, "Resultado": r, "cambio": c, "li": li, "ls": ls})
            print(f"   {r:<16} {texto(c, li, ls)}   (n = {n} días)")
principal = pd.DataFrame(principal)


print("\n" + "=" * 80)
print("3. VALIDACIÓN EN P1: ¿LA RELACIÓN SE MANTIENE SI SE QUITA EL EFECTO DE LA PANDEMIA?")
print("=" * 80)
valid = []
for v, unidad in EXPOSICIONES.items():
    print(f"\nPor cada {unidad}:")
    for nombre, (filtro, ctrl) in VALIDACION.items():
        d = datos[datos["Periodo"] == "P1"]
        if filtro == "desde2022":
            d = d[d["Anno"] >= 2022]
        print(f"  {nombre}:")
        for r in RESULTADOS:
            c, li, ls, n = modelo(d, r, f"{v}_prom7", ctrl)
            valid.append({"Escenario": nombre, "Exposicion": v, "Resultado": r, "cambio": c, "li": li, "ls": ls})
            print(f"     {r:<16} {texto(c, li, ls)}")
valid = pd.DataFrame(valid)



def grafico(tabla, grupo, colores, etiquetas, archivo, titulo):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (v, unidad) in zip(ejes, EXPOSICIONES.items()):
        for j, (g, color) in enumerate(zip(etiquetas, colores)):
            t = tabla[(tabla["Exposicion"] == v) & (tabla[grupo] == g)].set_index("Resultado").loc[RESULTADOS]
            y = np.arange(len(RESULTADOS))[::-1] + 0.2 * ((len(etiquetas) - 1) / 2 - j) 
            ax.errorbar(t["cambio"], y, xerr=[t["cambio"] - t["li"], t["ls"] - t["cambio"]],
                        fmt="o", ms=6, capsize=3, lw=1.5, color=color, label=g)
        ax.axvline(0, color="#777777", lw=1)
        ax.set_yticks(range(len(RESULTADOS))[::-1], RESULTADOS)
        ax.set_xlabel(f"Cambio % de consultas por {unidad}")
        ax.grid(axis="x", color="#e5e5e5")
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(titulo + " (punto = estimación, línea = intervalo de confianza 95 %)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(GRAFICOS / archivo, dpi=150)
    plt.close(fig)


grafico(principal, "Periodo", COLORES[:2], ["P1", "P2"], "06_modelo_principal.png", "Modelo principal")
grafico(valid, "Escenario", COLORES, list(VALIDACION), "07_validacion.png", "Validación en P1")
print("\n[gráficos] graficos/06_modelo_principal.png y graficos/07_validacion.png")
print("\nRecordatorio: son consultas registradas, no casos de enfermedad; asociación no es causalidad.")