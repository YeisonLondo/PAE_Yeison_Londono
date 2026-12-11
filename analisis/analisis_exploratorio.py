from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
LIMPIOS = BASE / "datasets_limpios"
GRAFICOS = Path(__file__).resolve().parent / "graficos"
GRAFICOS.mkdir(exist_ok=True)

# Decisiones del análisis
PRINCIPALES = ["Consultas_total", "IRA_alta", "Asma", "EPOC"]
SECUNDARIOS = ["IRA_baja", "Influenza_neumonia", "Rinitis_alergica"]
TEMPERATURA = ["Temp_media", "Temp_min", "Temp_max"]
HUMEDAD = ["Hum_media", "Hum_min", "Hum_max"]
AMBIENTE = TEMPERATURA + HUMEDAD
REZAGOS = range(0, 15)                      
REZAGOS_TABLA = [0, 1, 2, 3, 5, 7, 14]      
DIAS_TMIN_DUDOSA = ["2024-12-04", "2025-01-28"]
QUITAR_TMIN_DUDOSA = True
GRUPOS = {"P1": "Periodo == 'P1'", "P2": "Periodo == 'P2'",
          "P1 sin 2020-2021": "Periodo == 'P1' and Anno >= 2022"}   
COLOR = {"P1": "#2a78d6", "P2": "#eb6834"}
COLORES_LINEAS = ["#2a78d6", "#eb6834", "#1baf7a"]
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "font.size": 9})


def titulo(texto):
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


def festivos_colombia(anno):
    """Festivos de Colombia (Ley 51 de 1983, 'Ley Emiliani'). Algunos se corren al lunes siguiente."""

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


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(GRAFICOS / nombre, dpi=150)
    plt.close(fig)
    print(f"[gráfico] graficos/{nombre}")


#  0. Carga 
dia = pd.read_csv(LIMPIOS / "dataset_analisis.csv", parse_dates=["Fecha"])
sem = pd.read_csv(LIMPIOS / "dataset_analisis_semanal.csv", parse_dates=["Semana"])
if QUITAR_TMIN_DUDOSA:
    malos = dia["Fecha"].isin(pd.to_datetime(DIAS_TMIN_DUDOSA))
    dia.loc[malos, "Temp_min"] = None
    print(f"Temp_min vaciada (solo en este análisis) en {malos.sum()} días dudosos de La Nubia: {', '.join(DIAS_TMIN_DUDOSA)}")
festivos = set().union(*[festivos_colombia(a) for a in dia["Anno"].unique()])
dia["Festivo"] = dia["Fecha"].isin(festivos).astype(int)
print(f"Festivos dentro de los periodos: {dia['Festivo'].sum()} días (se analizan aparte: tienen consultas de domingo)")
util = dia[(dia["Mes_subregistro"] == 0) & (dia["Festivo"] == 0)]


#  1. Datos disponibles y estadísticas descriptivas 
titulo("1. DATOS DISPONIBLES POR PERIODO")
disp = dia.groupby("Periodo").agg(dias=("Fecha", "size"), dias_subregistro=("Mes_subregistro", "sum"),
                                  festivos=("Festivo", "sum"))
for v in ["Temp_media", "Hum_media"]:
    disp[f"con_{v}"] = dia.groupby("Periodo")[v].count()
    disp[f"faltante_{v}_%"] = (100 * dia[v].isna().groupby(dia["Periodo"]).mean()).round(1)
    disp[f"utiles_{v}"] = util.groupby("Periodo")[v].count()
print(disp.T.to_string())

titulo("1b. ESTADÍSTICAS DESCRIPTIVAS (días útiles: sin meses de subregistro ni festivos)")
for p, d in util.groupby("Periodo"):
    tabla = d[AMBIENTE + PRINCIPALES + SECUNDARIOS].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    tabla.columns = ["n", "media", "desv", "min", "mediana", "max"]
    print(f"\n--- {p} ---\n{tabla.round(1).to_string()}")
print("\nNota: P1 (Cenicafé+Planalto) y P2 (La Nubia) son estaciones distintas; sus niveles no se comparan.")


#  2. Series de tiempo 
titulo("2. SERIES DE TIEMPO")
fig, ejes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
semanal = dia.set_index("Fecha").groupby("Periodo").resample("W-SUN")
series = [("Temp_media", "Temperatura media (°C)", "mean"), ("Hum_media", "Humedad media (%)", "mean"),
          ("Consultas_total", "Consultas por semana", "sum")]
for ax, (col, etiqueta, func) in zip(ejes, series):
    for p in ["P1", "P2"]:
        s = getattr(semanal[col], func)().loc[p]
        if func == "sum":                             
            s = s[semanal["Consultas_total"].count().loc[p] == 7]
        ax.plot(s.index, s.values, color=COLOR[p], lw=1.2, label=p)
    ax.set_ylabel(etiqueta)
    for m in dia.loc[dia["Mes_subregistro"] == 1, "Fecha"].dt.to_period("M").unique():
        ax.axvspan(m.start_time, m.end_time, color="#bdbdbd", alpha=0.4, lw=0)
    ax.axvspan(pd.Timestamp("2023-10-01"), pd.Timestamp("2024-06-30"), color="#f0f0f0", lw=0)
ejes[0].legend(loc="lower left", frameon=False, ncol=2)
ejes[0].set_title("Promedio semanal. Gris oscuro = meses con subregistro; gris claro = hueco sin datos ambientales")
guardar(fig, "01_series_tiempo.png")
mes = dia.groupby(dia["Fecha"].dt.to_period("M"))["Consultas_total"].sum()
print("Consultas por año (promedio mensual):")
print(mes.groupby(mes.index.year).mean().round(0).to_string())


#  3. Día de la semana y mes 
titulo("3. CONSULTAS PROMEDIO POR DÍA DE LA SEMANA Y POR MES (días útiles)")
por_dia = util.pivot_table(index="Dia_semana", columns="Periodo", values="Consultas_total", aggfunc="mean")
por_dia.index = DIAS
fest = dia[(dia["Festivo"] == 1) & (dia["Mes_subregistro"] == 0)]
por_dia.loc["Festivo"] = fest.groupby("Periodo")["Consultas_total"].mean()
print(por_dia.round(0).to_string())
print(f"(Festivos sin meses de subregistro: {len(fest)} días. Un festivo se parece a un domingo.)")
por_mes = util.pivot_table(index="Mes", columns="Periodo", values="Consultas_total", aggfunc="mean")
print("\nPor mes (P2 solo tiene julio a enero; P1 mezcla años con y sin COVID):")
print(por_mes.round(0).to_string())
fig, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
por_dia.plot.bar(ax=ejes[0], color=[COLOR[c] for c in por_dia.columns], width=0.75, rot=0)
por_mes.plot.bar(ax=ejes[1], color=[COLOR[c] for c in por_mes.columns], width=0.75, rot=0)
ejes[0].set_title("Consultas promedio por día de la semana")
ejes[1].set_title("Consultas promedio por día, según el mes")
for ax in ejes:
    ax.set_xlabel("")
    ax.legend(frameon=False)
guardar(fig, "02_dia_semana_y_mes.png")


#  4. Distribución de los conteos (¿binomial negativa?) 
titulo("4. DISTRIBUCIÓN DE LOS CONTEOS: MEDIA vs VARIANZA (días útiles)")
print("Si varianza/media es mucho mayor que 1 hay sobredispersión: Poisson no sirve, binomial negativa sí.")
print("La columna 'ajustada' calcula la razón dentro de cada grupo periodo-año-día de la semana y")
print("toma la mediana: muestra si queda sobredispersión después de quitar el patrón semanal y el nivel anual.\n")
filas = []
for p, d in util.groupby("Periodo"):
    for r in PRINCIPALES + SECUNDARIOS:
        grupos = d.groupby(["Anno", "Dia_semana"])[r]
        filas.append({"Periodo": p, "Resultado": r, "media": d[r].mean(), "varianza": d[r].var(),
                      "var/media": d[r].var() / d[r].mean(),
                      "var/media ajustada": (grupos.var() / grupos.mean()).median(),
                      "% días en 0": 100 * (d[r] == 0).mean()})
print(pd.DataFrame(filas).round(1).to_string(index=False))
fig, ejes = plt.subplots(1, 4, figsize=(12, 3.2))
for ax, r in zip(ejes, PRINCIPALES):
    ax.hist(util.loc[util["Periodo"] == "P1", r], bins=40, color=COLOR["P1"], edgecolor="white", lw=0.5)
    ax.set_title(r)
ejes[0].set_ylabel("Número de días (P1)")
guardar(fig, "03_histogramas_conteos.png")


#  5. Relación entre las variables ambientales 
titulo("5. CORRELACIÓN DE SPEARMAN ENTRE VARIABLES AMBIENTALES (mismo día)")
print("Si dos variables están muy correlacionadas no conviene ponerlas juntas en el mismo modelo.")
for p, d in dia.groupby("Periodo"):
    print(f"\n--- {p} ---\n{d[AMBIENTE].corr(method='spearman').round(2).to_string()}")


#  6. Clima vs consultas con rezagos 
titulo("6. CORRELACIÓN DE SPEARMAN CLIMA-CONSULTAS CON REZAGOS (días útiles)")
nuevas = {}
for r in PRINCIPALES:
    promedio = util.groupby(["Periodo", "Anno", "Dia_semana"])[r].transform("mean")
    nuevas[f"{r}_rel"] = util[r] / promedio.where(promedio > 0)    
for v in AMBIENTE:
    g = dia.groupby("Periodo")[v]
    for k in REZAGOS:
        nuevas[f"{v}_L{k}"] = g.shift(k)
    nuevas[f"{v}_prom0_3"] = g.transform(lambda s: s.rolling(4, min_periods=3).mean())
    nuevas[f"{v}_prom0_7"] = g.transform(lambda s: s.rolling(8, min_periods=6).mean())
dia = pd.concat([dia, pd.DataFrame(nuevas)], axis=1)

def correlacion(d, resultado, columna):
    par = d[[f"{resultado}_rel", columna]].dropna()
    return par.corr(method="spearman").iloc[0, 1], len(par)

bruta = {v: correlacion(dia.assign(Consultas_total_rel=dia["Consultas_total"].where(dia.index.isin(util.index))),
                        "Consultas_total", f"{v}_L0")[0] for v in AMBIENTE}
print("Comparación, Consultas_total con el clima del mismo día, SIN ajustar por día de la semana y año (P1+P2):")
print("  " + " | ".join(f"{v} {c:+.2f}" for v, c in bruta.items()))
print("(Sin ajuste se mezclan el efecto del día de la semana, del COVID y del cambio de estación entre periodos.)")

resumen = []
for nombre, filtro in GRUPOS.items():
    d = dia.query(filtro)
    print(f"\n########## {nombre} ##########")
    fig, ejes = plt.subplots(2, 4, figsize=(13, 5.5), sharey=True)
    for j, r in enumerate(PRINCIPALES):
        tabla = {}
        for v in AMBIENTE:
            curva = pd.Series({k: correlacion(d, r, f"{v}_L{k}")[0] for k in REZAGOS})
            fila = {f"L{k}": curva[k] for k in REZAGOS_TABLA}
            fila["prom0-3"] = correlacion(d, r, f"{v}_prom0_3")[0]
            fila["prom0-7"] = correlacion(d, r, f"{v}_prom0_7")[0]
            fila["n"] = correlacion(d, r, f"{v}_L0")[1]
            tabla[v] = fila
            k_max = curva.loc[0:7].abs().idxmax()
            resumen.append({"Grupo": nombre, "Resultado": r, "Exposicion": v, "rezago_mas_fuerte(0-7)": k_max,
                            "rho": curva[k_max], "n": fila["n"]})
            ax = ejes[0 if v in TEMPERATURA else 1, j]
            ax.plot(list(REZAGOS), curva.values, lw=1.5, marker="o", ms=3,
                    color=COLORES_LINEAS[(TEMPERATURA + HUMEDAD).index(v) % 3], label=v)
        banda = 1.96 / fila["n"] ** 0.5
        for i in range(2):
            ejes[i, j].axhspan(-banda, banda, color="#eeeeee", lw=0)
            ejes[i, j].axhline(0, color="#999999", lw=0.8)
            ejes[i, j].axvline(7.5, color="#cccccc", lw=0.8, ls="--")
        ejes[0, j].set_title(r)
        for i in range(2):
            ejes[i, j].set_xticks(range(0, 15, 2))
        ejes[1, j].set_xlabel("Rezago (días)")
        print(f"\n{r}:\n{pd.DataFrame(tabla).T.round(2).to_string()}")
    ejes[0, 0].set_ylabel("Spearman (temperatura)")
    ejes[1, 0].set_ylabel("Spearman (humedad)")
    ejes[0, 0].legend(frameon=False, fontsize=8)
    ejes[1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{nombre}: correlación clima-consultas por rezago. Banda gris = zona compatible con "
                 "correlación nula (aprox.); a la derecha de la línea punteada, solo exploratorio")
    guardar(fig, f"04_rezagos_{nombre.replace(' ', '_')}.png")
print("\nOjo: la banda gris supone días independientes. Como el clima de un día se parece al del")
print("anterior, la banda real es más ancha. Estas correlaciones son exploratorias, no conclusiones.")

fig, ejes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, v in zip(ejes, ["Temp_media", "Hum_media"]):
    for p in ["P1", "P2"]:
        d = dia[dia["Periodo"] == p]
        ax.scatter(d[v], d["Consultas_total_rel"], s=8, alpha=0.4, color=COLOR[p], label=p, edgecolor="none")
    ax.axhline(1, color="#999999", lw=0.8)
    ax.set_xlabel(v)
ejes[0].set_ylabel("Consultas relativas (1 = día normal)")
ejes[0].legend(frameon=False)
guardar(fig, "05_dispersion_clima_consultas.png")


#  7. Comprobación con datos semanales 
titulo("7. COMPROBACIÓN SEMANAL: SPEARMAN CON LA SEMANA ACTUAL (L0) Y LA ANTERIOR (L1)")
print("Las consultas semanales se dividen por el promedio semanal de su año (quita el nivel anual/COVID).")
filas = []
for p, d in sem.sort_values("Semana").groupby("Periodo"):
    for r in PRINCIPALES:
        rel = d[r] / d.groupby(d["Semana"].dt.year)[r].transform("mean")
        for v in ["Temp_media", "Temp_min", "Hum_media", "Hum_min"]:
            seguidas = d["Semana"].diff().dt.days.eq(7)          # L1 solo si la semana anterior es consecutiva
            l1 = d[v].shift(1).where(seguidas)
            filas.append({"Periodo": p, "Resultado": r, "Exposicion": v,
                          "L0": rel.corr(d[v], method="spearman"), "L1": rel.corr(l1, method="spearman"),
                          "n_L0": pd.concat([rel, d[v]], axis=1).dropna().shape[0]})
print(pd.DataFrame(filas).round(2).to_string(index=False))


# 8. Revisión de datos raros
titulo("8. REVISIÓN DE DATOS RAROS")
cols = ["Fecha", "Periodo", "Temp_media", "Temp_min", "Temp_max", "Hum_media", "Hum_min", "Consultas_total"]
print("Días dudosos de La Nubia (Temp_min ya vaciada si QUITAR_TMIN_DUDOSA = True):")
print(dia[dia["Fecha"].isin(pd.to_datetime(DIAS_TMIN_DUDOSA))][cols].to_string(index=False))
print("\nTemperaturas mínimas más bajas que quedan:")
print(dia.nsmallest(5, "Temp_min")[cols].to_string(index=False))
print("\nDías con más consultas (días útiles):")
print(util.nlargest(5, "Consultas_total")[cols + ["Dia_semana"]].to_string(index=False))
sin_sub = dia[dia["Mes_subregistro"] == 0]
habil_bajo = sin_sub[(sin_sub["Dia_semana"] < 5) & (sin_sub["Consultas_total"] < 20)]
print(f"\nDías de lunes a viernes con menos de 20 consultas: {len(habil_bajo)}, "
      f"de los cuales {habil_bajo['Festivo'].sum()} son festivos")
otros = habil_bajo[habil_bajo["Festivo"] == 0]
if len(otros):
    print(otros[["Fecha", "Dia_semana", "Consultas_total"]].to_string(index=False))
print(f"\nDías con Hum_max >= 99,5 %: {100 * (dia['Hum_max'] >= 99.5).mean():.0f} % de los días con dato de humedad"
      if dia["Hum_max"].notna().any() else "")


# 9. Resumen
titulo("9. RESUMEN: REZAGO CON CORRELACIÓN MÁS FUERTE (0-7 días) POR RESULTADO Y EXPOSICIÓN")
res = pd.DataFrame(resumen)
print(res.pivot_table(index=["Resultado", "Exposicion"], columns="Grupo", values="rho").round(2).to_string())
print("\nRezago en el que se da (días):")
print(res.pivot_table(index=["Resultado", "Exposicion"], columns="Grupo", values="rezago_mas_fuerte(0-7)").to_string())
print("\nRecordatorio: son consultas registradas, no casos de enfermedad, y correlación no es causalidad.")
print(f"Gráficos guardados en: {GRAFICOS}")
