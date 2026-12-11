"""Construye el dataset de análisis (diario y semanal) a partir de los datos limpios.
Salidas en datasets_limpios/:  dataset_analisis.csv  y  dataset_analisis_semanal.csv"""
from pathlib import Path

import pandas as pd

LIMPIOS = Path(__file__).resolve().parent.parent / "datasets_limpios"


PERIODOS = {"P1": ("2020-01-01", "2023-09-30"), "P2": ("2024-07-01", "2025-01-31")}
ESTACIONES = {"P1": ["CENICAFE", "PLANALTO"], "P2": ["AEROPUERTO LA NUBIA"]} 
FALLA_HUMEDAD = ("PLANALTO", "2023-03-06", "2023-04-16")  
MIN_LECTURAS = 0.75    
GRUPOS = {"IRA_alta": (0, 6), "IRA_baja": (20, 22), "Influenza_neumonia": (9, 18),     
          "Rinitis_alergica": (30, 30), "EPOC": (44, 44), "Asma": (45, 45)}        
RESULTADOS = ["Consultas_total"] + list(GRUPOS)
AMBIENTE = ["Temp_media", "Temp_min", "Temp_max", "Hum_media", "Hum_min", "Hum_max"]
ORDEN = ["Periodo", "Anno", "Mes", "Dia_semana"] + AMBIENTE + RESULTADOS + ["Mes_subregistro"]



def diario(archivo, variable):
    """Por estación y día: promedio, mínima y máxima de la variable, sin valores atípicos."""
    df = pd.read_csv(LIMPIOS / archivo, usecols=["FechaHora", "NombreEstacion", "Valor", "FlagAtipico"],
                     parse_dates=["FechaHora"])
    df = df[df["FlagAtipico"] == 0].copy()
    df["Fecha"] = df["FechaHora"].dt.normalize()
    df["Franja"] = df["FechaHora"].dt.hour // 6        
    d = df.groupby(["NombreEstacion", "Fecha"]).agg(media=("Valor", "mean"), maximo=("Valor", "max"),
                                                    minimo=("Valor", "min"), lecturas=("Valor", "size"),
                                                    franjas=("Franja", "nunique")).reset_index()
    normal = d.groupby(["NombreEstacion", d["Fecha"].dt.year])["lecturas"].transform("median")
    d = d[(d["lecturas"] >= MIN_LECTURAS * normal) & (d["franjas"] == 4)] 
    d[f"{variable}_media"], d[f"{variable}_min"], d[f"{variable}_max"] = d["media"], d["minimo"], d["maximo"]
    return d.rename(columns={"NombreEstacion": "Estacion"}).drop(columns=["media", "maximo", "minimo", "lecturas", "franjas"])


def combinar(amb, estaciones, ini, fin):
    """Promedio diario de las estaciones del periodo. Cada estación se compara con su propia media
    para que, si un día solo hay una, la serie no dé saltos por cambiar de estación."""
    x = amb[amb["Estacion"].isin(estaciones) & amb["Fecha"].between(ini, fin)]
    dif = x[AMBIENTE] - x.groupby("Estacion")[AMBIENTE].transform("mean")
    dif["Fecha"] = x["Fecha"]
    return dif.groupby("Fecha")[AMBIENTE].mean() + x.groupby("Estacion")[AMBIENTE].mean().mean()


# ---------- ambiente ----------
temp = diario("Temperatura_Ambiente_del_Aire_limpio.csv", "Temp")
hum = diario("Humedad_del_Aire_limpio.csv", "Hum")
est, a, b = FALLA_HUMEDAD
hum = hum[~((hum["Estacion"] == est) & hum["Fecha"].between(a, b))]
amb = temp.merge(hum, on=["Estacion", "Fecha"], how="outer")

# ---------- salud ----------
s = pd.read_csv(LIMPIOS / "Datos_Salud_Manizales_limpio.csv", parse_dates=["Fecha"])
codigo = pd.to_numeric(s["Grupo3"].str[1:], errors="coerce")      
sal = s.groupby("Fecha")["Total"].sum().to_frame("Consultas_total")
for nombre, (c1, c2) in GRUPOS.items():
    sal[nombre] = s[codigo.between(c1, c2)].groupby("Fecha")["Total"].sum()
sal = sal.fillna(0).astype(int)

mensual = sal["Consultas_total"].groupby(sal.index.to_period("M")).sum()
subregistro = mensual[mensual < 0.6 * mensual.rolling(7, center=True, min_periods=3).median()].index
print("Meses con posible subregistro en salud:", ", ".join(str(m) for m in subregistro))

# ---------- dataset diario ----------
partes = []
for p, (ini, fin) in PERIODOS.items():
    d = pd.DataFrame(index=pd.date_range(ini, fin, name="Fecha"))
    d = d.join(combinar(amb, ESTACIONES[p], ini, fin))
    d.insert(0, "Periodo", p)
    partes.append(d)
data = pd.concat(partes).join(sal[RESULTADOS])
data[["Hum_media", "Hum_min", "Hum_max"]] = data[["Hum_media", "Hum_min", "Hum_max"]].clip(upper=100) 
data["Anno"], data["Mes"] = data.index.year, data.index.month
data["Dia_semana"] = data.index.dayofweek                            # 0 = lunes ... 6 = domingo
data["Mes_subregistro"] = data.index.to_period("M").isin(subregistro).astype(int)
data = data[ORDEN]
data.round(2).to_csv(LIMPIOS / "dataset_analisis.csv", encoding="utf-8-sig")

print("\n=== DATASET DIARIO ===")
data["Dia_util"] = data["Temp_media"].notna() & (data["Mes_subregistro"] == 0)
print(data.groupby("Periodo").agg(dias=("Dia_semana", "size"), con_temperatura=("Temp_media", "count"),
                                  con_humedad=("Hum_media", "count"), utiles_sin_subregistro=("Dia_util", "sum")).to_string())


data["Semana"] = data.index.to_period("W-SUN").start_time
g = data.groupby(["Periodo", "Semana"])
sem = g[RESULTADOS].sum()
EXPOSICIONES_SEM = AMBIENTE
for v in EXPOSICIONES_SEM:
    sem[v] = g[v].mean().where(g[v].count() >= 5)                    # promedio solo si hay >= 5 de 7 días con dato
completa = (g.size() == 7) & (g["Mes_subregistro"].sum() == 0)
sem = sem[completa].reset_index()
sem[RESULTADOS + EXPOSICIONES_SEM] = sem[RESULTADOS + EXPOSICIONES_SEM].round(2)
sem.to_csv(LIMPIOS / "dataset_analisis_semanal.csv", index=False, date_format="%Y-%m-%d", encoding="utf-8-sig")

print("\n=== DATASET SEMANAL ===")
print(sem.groupby("Periodo").agg(semanas=("Semana", "size"), con_temperatura=("Temp_media", "count"),
                                 con_humedad=("Hum_media", "count")).to_string())
print(f"\nGuardados en: {LIMPIOS}")