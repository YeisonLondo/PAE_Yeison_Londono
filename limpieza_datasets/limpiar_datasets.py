"""Limpieza de datasets del PAE (humedad, temperatura y salud de Manizales).
Lee de  datasets/  y escribe en  datasets_limpios/  (los originales no se tocan)."""
import re
import unicodedata
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATOS, SALIDA = BASE / "datasets", BASE / "datasets_limpios"
SALIDA.mkdir(exist_ok=True)

REETIQUETAR_SUELO = True     
ESTACIONES_EXCLUIR = []     
RANGOS = {"Temperatura": (-5, 40), "Humedad": (20, 100)}  
PERIODO_SALUD = ("2020-01", "2025-01")
MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
         "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}


def norm(texto):
    """Sin tildes, mayúsculas y sin espacios repetidos."""
    t = "".join(c for c in unicodedata.normalize("NFKD", str(texto)) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t).strip().upper()


def norm_serie(s):
    return s.map({u: norm(u) for u in s.dropna().unique()})


def num(s):
    """'18,7' -> 18.7"""
    return pd.to_numeric(s.astype("string").str.replace(",", ".", regex=False), errors="coerce")


def archivo(prefijo, ext):
    return sorted(DATOS.glob(f"{prefijo}*{ext}"))[-1]


def municipio(s):
    m = norm_serie(s.astype("string")).str.replace(r"^\d+\s*-\s*", "", regex=True)
    return m.where(~m.str.contains("MANIZALES", na=False), "Manizales")


def limpiar_ambiental(prefijo, variable, patron, unidad):
    print(f"\n=== {variable.upper()} ===")
    ruta = archivo(prefijo, ".csv")
    with open(ruta, encoding="utf-8-sig") as f:
        primera = f.readline()
    sep = ";" if primera.count(";") > primera.count(",") else ","
    df = pd.read_csv(ruta, sep=sep, dtype=str, encoding="utf-8-sig", low_memory=False)
    inicial = len(df)
    print(f"{ruta.name} | separador '{sep}' | filas: {inicial:,}")


    df["Valor"] = num(df["ValorObservado"])
    df["Latitud"], df["Longitud"] = num(df["Latitud"]), num(df["Longitud"])
    df["FechaHora"] = pd.to_datetime(df["FechaObservacion"], format="%Y %b %d %I:%M:%S %p", errors="coerce")
    df["Municipio"] = municipio(df["Municipio"])
    df["CodigoEstacion"] = df["CodigoEstacion"].str.strip().str.lstrip("0")  
    df["CodigoSensor"] = df["CodigoSensor"].str.strip()
    df["NombreEstacion"] = norm_serie(df["NombreEstacion"])
    df["DescripcionSensor"] = norm_serie(df["DescripcionSensor"])
    malas = df["Valor"].isna() | df["FechaHora"].isna()
    print(f"Filas con fecha o valor inválido (eliminadas): {malas.sum():,}")
    df = df[~malas].copy()

    cuenta = df.groupby(["CodigoEstacion", "NombreEstacion", "Latitud", "Longitud"]).size().reset_index(name="n")
    cuenta = cuenta.sort_values("n", ascending=False).drop_duplicates("CodigoEstacion").set_index("CodigoEstacion")
    nombre = cuenta["NombreEstacion"].str.replace(r"\s*\[\d+\]", "", regex=True).str.replace(r"\s*-\s*AUT$", "", regex=True)
    df["NombreEstacion"] = df["CodigoEstacion"].map(nombre)
    df["Latitud"] = df["CodigoEstacion"].map(cuenta["Latitud"])
    df["Longitud"] = df["CodigoEstacion"].map(cuenta["Longitud"])
    df = df[~df["CodigoEstacion"].isin(ESTACIONES_EXCLUIR)]


    ok = df["DescripcionSensor"].str.contains(patron, regex=True, na=False)
    mismo_sensor = df["CodigoSensor"].isin(df.loc[ok, "CodigoSensor"].unique())
    reetiquetar = ~ok & mismo_sensor & REETIQUETAR_SUELO
    df["EtiquetaCorregida"] = reetiquetar.astype(int)
    descartadas = ~(ok | reetiquetar)
    print(f"Filas reetiquetadas (supuesto, verificar con la fuente): {reetiquetar.sum():,} | descartadas: {descartadas.sum():,}")
    df = df[~descartadas].copy()
    df["Variable"], df["Unidad"] = f"{variable} del aire", unidad

    n0 = len(df)
    df = df.drop_duplicates(["CodigoEstacion", "FechaHora", "Valor"])  
    df = df.drop_duplicates(["CodigoEstacion", "FechaHora"])
    print(f"Duplicados eliminados: {n0 - len(df):,}")

    lo, hi = RANGOS[variable]
    atipico = (df["Valor"] < lo) | (df["Valor"] > hi)
    atipico |= df["Valor"] == 0  
    df["FlagAtipico"] = atipico.astype(int)
    print(f"Marcados como atípicos: {atipico.sum():,}")

    cols = ["FechaHora", "CodigoEstacion", "NombreEstacion", "Municipio", "Latitud", "Longitud", "CodigoSensor",
            "Variable", "Valor", "Unidad", "FlagAtipico", "EtiquetaCorregida"]
    df = df.sort_values(["CodigoEstacion", "FechaHora"])[cols].reset_index(drop=True)
    df.to_csv(SALIDA / f"{prefijo}_limpio.csv", index=False, date_format="%Y-%m-%d %H:%M:%S", encoding="utf-8-sig")

    print(f"Filas finales: {len(df):,} | {df['FechaHora'].min():%Y-%m-%d} -> {df['FechaHora'].max():%Y-%m-%d}")
    resumen = df.groupby("NombreEstacion").agg(filas=("Valor", "size"), desde=("FechaHora", "min"),
                                               hasta=("FechaHora", "max"), min=("Valor", "min"),
                                               media=("Valor", "mean"), max=("Valor", "max")).round({"min": 1, "media": 1, "max": 1})
    resumen["desde"], resumen["hasta"] = resumen["desde"].dt.date, resumen["hasta"].dt.date
    print(resumen.to_string())
    meses = pd.period_range(*PERIODO_SALUD, freq="M")
    faltan = [str(m) for m in meses if m not in set(df["FechaHora"].dt.to_period("M"))]
    print(f"Meses con datos en {PERIODO_SALUD[0]}..{PERIODO_SALUD[1]}: {len(meses) - len(faltan)} de {len(meses)}"
          + (f" | SIN datos: {faltan[0]} ... {faltan[-1]} ({len(faltan)} meses)" if faltan else ""))
    return df


def limpiar_salud():
    print("\n=== SALUD ===")
    ruta = archivo("Datos_Salud_Manizales", ".xlsx")
    df = pd.read_excel(ruta, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    inicial = len(df)
    print(f"{ruta.name} | filas: {inicial:,}")

    total = df["Anno"].str.contains("total", case=False, na=False) | (df["Anno"].isna() & df["Mes"].isna())
    df = df[~total].copy()
    df["Municipio"] = municipio(df["Municipio"])

    txt = df["Fecha"].str[:10].str.replace("/", "-", regex=False)
    fecha = pd.to_datetime(txt, format="%Y-%m-%d", errors="coerce")
    mes = norm_serie(df["Mes"]).str.lower().map(MESES)
    rec = pd.to_datetime(pd.DataFrame({"year": pd.to_numeric(df["Anno"], errors="coerce"), "month": mes,
                                       "day": pd.to_numeric(txt.str[-2:], errors="coerce")}), errors="coerce")
    corregida = fecha.isna() & rec.notna()
    df["FechaCorregida"] = corregida.astype(int)
    fecha = fecha.fillna(rec)
    print(f"Fechas inválidas recuperadas con Anno+Mes (supuesto): {corregida.sum()}")

    sin = fecha.isna()
    print(f"Filas sin fecha (eliminadas): {sin.sum()} | consultas: {num(df.loc[sin, 'Total general']).sum():,.0f}")
    df["Fecha"] = fecha
    df = df[~sin].copy()

    d = df["Diagnósticos"].str.extract(r"^\s*([A-Za-z]\d{2}[A-Za-z0-9]?)\s*-\s*(.*)$")
    df["CodigoCIE10"], df["Diagnostico"] = d[0].str.upper(), d[1].str.strip()
    df["Grupo3"] = df["CodigoCIE10"].str[:3]
    for orig, nuevo in {"FEMENINO": "Femenino", "MASCULINO": "Masculino", "NO DEFINIDO": "NoDefinido",
                        "NR - NO REPORTADO": "NoReportado", "Total general": "Total"}.items():
        df[nuevo] = num(df[orig]).fillna(0).astype(int)
    suma = df[["Femenino", "Masculino", "NoDefinido", "NoReportado"]].sum(axis=1)
    df["TotalInconsistente"] = (suma != df["Total"]).astype(int)
    print(f"Totales que no cuadran con la suma por sexo: {df['TotalInconsistente'].sum()}")

    df["Anno"], df["Mes"] = df["Fecha"].dt.year, df["Fecha"].dt.month
    cols = ["Fecha", "Anno", "Mes", "CodigoCIE10", "Grupo3", "Diagnostico", "Femenino", "Masculino",
            "NoDefinido", "NoReportado", "Total", "FechaCorregida", "TotalInconsistente"]
    df = df.sort_values(["Fecha", "CodigoCIE10"])[cols].reset_index(drop=True)
    df.to_csv(SALIDA / "Datos_Salud_Manizales_limpio.csv", index=False, date_format="%Y-%m-%d", encoding="utf-8-sig")

    dias = pd.date_range(df["Fecha"].min(), df["Fecha"].max())
    print(f"Filas finales: {len(df):,} | {df['Fecha'].min():%Y-%m-%d} -> {df['Fecha'].max():%Y-%m-%d} | "
          f"días sin registros: {len(dias.difference(df['Fecha'].unique()))}")
    return df


if __name__ == "__main__":
    hum = limpiar_ambiental("Humedad_del_Aire", "Humedad", r"HUMEDAD\s+(?:DEL\s+)?AIRE", "%")
    tem = limpiar_ambiental("Temperatura_Ambiente_del_Aire", "Temperatura", r"TEMP(?:ERATURA)?\s+(?:DEL\s+)?AIRE", "°C")
    sal = limpiar_salud()
    ini = max(hum["FechaHora"].min(), tem["FechaHora"].min(), sal["Fecha"].min())
    fin = min(hum["FechaHora"].max(), tem["FechaHora"].max(), sal["Fecha"].max())
    print(f"\nPeriodo común de los tres datasets: {ini:%Y-%m-%d} -> {fin:%Y-%m-%d}")