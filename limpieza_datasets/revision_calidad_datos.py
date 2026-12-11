from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent.parent
datos = base / "datasets"
salida = Path(__file__).resolve().parent / "revision_calidad.txt"

MAX_GRUPOS_DUPLICADOS = 3    
MAX_ESTACIONES = 10           
MAX_FILAS_FALTANTES = 15       
MAX_FILAS_DIFERENCIA = 10     


def cargar_csv(nombre):
    archivo = datos / nombre
    try:
        df = pd.read_csv(archivo, sep=";", low_memory=False)
        if len(df.columns) == 1:
            df = pd.read_csv(archivo, sep=",", low_memory=False)
    except Exception:
        df = pd.read_csv(archivo, sep=",", low_memory=False)
    return df


def encabezado_dataset(df, nombre):
    return [
        "=" * 60,
        f"DATASET: {nombre}",
        "=" * 60,
        f"Filas: {len(df):,}".replace(",", "."),
        f"Columnas: {len(df.columns)}",
        "Nombres de columnas: " + ", ".join(map(str, df.columns)),
        "",
    ]


def faltantes_por_columna(df):
    texto = ["--- VALORES FALTANTES POR COLUMNA ---"]
    faltantes = df.isna().sum()
    con_faltantes = faltantes[faltantes > 0]
    texto.append(f"Total de valores faltantes: {int(faltantes.sum())}")
    if len(con_faltantes) == 0:
        texto.append("No hay valores faltantes.")
    else:
        for col, n in con_faltantes.items():
            pct = n / len(df) * 100
            texto.append(f"  - {col}: {int(n)} ({pct:.2f}%)")
    texto.append("")
    return texto


def revisar_duplicados(df):
    texto = ["--- DUPLICADOS EXACTOS ---"]
    total = int(df.duplicated().sum())
    texto.append(f"Registros duplicados exactos: {total}")

    if total == 0:
        texto.append("No se encontraron duplicados exactos.")
        texto.append("")
        return texto

    duplicados = df[df.duplicated(keep=False)]
    grupos = duplicados.groupby(list(df.columns), dropna=False).size()
    grupos = grupos[grupos > 1].sort_values(ascending=False)

    texto.append(f"Grupos de registros repetidos: {len(grupos)}")
    texto.append(f"Máximo de repeticiones de un mismo registro: {int(grupos.max())}")
    texto.append("")
    texto.append(f"Ejemplos (los {MAX_GRUPOS_DUPLICADOS} grupos más repetidos):")

    for valores, repeticiones in grupos.head(MAX_GRUPOS_DUPLICADOS).items():
        if not isinstance(valores, tuple):
            valores = (valores,)
        detalle = " | ".join(f"{c}={v}" for c, v in zip(df.columns, valores))
        texto.append(f"  x{int(repeticiones)} -> {detalle}")
    texto.append("")

    if "NombreEstacion" in duplicados.columns:
        estaciones = duplicados["NombreEstacion"].value_counts().head(MAX_ESTACIONES)
        texto.append(f"Estaciones con más registros en duplicados (top {MAX_ESTACIONES}):")
        for estacion, cantidad in estaciones.items():
            texto.append(f"  - {estacion}: {int(cantidad)}")
        texto.append("")

    if "FechaObservacion" in duplicados.columns:
        fechas = pd.to_datetime(duplicados["FechaObservacion"], errors="coerce")
        if fechas.notna().any():
            texto.append(f"Rango de fechas de los duplicados: {fechas.min()} -> {fechas.max()}")
            texto.append("")

    return texto


def revisar_ambiental(nombre):
    df = cargar_csv(nombre)
    texto = encabezado_dataset(df, nombre)

    texto += revisar_duplicados(df)
    texto += faltantes_por_columna(df)

    texto.append("--- POSIBLES CLAVES REPETIDAS ---")
    claves = [
        ["CodigoEstacion", "CodigoSensor", "FechaObservacion"],
        ["NombreEstacion", "FechaObservacion"],
    ]
    for clave in claves:
        if all(col in df.columns for col in clave):
            cantidad = int(df.duplicated(subset=clave).sum())
            texto.append(f"{', '.join(clave)} -> {cantidad} registros repetidos")
    texto.append("")

    texto.append("--- INFORMACIÓN ADICIONAL ---")
    for col in ["NombreEstacion", "Municipio", "UnidadMedida"]:
        if col in df.columns:
            texto.append(f"{col}: {df[col].nunique(dropna=True)} valores diferentes")

    if "ValorObservado" in df.columns:
        valores = pd.to_numeric(df["ValorObservado"], errors="coerce")
        texto.append(
            f"ValorObservado -> mín: {valores.min()} | máx: {valores.max()} | "
            f"promedio: {valores.mean():.2f} | no numéricos: {int(valores.isna().sum())}"
        )
    texto.append("")

    if "FechaObservacion" in df.columns:
        fechas = pd.to_datetime(df["FechaObservacion"], errors="coerce")
        texto.append("--- FECHAS ---")
        texto.append(f"Fechas no reconocidas: {int(fechas.isna().sum())}")
        texto.append(f"Fecha mínima: {fechas.min()}")
        texto.append(f"Fecha máxima: {fechas.max()}")
        texto.append("")

    return "\n".join(texto)


def revisar_salud(nombre):
    df = pd.read_excel(datos / nombre)
    texto = encabezado_dataset(df, nombre)

    texto.append(f"Duplicados exactos: {int(df.duplicated().sum())}")
    texto.append("")

    texto += faltantes_por_columna(df)

    texto.append("--- FILAS CON VALORES FALTANTES ---")
    filas_faltantes = df[df.isna().any(axis=1)]
    texto.append(f"Filas con al menos un faltante: {len(filas_faltantes)}")

    for indice, fila in filas_faltantes.head(MAX_FILAS_FALTANTES).iterrows():
        vacias = [c for c in df.columns if pd.isna(fila[c])]
        texto.append(f"  Fila {indice + 2} (Excel): vacío en {', '.join(map(str, vacias))}")
    if len(filas_faltantes) > MAX_FILAS_FALTANTES:
        texto.append(f"  ... y {len(filas_faltantes) - MAX_FILAS_FALTANTES} filas más.")
    texto.append("")

    columnas_sexo = ["FEMENINO", "MASCULINO", "NO DEFINIDO", "NR - NO REPORTADO"]
    if all(col in df.columns for col in columnas_sexo) and "Total general" in df.columns:
        texto.append("--- REVISIÓN DE TOTALES ---")
        suma_sexo = df[columnas_sexo].sum(axis=1)
        diferencias = suma_sexo != df["Total general"]
        texto.append(
            "Filas donde la suma de las categorías de sexo NO coincide con "
            f"Total general: {int(diferencias.sum())}"
        )
        for indice in df.index[diferencias][:MAX_FILAS_DIFERENCIA]:
            texto.append(
                f"  Fila {indice + 2}: suma sexo = {suma_sexo.loc[indice]}, "
                f"Total general = {df.loc[indice, 'Total general']}"
            )
        if int(diferencias.sum()) > MAX_FILAS_DIFERENCIA:
            texto.append(f"  ... y {int(diferencias.sum()) - MAX_FILAS_DIFERENCIA} filas más.")
        texto.append("")

    if "Fecha" in df.columns:
        fechas = pd.to_datetime(df["Fecha"], errors="coerce")
        texto.append("--- REVISIÓN DE FECHAS ---")
        texto.append(f"Fechas reconocidas: {int(fechas.notna().sum())}")
        texto.append(f"Fechas vacías/no reconocidas: {int(fechas.isna().sum())}")
        texto.append(f"Fecha mínima: {fechas.min()}")
        texto.append(f"Fecha máxima: {fechas.max()}")
        texto.append("")

    return "\n".join(texto)


def main():
    resultados = [
        revisar_ambiental("Humedad_del_Aire_20260921.csv"),
        revisar_ambiental("Temperatura_Ambiente_del_Aire_20261013.csv"),
        revisar_salud("Datos_Salud_Manizales.xlsx"),
    ]

    encabezado = [
        "REVISIÓN DE CALIDAD DE LOS DATASETS",
        "PAE - Manizales",
        "=" * 60,
        "",
        "Este archivo es únicamente de revisión.",
        "No se modifican los datasets.",
        "",
    ]

    salida.write_text("\n".join(encabezado + resultados), encoding="utf-8")
    print(f"Revisión terminada. Archivo generado: {salida}")


if __name__ == "__main__":
    main()
