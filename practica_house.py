# %%
# =========================================
# 1. IMPORTAR LIBRERÍAS Y CARGAR DATOS
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Cargar dataset
data = pd.read_csv("train.csv")

# Mostrar primeras filas
print(data.head())


# %%
# =========================================
# 2. EXPLORACIÓN INICIAL DE DATOS
# =========================================

# Primeras 15 filas
print(data.head(15))


# %%
# Tipos de datos
print(data.dtypes)


# %%
# Información general
print(data.info())


# %%
# Estadísticas descriptivas
print(data.describe())


# %%
# =========================================
# 3. IDENTIFICACIÓN DE PROBLEMAS DE DATOS
# =========================================

# Valores faltantes
print(data.isnull().sum().sort_values(ascending=False))


# %%
# Visualización de valores nulos

sns.heatmap(data.isnull(), cbar=False)
plt.title("Mapa de valores nulos")
plt.show()


# %%
# Outliers en precio (SalePrice)

sns.boxplot(x=data['SalePrice'])
plt.title("Outliers en Precio de Venta")
plt.show()


# %%
# =========================================
# 4. LIMPIEZA DE DATOS
# =========================================

# Rellenar valores faltantes numéricos con media
data['LotFrontage'].fillna(data['LotFrontage'].mean(), inplace=True)

# Eliminar columnas con demasiados valores nulos
data.drop(['Alley', 'PoolQC', 'Fence', 'MiscFeature'], axis=1, inplace=True)


# %%
# Tratamiento de outliers en SalePrice

Q1 = data['SalePrice'].quantile(0.25)
Q3 = data['SalePrice'].quantile(0.75)

IQR = Q3 - Q1

data = data[(data['SalePrice'] >= Q1 - 1.5 * IQR) &
            (data['SalePrice'] <= Q3 + 1.5 * IQR)]

print("Datos después de eliminar outliers:", data.shape)


# %%
# Convertir variables categóricas a numéricas

data = pd.get_dummies(data, drop_first=True)

print(data.head())


# %%
# =========================================
# 5. NORMALIZACIÓN
# =========================================

scaler = StandardScaler()

# Seleccionar columnas numéricas importantes
cols_to_scale = ['LotArea', 'GrLivArea', 'SalePrice']

data[cols_to_scale] = scaler.fit_transform(data[cols_to_scale])

print(data.head())


# %%
# =========================================
# 6. ANÁLISIS EXPLORATORIO
# =========================================

# Relación entre área y precio

sns.scatterplot(x='GrLivArea', y='SalePrice', data=data)
plt.title("Relación entre Área y Precio")
plt.show()


# %%
# Distribución del precio

sns.histplot(data['SalePrice'], kde=True)
plt.title("Distribución del Precio de Venta")
plt.show()


# %%
# =========================================
# DATASET FINAL LIMPIO
# =========================================

print(data.head())
print("\nDimensiones del dataset limpio:", data.shape)