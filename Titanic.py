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
print(data.isnull().sum())


# %%
# Visualización de valores nulos

sns.heatmap(data.isnull(), cbar=False)
plt.title("Mapa de valores nulos")
plt.show()


# %%
# Outliers en edad

sns.boxplot(x=data['Age'])
plt.title("Outliers en Edad")
plt.show()


# %%
# Outliers en tarifa

sns.boxplot(x=data['Fare'])
plt.title("Outliers en Tarifa")
plt.show()


# %%
# =========================================
# 4. LIMPIEZA DE DATOS
# =========================================

# Manejo de valores faltantes

data['Age'].fillna(data['Age'].mean(), inplace=True)
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

print("Valores nulos después de limpieza:")
print(data.isnull().sum())


# %%
# Eliminar columna con muchos valores faltantes

data.drop('Cabin', axis=1, inplace=True)


# %%
# Tratamiento de outliers en Fare

Q1 = data['Fare'].quantile(0.25)
Q3 = data['Fare'].quantile(0.75)

IQR = Q3 - Q1

data = data[(data['Fare'] >= Q1 - 1.5 * IQR) &
            (data['Fare'] <= Q3 + 1.5 * IQR)]

print("Datos después de eliminar outliers:", data.shape)


# %%
# Convertir variables categóricas a numéricas

data = pd.get_dummies(data, columns=['Sex','Embarked'], drop_first=True)

print(data.head())


# %%
# Eliminar columnas irrelevantes

data.drop(['PassengerId','Name','Ticket'], axis=1, inplace=True)

print(data.head())


# %%
# Normalización de datos

scaler = StandardScaler()

data[['Age','Fare']] = scaler.fit_transform(data[['Age','Fare']])

print(data.head())


# %%
# =========================================
# 5. ANÁLISIS EXPLORATORIO
# =========================================

# Supervivencia por sexo

sns.countplot(x='Survived', hue='Sex_male', data=data)
plt.title("Supervivencia por sexo")
plt.show()


# %%
# Supervivencia por clase

sns.countplot(x='Pclass', hue='Survived', data=data)
plt.title("Supervivencia por clase")
plt.show()


# %%
# =========================================
# DATASET FINAL LIMPIO
# =========================================

print(data.head())
print("\nDimensiones del dataset limpio:", data.shape)