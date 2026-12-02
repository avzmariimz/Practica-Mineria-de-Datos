# ================================
# PRACTICA MINERIA DE DATOS
# Dataset: Titanic (Kaggle)
# Desarrollado en Visual Studio Code
# ================================

# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler


def main():

    print("Cargando dataset...")

    # Cargar datos
    data = pd.read_csv("train.csv")

    print("\nPrimeras filas:")
    print(data.head(15))

    print("\nTipos de datos:")
    print(data.dtypes)

    print("\nInformación general:")
    print(data.info())

    print("\nResumen estadístico:")
    print(data.describe())

    print("\nValores faltantes:")
    print(data.isnull().sum())

    # Visualización de valores nulos
    sns.heatmap(data.isnull(), cbar=False)
    plt.title("Mapa de valores nulos")
    plt.show()

    # Outliers
    sns.boxplot(x=data['Age'])
    plt.title("Outliers en Edad")
    plt.show()

    sns.boxplot(x=data['Fare'])
    plt.title("Outliers en Tarifa")
    plt.show()

    # Limpieza de datos
    data['Age'].fillna(data['Age'].mean(), inplace=True)
    data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

    data.drop('Cabin', axis=1, inplace=True)

    # Tratamiento de outliers
    Q1 = data['Fare'].quantile(0.25)
    Q3 = data['Fare'].quantile(0.75)
    IQR = Q3 - Q1

    data = data[(data['Fare'] >= Q1 - 1.5 * IQR) &
                (data['Fare'] <= Q3 + 1.5 * IQR)]

    # Variables categóricas
    data = pd.get_dummies(data, columns=['Sex', 'Embarked'], drop_first=True)

    # Eliminar columnas irrelevantes
    data.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

    # Normalización
    scaler = StandardScaler()
    data[['Age', 'Fare']] = scaler.fit_transform(data[['Age', 'Fare']])

    print("\nDataset después de limpieza:")
    print(data.head())

    # Visualizaciones finales
    sns.countplot(x='Survived', hue='Sex_male', data=data)
    plt.title("Supervivencia por sexo")
    plt.show()

    sns.countplot(x='Pclass', hue='Survived', data=data)
    plt.title("Supervivencia por clase")
    plt.show()

    print("\nProceso finalizado correctamente.")


if __name__ == "__main__":
    main()