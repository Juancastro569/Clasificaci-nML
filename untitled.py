# Importar librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# --- 1. Cargar y preparar el Dataset ---
print("Cargando el dataset Iris...")
iris = load_iris()
X = iris.data  # Características
y = iris.target # Etiquetas (Clase objetivo)

# Dividir el dataset en conjunto de entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Tamaño del conjunto de entrenamiento: {X_train.shape[0]} muestras")
print(f"Tamaño del conjunto de prueba: {X_test.shape[0]} muestras\n")


# --- 2. Entrenar los Modelos ---

# Algoritmo 1: Regresión Logística (RL)
print("Entrenando Regresión Logística...")
# max_iter=200 es para asegurar que el algoritmo converja
modelo_rl = LogisticRegression(max_iter=200, random_state=42) 
modelo_rl.fit(X_train, y_train)

# Algoritmo 2: Árbol de Decisión (AD)
print("Entrenando Árbol de Decisión...")
modelo_ad = DecisionTreeClassifier(random_state=42)
modelo_ad.fit(X_train, y_train)


# --- 3. Predecir y Evaluar los Resultados ---

# Predicciones
y_pred_rl = modelo_rl.predict(X_test)
y_pred_ad = modelo_ad.predict(X_test)


# Evaluación de Regresión Logística
print("\n--- Resultados de Regresión Logística ---")
precision_rl = accuracy_score(y_test, y_pred_rl)
matriz_confusion_rl = confusion_matrix(y_test, y_pred_rl)
print(f"Precisión (Accuracy): {precision_rl:.4f}")
print("Matriz de Confusión:\n", matriz_confusion_rl)

# Evaluación de Árbol de Decisión
print("\n--- Resultados de Árbol de Decisión ---")
precision_ad = accuracy_score(y_test, y_pred_ad)
matriz_confusion_ad = confusion_matrix(y_test, y_pred_ad)
print(f"Precisión (Accuracy): {precision_ad:.4f}")
print("Matriz de Confusión:\n", matriz_confusion_ad)


# --- 4. Visualización de Matriz de Confusión ---

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Visualizar Matriz RL
disp_rl = ConfusionMatrixDisplay(confusion_matrix=matriz_confusion_rl, display_labels=iris.target_names)
disp_rl.plot(ax=axes[0])
axes[0].set_title(f"Regresión Logística (Acc: {precision_rl:.4f})")

# Visualizar Matriz AD
disp_ad = ConfusionMatrixDisplay(confusion_matrix=matriz_confusion_ad, display_labels=iris.target_names)
disp_ad.plot(ax=axes[1])
axes[1].set_title(f"Árbol de Decisión (Acc: {precision_ad:.4f})")

plt.tight_layout()

# Opcional: Mostrar o guardar la figura
# plt.show() 
plt.savefig('matrices_confusion.png')
print("\nGráfico de matrices de confusión guardado como 'matrices_confusion.png'")