# Predicción de Clientes Detractores en E-Commerce (Olist Brasil)

**Entrega Final - Datascience II**  
**Autor:** Santiago Mora Ortiz

## Contexto y objetivo
En plataformas de e-commerce y marketplaces, la experiencia poscompra define gran parte de la retención del cliente. En la primera entrega se analizaron los pedidos de Olist (Brasil, 2016-2018) para identificar qué factores operativos generaban reseñas negativas de 1 o 2 estrellas (clientes detractores).

En esta entrega final pasamos del análisis exploratorio a un sistema de Machine Learning de clasificación binaria capaz de estimar la probabilidad de que un pedido recién entregado termine en una reseña negativa, antes de que el cliente la publique. El objetivo es darle al equipo de Experiencia al Cliente (CX) y Operaciones una señal temprana para intervenir de forma proactiva.

## Datos y enfoque anti-leakage
- **Fuentes:** tablas relacionales de Olist en Kaggle (órdenes, ítems, productos, clientes, vendedores, reseñas, pagos y geolocalización) enriquecidas con la tasa de cambio BRL/USD vía API pública.
- **Granularidad:** consolidación a 1 fila por pedido (95,824 pedidos entregados, sin duplicados de order_id), con una tasa base de 12.77% de clientes detractores.
- **Prevención de data leakage:** exclusión total de variables de reseña en las features, split estratificado 80/20 (76,659 train / 19,165 test), preprocesamiento encapsulado en ColumnTransformer + Pipeline (SimpleImputer, RobustScaler y OneHotEncoder ajustados solo sobre train) y selección de umbral out-of-fold.

## Metodología y modelos evaluados
Se construyeron variables de ingeniería de atributos sobre tiempos logísticos (retraso frente a la promesa, demora de despacho del vendedor, tiempo en correo), geografía (distancia Haversine vendedor-comprador y velocidad de entrega), complejidad del pedido (multi-ítem y multi-vendedor), características físicas de la carga y estacionalidad.

Se compararon 5 modelos mediante validación cruzada estratificada (StratifiedKFold, k=5) usando PR-AUC como métrica principal por el desbalance de clases:
- Regresión Logística (baseline lineal)
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

Posteriormente se optimizaron los hiperparámetros de LightGBM y XGBoost con RandomizedSearchCV y se evaluó un Stacking Ensemble combinando los modelos optimizados con Regresión Logística.

## Resultados principales (evaluación final en X_test)
El modelo ganador fue **LightGBM Optimizado** con umbral de decisión ajustado a **0.381** (elegido en validación cruzada sin mirar el conjunto de prueba):
- **PR-AUC:** 0.4944 (frente a 0.4369 en Regresión Logística y 0.128 de tasa base)
- **ROC-AUC:** 0.7722
- **F1-Score:** 0.4906
- **Recall (detractores):** 44.1%
- **Precision (detractores):** 55.3%

## Explicabilidad con SHAP y hallazgos de negocio
El análisis SHAP sobre el modelo seleccionado confirmó los principales detonantes de insatisfacción:
1. **Incumplimiento de la promesa de entrega:** el desvío frente a la fecha estimada y los días de tránsito real son las variables con mayor peso en el modelo.
2. **Complejidad del pedido:** la cantidad de ítems aparece en el Top 3 global de SHAP; los pedidos multi-ítem duplican la tasa de detractores (26.7%) y los multi-vendedor la casi cuadruplican (47.3%).
3. **Despacho del vendedor y geografía:** la demora del vendedor en entregar al transportista, la ubicación geográfica, la velocidad de traslado y el volumen del paquete explican gran parte del riesgo restante, mientras que el flete relativo y la estacionalidad aislada tienen un impacto secundario.

## Tecnologías utilizadas
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, LightGBM y SHAP.
