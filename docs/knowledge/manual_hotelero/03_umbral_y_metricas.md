# Manual de Reputación Hotelera - Umbral de Decisión y Métricas

Guía para interpretar las salidas del clasificador de sentimiento y decidir con ellas.

## Interpretación de la confianza

La confianza es la probabilidad que el modelo asigna a la clase ganadora. Valores
cercanos a uno indican una decisión estable; valores próximos al umbral indican una
reseña ambigua, frecuente cuando convive una queja puntual con una valoración global
positiva. En esos casos la reseña se marca para revisión humana en lugar de activar
una acción automática.

## Ajuste del umbral de decisión

El umbral define cuánta probabilidad positiva se exige para etiquetar una reseña como
Positiva. Subir el umbral vuelve al modelo más estricto: más reseñas se reportan como
negativas y aumentan las alertas de calidad. Bajarlo produce el efecto contrario. El
umbral se ajusta en el servicio sin reentrenar el modelo y debe documentarse cada
cambio junto con el motivo.

## Métricas de referencia

El reporte de métricas del servicio incluye exactitud, precisión, exhaustividad y la
matriz de confusión sobre el conjunto de prueba estratificado. El modelo de regresión
logística con TF-IDF es la referencia de producción; cualquier cambio de modelo debe
compararse contra esa línea base con el mismo conjunto de prueba.

## Uso responsable de las métricas

Las métricas globales no describen el desempeño en un segmento específico. Antes de
automatizar una acción sobre un segmento se recomienda revisar una muestra de casos de
ese segmento y conservar evidencia de la revisión.
