# Proyecto final: Regresión lineal vectorizada con WebGPU

## Objetivo
Implementar descenso de gradiente para regresión lineal multivariable mediante compute shaders WGSL y comparar el resultado con TensorFlow.js.

## Contenido
- `index.html`: interfaz de ejecución.
- `src/main.js`: generación de datos, inicialización WebGPU, entrenamiento y comparación TensorFlow.js.
- `src/shaders.wgsl`: kernels WGSL de gradiente, actualización y evaluación.
- `article/articulo.typ`: borrador de artículo en Typst.

## Ejecución
WebGPU requiere contexto seguro (`https://` o `localhost`) y un navegador compatible.



## Nota metodológica importante
El kernel usa acumulación atómica de gradientes cuantizada a escala 100000 para permitir contribuciones concurrentes. Es una solución didáctica para mostrar paralelismo; la cuantización introduce error numérico y puede limitar la precisión. Para un artículo de investigación más robusto, se recomienda implementar reducción por workgroup en dos etapas con buffers parciales y acumulación FP32, y comparar tolerancias numéricas. No debe afirmarse equivalencia bit a bit entre implementaciones.

La aplicación mide el tiempo total del entrenamiento e incluye inicialización y transferencias. Para separar latencias, se debe medir por separado la compilación, carga/transferencia y épocas de entrenamiento. Los resultados de ejemplo no están precargados: deben obtenerse en el equipo donde se ejecute.



