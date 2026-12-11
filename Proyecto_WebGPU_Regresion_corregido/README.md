# Proyecto final: Regresión lineal vectorizada con WebGPU

## Objetivo
Implementar descenso de gradiente para regresión lineal multivariable mediante compute shaders WGSL y comparar el resultado con TensorFlow.js.

## Contenido
- `index.html`: interfaz de ejecución.
- `src/main.js`: generación de datos, inicialización WebGPU, entrenamiento y comparación TensorFlow.js.
- `src/shaders.wgsl`: kernels WGSL de gradiente, actualización y evaluación.
- `article/articulo.typ`: borrador de artículo científico en Typst.

## Ejecución
WebGPU requiere contexto seguro (`https://` o `localhost`) y un navegador compatible.

1. Instala Node.js.
2. En la carpeta del proyecto ejecuta: `npx http-server . -p 8080`.
3. Abre `http://localhost:8080`.
4. Selecciona N, D, épocas y tasa de aprendizaje.
5. Ejecuta WebGPU y después TensorFlow.js con la misma configuración.
6. Repite cada escenario al menos 5 veces. Registra también navegador, sistema operativo, CPU, GPU y backend de TensorFlow.js.

## Nota metodológica importante
El kernel usa acumulación atómica de gradientes cuantizada a escala 100000 para permitir contribuciones concurrentes. Es una solución didáctica para mostrar paralelismo; la cuantización introduce error numérico y puede limitar la precisión. Para un artículo de investigación más robusto, se recomienda implementar reducción por workgroup en dos etapas con buffers parciales y acumulación FP32, y comparar tolerancias numéricas. No debe afirmarse equivalencia bit a bit entre implementaciones.

La aplicación mide el tiempo total del entrenamiento e incluye inicialización y transferencias. Para separar latencias, se debe medir por separado la compilación, carga/transferencia y épocas de entrenamiento. Los resultados de ejemplo no están precargados: deben obtenerse en el equipo donde se ejecute.

## Reproducibilidad
- Datos sintéticos deterministas (semilla fija).
- Mantener idénticos N, D, épocas y tasa de aprendizaje.
- Realizar calentamiento previo y cinco o más repeticiones.
- Reportar mediana y desviación estándar.
- Evitar ejecutar otras aplicaciones intensivas durante las pruebas.

## Limitaciones
La implementación es un prototipo académico. El shader cuantiza gradientes para usar operaciones atómicas enteras; el rendimiento depende del navegador y del dispositivo. TensorFlow.js se configura con backend WebGL en este prototipo. Si se desea comparar con backend WebGPU, debe verificarse su disponibilidad en la versión instalada de TensorFlow.js y documentarse explícitamente.


## Corrección de ejecución
Se corrigió la creación de los BindGroups para que cada pipeline reciba únicamente los recursos declarados por su punto de entrada WGSL. En particular, el pipeline `update` utiliza los bindings 2, 3 y 4; enviarle también los bindings 0 y 1 provocaba un error de validación de WebGPU.

**Importante:** no abras `index.html` mediante doble clic (`file://`). Desde la carpeta del proyecto ejecuta `npx http-server . -p 8080` y abre `http://localhost:8080`. Si el comando no está disponible, instala Node.js o utiliza otro servidor estático local.
