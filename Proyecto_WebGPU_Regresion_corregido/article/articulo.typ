#set document(title: "Implementación vectorizada de regresión lineal en WebGPU y evaluación de rendimiento frente a TensorFlow")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.2cm))
#set text(font: "Libertinus Serif", size: 10pt)
#set par(justify: true, leading: 0.65em)
#align(center)[
  #text(size: 15pt, weight: "bold")[Implementación vectorizada de regresión lineal en WebGPU y evaluación de rendimiento frente a TensorFlow]
  #v(8pt)
  #text(size: 11pt)[Jesica Jocelyn Galicia Barrera]
  Maestría en Inteligencia Artificial
  #v(4pt)
  #text(size: 9pt)[TECNM Gustavo A. Madero· 2026]
]
= Resumen
Este trabajo presenta el diseño de un prototipo de regresión lineal multivariable vectorizada mediante WebGPU y el lenguaje WGSL. El algoritmo utiliza descenso de gradiente para estimar los parámetros de un modelo a partir de datos sintéticos controlados. La propuesta busca estudiar la ejecución paralela de operaciones asociadas al cálculo del gradiente directamente en el navegador y establecer un protocolo de comparación con TensorFlow.js. Se describen la formulación matemática, la organización de buffers, los kernels de cómputo y las métricas necesarias para evaluar tiempo de ejecución, error de predicción y escalabilidad. El prototipo permite modificar el número de registros, características y épocas, y genera datos deterministas para favorecer la reproducibilidad. Debido a que los tiempos dependen del hardware y del navegador, las mediciones deben realizarse en el equipo experimental y reportarse junto con sus características. Se discuten además las limitaciones de la acumulación atómica cuantizada empleada en esta versión y la necesidad de una reducción FP32 en dos etapas para una evaluación de precisión más rigurosa.

*Palabras clave:* WebGPU, WGSL, regresión lineal, GPU, descenso de gradiente, TensorFlow.js.

= 1. Introducción
El aprendizaje automático se ha extendido a aplicaciones que requieren procesar información cerca del usuario, como sistemas de recomendación, analítica interactiva y herramientas educativas. En este escenario, el navegador constituye una plataforma de ejecución relevante porque permite utilizar recursos locales sin trasladar necesariamente todos los datos a un servidor. Sin embargo, el rendimiento depende de la capacidad de cómputo disponible y de la eficiencia con la que se aprovechan los recursos de hardware.

WebGL permitió realizar cómputo general mediante shaders gráficos, aunque su diseño está orientado principalmente al procesamiento gráfico. WebGPU ofrece una interfaz más moderna para acceder a recursos de GPU y ejecutar cómputo mediante pipelines específicos. WGSL es el lenguaje de sombreadores asociado con WebGPU. Estas características motivan estudiar su aplicación en algoritmos de aprendizaje automático.

El problema abordado consiste en determinar cómo implementar el descenso de gradiente de una regresión lineal multivariable en WebGPU y cómo evaluar su comportamiento frente a una biblioteca de aprendizaje automático ampliamente utilizada. Las contribuciones del proyecto son: (1) un prototipo de entrenamiento en navegador; (2) una descripción del flujo de datos entre CPU y GPU; y (3) un protocolo reproducible de evaluación con distintas escalas de datos.

= 2. Trabajos relacionados
Las bibliotecas de aprendizaje automático ofrecen abstracciones para tensores, diferenciación automática y ejecución sobre distintos dispositivos. TensorFlow.js permite construir y ejecutar modelos desde JavaScript y dispone de backends que pueden aprovechar aceleración disponible en el navegador. Por otro lado, WebGPU proporciona una API de bajo nivel que permite controlar buffers, pipelines y dispatches de cómputo.

La diferencia principal entre una biblioteca de alto nivel y una implementación nativa es el nivel de control. TensorFlow.js simplifica la construcción del modelo, mientras que WebGPU permite definir explícitamente los kernels y la organización de los datos. Esta flexibilidad también implica mayor responsabilidad sobre sincronización, memoria, precisión numérica y validación.

= 3. Arquitectura de regresión lineal vectorizada en WebGPU
== 3.1 Formulación matemática
Sea una matriz de características \(X \in \mathbb{R}^{N \times D}\), un vector objetivo \(y \in \mathbb{R}^{N}\) y un vector de parámetros \(\theta \in \mathbb{R}^{D+1}\). Se agrega una columna de unos a \(X\) para representar el término independiente. La predicción es:

$ hat(y) = X theta $

La función de costo de error cuadrático medio es:

$ J(theta) = 1/(2N) sum_(i=1)^N (hat(y)_i-y_i)^2 $

El gradiente respecto de los parámetros es:

$ nabla J(theta) = 1/N X^T (X theta-y) $

La actualización por descenso de gradiente se expresa como:

$ theta := theta - alpha/N X^T(X theta-y) $

donde \(\alpha\) representa la tasa de aprendizaje. El procedimiento se repite durante un número fijo de épocas.

== 3.2 Flujo de cómputo
La aplicación inicializa un adaptador y un dispositivo WebGPU. Los datos de entrada y el vector objetivo se transfieren a storage buffers; los parámetros se almacenan en otro buffer y los valores de configuración se proporcionan mediante un uniform buffer. El primer kernel calcula las contribuciones al gradiente en paralelo por registro. El segundo actualiza los parámetros. Un kernel adicional permite acumular el error para la evaluación.

En la versión prototipo, la acumulación paralela se realiza mediante operaciones atómicas enteras después de cuantizar temporalmente los valores de punto flotante. Esta decisión facilita demostrar concurrencia, pero introduce error de cuantización y no equivale a una reducción FP32 exacta. Por ello, los resultados deben interpretarse como evaluación de un prototipo y no como prueba definitiva de superioridad numérica.

== 3.3 Complejidad
El cálculo del gradiente requiere aproximadamente \(O(ND)\) operaciones por época. El volumen de datos de características es proporcional a \(ND\). La GPU puede distribuir el trabajo entre múltiples invocaciones, aunque la transferencia de datos, la sincronización y las operaciones atómicas pueden reducir la ganancia para conjuntos pequeños.

= 4. Configuración experimental y evaluación
== 4.1 Entorno
El entorno debe documentar: modelo de CPU, modelo de GPU, memoria RAM, sistema operativo, versión del navegador, versión de TensorFlow.js y backend utilizado. Estos datos se completarán al ejecutar el prototipo.

== 4.2 Datos y metodología
Se generan datos sintéticos deterministas con la relación aproximada \(y=2+\sum_{j=1}^{D}0.15j x_j+\epsilon\), donde las características se distribuyen en el intervalo [-1,1] y \(\epsilon\) es ruido pequeño. Se proponen tamaños \(N \in \{10^3,10^4,10^5,10^6\}\) y dimensiones entre 2 y 100. Para una comparación justa se mantienen iguales los datos, el número de épocas y la tasa de aprendizaje.

Cada escenario debe ejecutarse al menos cinco veces, después de una ejecución de calentamiento. Se reportará mediana y desviación estándar. Se medirán por separado inicialización/compilación, transferencia CPU-GPU y entrenamiento. El tiempo total por sí solo no permite identificar el costo de cada etapa.

== 4.3 Métricas
El error cuadrático medio se calcula como:

$ MSE = 1/N sum_(i=1)^N (y_i-hat(y)_i)^2 $

El coeficiente de determinación es:

$ R^2 = 1 - (sum_i (y_i-hat(y)_i)^2)/(sum_i (y_i-bar(y))^2) $

La aceleración relativa se define como \(S=T_{ref}/T_{WebGPU}\). Un valor mayor que uno indica que WebGPU fue más rápido para el escenario medido. El punto de equilibrio (break-even) corresponde al menor tamaño de datos en el que el tiempo total de WebGPU resulta inferior al de la implementación de referencia.

== 4.4 Tabla de resultados experimentales
#table(
  columns: 5,
  [N], [D], [WebGPU (ms)], [TensorFlow.js (ms)], [MSE / R²],
  [1,000], [2–100], [Pendiente], [Pendiente], [Pendiente],
  [10,000], [2–100], [Pendiente], [Pendiente], [Pendiente],
  [100,000], [2–100], [Pendiente], [Pendiente], [Pendiente],
  [1,000,000], [2–100], [Pendiente], [Pendiente], [Pendiente],
)
#text(size: 9pt, style: "italic")[Nota: completar esta tabla con mediciones obtenidas en el equipo de pruebas. No se deben interpretar los campos pendientes como resultados experimentales.]

= 5. Discusión
El rendimiento de WebGPU no puede evaluarse únicamente por la velocidad del kernel. La inicialización del dispositivo, la compilación de shaders, la transferencia de datos y la sincronización forman parte del costo de ejecución. Por este motivo, es posible que los conjuntos pequeños no aprovechen la GPU, mientras que los conjuntos grandes podrían amortizar los costos iniciales.

La comparación también debe considerar la precisión. La implementación didáctica utiliza acumulación atómica cuantizada, mientras que TensorFlow.js puede emplear operaciones y estrategias internas distintas. En consecuencia, se recomienda comparar MSE y \(R^2\), definir una tolerancia numérica y mejorar el shader mediante una reducción paralela por workgroup en dos etapas antes de formular conclusiones definitivas.

= 6. Conclusiones y trabajo futuro
Se diseñó un prototipo que muestra cómo organizar un proceso de regresión lineal en WebGPU mediante kernels WGSL y buffers explícitos. La propuesta permite modificar el tamaño del conjunto de datos y el número de características, así como contrastar el modelo con TensorFlow.js. El proyecto establece una metodología para medir rendimiento, precisión y punto de equilibrio.

No es posible concluir que WebGPU supera a TensorFlow.js sin ejecutar las pruebas en un equipo concreto y analizar sus resultados. Como trabajo futuro se propone implementar reducción FP32 jerárquica, medir por separado las etapas del pipeline, ampliar la comparación a backend WebGPU de TensorFlow.js y evaluar regresión logística y redes neuronales sencillas.

= Referencias
1. W3C. WebGPU. W3C Working Draft. https://www.w3.org/TR/webgpu/
2. W3C. WebGPU Shading Language (WGSL). https://www.w3.org/TR/WGSL/
3. Google. TensorFlow.js: Machine Learning for JavaScript. https://www.tensorflow.org/js
4. Goodfellow I, Bengio Y, Courville A. *Deep Learning*. MIT Press; 2016.
5. Bishop CM. *Pattern Recognition and Machine Learning*. Springer; 2006.
6. Hastie T, Tibshirani R, Friedman J. *The Elements of Statistical Learning*. 2nd ed. Springer; 2009.
7. Murphy KP. *Machine Learning: A Probabilistic Perspective*. MIT Press; 2012.
8. Ruder S. An overview of gradient descent optimization algorithms. arXiv:1609.04747; 2016.
9. Bottou L, Curtis FE, Nocedal J. Optimization methods for large-scale machine learning. SIAM Review. 2018;60(2):223–311.
10. Abadi M, et al. TensorFlow: A system for large-scale machine learning. OSDI. 2016.
11. Baydin AG, Pearlmutter BA, Radul AA, Siskind JM. Automatic differentiation in machine learning: a survey. JMLR. 2018;18(153):1–43.
12. Nickolls J, Buck I, Garland M, Skadron K. Scalable parallel programming with CUDA. Queue. 2008;6(2):40–53.
13. Owens JD, et al. A survey of general-purpose computation on graphics hardware. Computer Graphics Forum. 2007;26(1):80–113.
14. Khronos Group. WebGL Specification. https://www.khronos.org/registry/webgl/specs/latest/2.0/
15. MDN Web Docs. WebGPU API. https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API
