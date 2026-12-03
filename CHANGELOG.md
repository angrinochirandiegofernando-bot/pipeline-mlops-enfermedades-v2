# CHANGELOG: propuesta del pipeline MLOps

Este archivo registra los cambios entre la **propuesta original (v1.0.0, semana 1)** y la **reestructuración (v2.0.0, semanas 5-6)**.

El formato se basa en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/), y las versiones siguen el [versionado semántico](https://semver.org/lang/es/):

- **MAJOR** cambia cuando se modifica la arquitectura o la formulación del problema.
- **MINOR** cambia cuando se agregan etapas o tecnologías sin romper lo anterior.
- **PATCH** cambia en correcciones de redacción o de datos.

Tipos de cambio usados: **Añadido**, **Cambiado**, **Eliminado**, **Mantenido** (lo que se conservó a propósito) y **Corregido**. Cada cambio indica su **motivo**.

La propuesta original se conserva sin modificaciones en [`docs/v1/Pipeline_MLOps_v1.pdf`](docs/v1/Pipeline_MLOps_v1.pdf).

---

## Resumen visual

| v1.0.0 (semana 1) | v2.0.0 (semanas 5-6) |
|---|---|
| ![Diagrama v1](docs/v1/pipeline_v1_original.png) | ![Diagrama v2](docs/img/pipeline_v2_general.png) |
| 11 etapas en una sola secuencia, sin tecnologías concretas | 20 pasos en 4 carriles (Datos, Modelado, CI/CD y despliegue, Operación), cada uno con sus tecnologías |
| Documento PDF de 5 páginas de contenido | README en el repositorio, más diagrama como código y CHANGELOG |

### Cifras del cambio

| Aspecto | v1.0.0 | v2.0.0 |
|---|---|---|
| Etapas o pasos documentados | 11 | 20 pasos en 17 etapas (E0–E16) |
| Supuestos explícitos | 0 | 16 (S-01 a S-16) |
| Tecnologías concretas con justificación | 0 (solo ejemplos sueltos: MLflow, Docker) | 31 (tabla 4.1, con alternativas descartadas) |
| Quality gates con umbral | 0 (solo "umbrales acordados") | 1 por etapa, con 9 umbrales de evaluación |
| Modos de despliegue | 1 (genérico: "imagen Docker + API") | 2 (local sin conexión, y servidor/nube) más on-premise |
| Disparadores de reentrenamiento | 4, descritos de forma general | 6, cada uno con condición y alcance |
| Diagramas | 1 (estático) | 1 general (generado con código) + 3 diagramas de flujo Mermaid |

---

## [2.0.0] - 2026-12-02

Reestructuración completa a partir de lo aprendido en el curso: Docker (U1), GitHub y CI/CD (U2) y el ciclo de vida completo de MLOps.

### Añadido

#### Estructura y documentación
- **Sección de supuestos** (S-01 a S-16), con la implicación de cada uno.
  *Motivo:* la v1 no declaraba supuestos, y el enunciado es abierto. Sin supuestos, cada lector interpretaba el problema a su manera.
- **Plantilla única por etapa** (objetivo, entradas, proceso, tecnologías, decisiones, supuestos, salidas y criterio de salida).
  *Motivo:* la v1 describía cada etapa en uno o dos párrafos, lo que no basta para que un equipo la implemente.
- **Formulación del problema como tres salidas concretas** (sección 1.2): probabilidad de enfermedad con nivel de severidad, top-5 de enfermedades comunes y alerta de enfermedad huérfana con top-10 de candidatas.
  *Motivo:* la v1 hablaba de "predecir si es posible que sufra alguna enfermedad", sin definir qué devuelve el sistema.
- **Indicadores de éxito** del proyecto (sección 1.5) y tabla de **alcance**: qué incluye y qué no.
- Secciones nuevas: **roles y responsabilidades** (7), **plan por fases** (8), **riesgos y mitigaciones** (9) y **relación con las unidades del curso** (10).
- **Diagrama como código** (`docs/diagramas/generar_diagrama.py`).
  *Motivo:* el diagrama se versiona y se regenera igual que el resto del proyecto.

#### Datos
- **Etapa de validación de datos (E3)** con contratos en **Pandera** y **cuarentena** de lotes inválidos.
  *Motivo:* la v1 mencionaba "validación de esquemas" dentro de la limpieza, sin herramienta ni regla de bloqueo.
- **Seudonimización en origen** (SHA-256 con sal, dentro de la IPS) y **Presidio** para el texto libre.
  *Motivo:* la v1 decía "anonimización" sin explicar cómo unir la consulta con el diagnóstico confirmado semanas después (S-05).
- **Versionado de datos con DVC** y estructura del lago de datos (`landing/`, `quarantine/`, `validated/`, `features/`, `knowledge/`) con políticas de retención.
- **Orquestación con Apache Airflow** (DAG por fuente y DAG de entrenamiento).
  *Motivo:* la v1 no indicaba cómo se automatizan y programan las etapas.
- **Bases de conocimiento como fuente de primera clase** (HPO y Orphanet), con versionado propio.
- **Reglas de etiquetado de severidad** versionadas (S-06).

#### Modelado y evaluación
- **Modelo dual**: módulo A (supervisado, LightGBM) para enfermedades comunes y módulo B (similitud fenotípica HPO + few-shot con redes prototípicas) para huérfanas, con regla explícita de **disparo de la alerta huérfana**.
  *Motivo:* la v1 listaba estrategias (transfer learning, few-shot, conocimiento) sin decir cómo se combinan.
- **Línea base obligatoria** (regresión logística) y **calibración isotónica** de probabilidades.
- **Esquema de validación en 5 niveles**: partición por paciente, validación temporal, *leave-one-IPS-out*, *leave-one-case-out* para huérfanas y revisión clínica.
- **9 umbrales del quality gate** (recall ≥ 0,90, ECE ≤ 0,05, top-10 recall ≥ 0,60, brecha entre subgrupos ≤ 5 p.p., entre otros) y regla de **no inferioridad frente al champion**.
- **Equidad** con Fairlearn como criterio bloqueante.
- **Seguimiento de experimentos** con MLflow Tracking y **ajuste de hiperparámetros** con Optuna.
- **Model card** automática por versión, con fecha de caducidad (120 días).

#### CI/CD y despliegue
- **CI/CD con GitHub Actions** (4 workflows: `ci.yml`, `cd.yml`, `modelo-aprobado.yml`, `infra.yml`), basado en el workflow de la U2.
  *Motivo:* la v1 decía "pipeline de CI/CD con pruebas automáticas" sin herramientas ni pasos.
- **GHCR** como registro de imágenes, con etiquetas SemVer y **firma con cosign**.
- **Escaneo de vulnerabilidades** con Trivy y calidad de código con ruff + pytest.
- **Dos modos de despliegue** con la misma imagen:
  - **modo local**: PC del médico, sin conexión, con requisitos mínimos, sincronización opcional y caducidad del modelo;
  - **modo servidor/nube**: ECS Fargate o Docker Compose on-premise.

  *Motivo:* es una restricción nueva del enunciado de las semanas 5-6.
- **Staging con modo sombra** (7 días), **canary** (10 % → 100 %) y aprobación manual mediante *environments* de GitHub.
- **Infraestructura como código** con Terraform y **equivalencias entre proveedores** (AWS, Azure, GCP y on-premise).
- **Autenticación** con Keycloak (OIDC) y roles.

#### Operación
- **Contrato de la API v2** (`POST /v2/predecir`) con ejemplos de JSON, y rutas `/v2/modelo`, `/v2/retroalimentacion` y `/metrics`.
- **Esquema del registro de predicciones** y de la **retroalimentación del médico**.
- **Monitoreo en 6 niveles** (servicio, datos, predicciones, desempeño real, equidad y retroalimentación), cada uno con herramienta, frecuencia y umbral de alerta.
- **Alertas** con Grafana Alerting hacia Teams y correo, con responsable y registro en *issues*.
- **Tabla de disparadores de reentrenamiento** (6 disparadores), con su condición y el módulo que se reentrena.
- **Sección de seguridad** con controles por riesgo, basada en el OWASP API Security Top 10.

### Cambiado

| Elemento | v1.0.0 | v2.0.0 | Motivo |
|---|---|---|---|
| Forma de entrega | PDF + PNG en un ZIP | Repositorio GitHub con README, CHANGELOG y diagrama | Lo exige el enunciado, y un repositorio es versionable y revisable con PR, como en la U2 |
| Organización del diagrama | 11 cajas en serpentina sin tecnologías | 4 carriles con 20 pasos, cada uno con sus tecnologías | Mostrar quién hace qué y con qué herramienta |
| Tecnologías | Opcionales; solo se mencionaban MLflow y Docker como ejemplo | Obligatorias, con alternativa considerada y justificación | Requisito del enunciado |
| Severidad | No definida en el pipeline (el prototipo de la U1 tenía 4 estados) | 5 niveles, incluido `ENFERMEDAD TERMINAL` (agregado en la U2), con regla de etiquetado | Coherencia con el servicio evolucionado en la U2 |
| Almacenamiento | "Data lake + feature store" (caja 4 del diagrama v1) | Lago de datos en S3 con DVC, **sin feature store** | Las variables llegan en la petición y el `Pipeline` empaquetado evita el *skew*. Se documenta cuándo adoptarlo |
| Desbalance de clases | Pesos de clase, SMOTE sobre el conjunto de entrenamiento y ajuste de umbral, presentados como opciones equivalentes | Pesos de clase y ajuste de umbral como estrategia por defecto. SMOTE solo como experimento, aplicado **dentro de cada pliegue** de la validación cruzada | Aplicar SMOTE una sola vez antes de la validación cruzada filtra información entre pliegues, y la validez clínica de pacientes sintéticos es discutible |
| Modelos candidatos | Estrategia jerárquica: regresión logística como base, luego Random Forest y XGBoost, luego redes neuronales, sin elegir un modelo principal | **LightGBM** como principal, XGBoost como alternativa, regresión logística como base obligatoria y Random Forest solo como comparación | Se decide un modelo principal, justificado por el tipo de datos, la inferencia en CPU del modo local y el tamaño de la imagen |
| Registro de modelos | "Versión, métricas, linaje y aprobación clínica" | MLflow Model Registry con alias champion/challenger, model card y aprobación registrada | Herramienta concreta, con el mecanismo de promoción y de *rollback* |
| API de inferencia | Flask (prototipo U1/U2) | FastAPI con validación Pydantic y OpenAPI; ruta versionada `/v2` | Validación más estricta, documentación automática y mejor rendimiento. `/predecir` se mantiene durante la transición |
| Despliegue | "Imagen Docker + API REST + web, CI/CD, canary" | Staging → sombra → canary → producción, más modo local por sedes piloto | Proceso concreto, con criterios para avanzar |
| Monitoreo de deriva | "PSI o Kolmogórov-Smirnov" sin umbrales | Evidently con PSI > 0,2 (o > 0,1 en 3 variables) y umbrales para predicciones, desempeño y equidad | Umbrales accionables |
| Reentrenamiento | "Por calendario, deriva, caída o nuevos casos" | 6 disparadores con condición concreta, ventana de datos definida (24 meses para A, todos los casos para B) y aprobación obligatoria | Que el reentrenamiento sea una regla y no una intención |
| Privacidad | "Anonimización o seudonimización, cifrado, control de acceso" | Seudonimización **en la IPS**, sal en Secrets Manager, retención por zona y controles por riesgo | Detallar el *cómo* y el *dónde* |

### Eliminado

- **Feature store** como componente obligatorio.
  *Motivo:* no aporta valor con variables que llegan en cada petición. Queda documentado en la tabla 4.3 junto con el criterio para adoptarlo.
- **Aumento de datos sintéticos** como una de las cuatro estrategias para enfermedades huérfanas.
  *Motivo:* la similitud fenotípica HPO cubre ese vacío sin inventar pacientes y se apoya en conocimiento curado por expertos. Generar casos sintéticos de enfermedades que casi nadie ha visto es difícil de validar clínicamente.
- **Redes neuronales para datos multimodales.**
  *Motivo:* la v2 excluye los datos multimodales del alcance (imágenes, señales, genómica). Las redes neuronales se conservan solo para el componente few-shot del módulo B, y se sirven en ONNX.

### Mantenido (decisiones de la v1 que siguen vigentes)

- El **flujo general** de fuentes → ingesta → limpieza → almacenamiento → entrenamiento → validación → registro → despliegue → predicción → monitoreo → reentrenamiento (ahora detallado en 20 pasos).
- La **prioridad del recall** (sensibilidad) para minimizar falsos negativos.
- La **evaluación por tipo de enfermedad** y no solo global.
- La **validación externa** con datos de otras instituciones (ahora *leave-one-IPS-out*).
- La **partición estratificada por paciente** para evitar fugas, y la **regresión logística como línea base**.
- La **liberación gradual** (canary o modo sombra), ahora combinando ambos en secuencia y con criterios para avanzar.
- **HL7 FHIR** para la interoperabilidad y **HPO** para codificar síntomas.
- La **supervisión humana**: la decisión final siempre es del médico.
- El **aprendizaje federado** como opción, ahora ubicado en la fase 4 del plan, con su condición de adopción.
- **Docker** como unidad de despliegue (desde la U1).

### Corregido

- La v1 no conectaba el pipeline con el prototipo Docker más allá de un párrafo. La v2 incluye una tabla de correspondencia con las unidades del curso (sección 10).
- La v1 hablaba de "umbrales acordados con el equipo clínico" sin proponer valores. La v2 propone valores iniciales, marcados como supuestos a validar (S-13).

---

## [1.0.0] - 2026-11-08

Propuesta original (semana 1), entregada como `Pipeline_MLOps.pdf` y conservada en [`docs/v1/`](docs/v1/).

### Contenido

- Introducción y objetivos.
- Diagrama de 11 etapas en serpentina: fuentes, ingesta, limpieza y procesamiento, almacenamiento, entrenamiento, validación, registro, despliegue, predicción, monitoreo y reentrenamiento.
- Descripción general en tres fases: diseño, desarrollo y producción.
- Tabla comparativa entre enfermedades comunes y huérfanas.
- Métricas propuestas: sensibilidad, especificidad, precisión, F1 y matriz de confusión.
- Conclusiones y 20 referencias.
- Prototipo Docker asociado (Flask, `/predecir`, `/health`, 4 estados de salud), evolucionado en la U2 con la categoría TERMINAL, las estadísticas y CI/CD a GHCR.
