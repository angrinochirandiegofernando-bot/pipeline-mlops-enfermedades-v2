# Pipeline MLOps v2: predicción de enfermedades comunes y huérfanas a partir de síntomas

**Reestructuración del pipeline end-to-end propuesto en la semana 1.**
Curso *Machine Learning Operations – MLOps 262*, Maestría en Ingeniería de la Investigación, Universidad Icesi.
Autor: Diego Angrino · Versión de la propuesta: **2.0.0** (diciembre de 2026) · Cambios respecto a la v1: [CHANGELOG.md](CHANGELOG.md)

> Este documento está pensado para que un equipo de ML pueda **evaluar y poner en marcha** el pipeline sin interpretar nada por su cuenta. Cada etapa declara su objetivo, sus entradas y salidas, las tecnologías elegidas con su justificación, los supuestos de los que depende y el criterio que debe cumplir para pasar a la siguiente etapa. Todos los umbrales numéricos son **supuestos de diseño**: deben acordarse con el comité clínico y no son resultados experimentales.

![Diagrama general del pipeline MLOps v2](docs/img/pipeline_v2_general.png)

*Figura 1. Diagrama general del pipeline v2: 20 pasos agrupados en 4 carriles (Datos, Modelado, CI/CD y despliegue, Operación), más la gobernanza transversal. El diagrama se genera con código en [`docs/diagramas/generar_diagrama.py`](docs/diagramas/generar_diagrama.py).*

---

## Tabla de contenido

1. [Problema y objetivos](#1-problema-y-objetivos)
2. [Supuestos](#2-supuestos)
3. [Arquitectura general](#3-arquitectura-general)
4. [Stack tecnológico y justificación](#4-stack-tecnológico-y-justificación)
5. [Etapas del pipeline en detalle](#5-etapas-del-pipeline-en-detalle)
   - [E0. Diseño del problema y gobernanza](#e0-diseño-del-problema-y-gobernanza)
   - [E1. Fuentes de datos](#e1-fuentes-de-datos-paso-1)
   - [E2. Ingesta y anonimización](#e2-ingesta-y-anonimización-paso-2)
   - [E3. Validación de datos](#e3-validación-de-datos-paso-3)
   - [E4. Procesamiento e ingeniería de características](#e4-procesamiento-e-ingeniería-de-características-paso-4)
   - [E5. Almacenamiento y versionado](#e5-almacenamiento-y-versionado-paso-5)
   - [E6. Experimentación y orquestación del entrenamiento](#e6-experimentación-y-orquestación-del-entrenamiento-paso-6)
   - [E7. Modelado dual: enfermedades comunes y huérfanas](#e7-modelado-dual-enfermedades-comunes-y-huérfanas-paso-7)
   - [E8. Evaluación y validación](#e8-evaluación-y-validación-paso-8)
   - [E9. Registro del modelo](#e9-registro-del-modelo-paso-9)
   - [E10. Empaquetado](#e10-empaquetado-paso-10)
   - [E11. CI/CD y registro de imágenes](#e11-cicd-y-registro-de-imágenes-pasos-11-y-12)
   - [E12. Despliegue: staging, modo servidor y modo local](#e12-despliegue-staging-modo-servidor-y-modo-local-pasos-13-a-15)
   - [E13. Servicio de predicción e interfaz médica](#e13-servicio-de-predicción-e-interfaz-médica-paso-16)
   - [E14. Registro de predicciones y retroalimentación](#e14-registro-de-predicciones-y-retroalimentación-paso-17)
   - [E15. Monitoreo y alertas](#e15-monitoreo-y-alertas-pasos-18-y-19)
   - [E16. Reentrenamiento (entrenamiento continuo)](#e16-reentrenamiento-entrenamiento-continuo-paso-20)
6. [Seguridad, privacidad y cumplimiento](#6-seguridad-privacidad-y-cumplimiento)
7. [Equipo, roles y responsabilidades](#7-equipo-roles-y-responsabilidades)
8. [Plan de implementación por fases](#8-plan-de-implementación-por-fases)
9. [Riesgos y mitigaciones](#9-riesgos-y-mitigaciones)
10. [Relación con las unidades del curso](#10-relación-con-las-unidades-del-curso)
11. [Estructura del repositorio](#11-estructura-del-repositorio)
12. [Referencias](#12-referencias)

---

## 1. Problema y objetivos

### 1.1 Problema

En medicina abunda la información de los pacientes, pero no por igual para todas las enfermedades. Las **enfermedades comunes** tienen miles de casos registrados. Las **enfermedades huérfanas** (en Colombia, las de prevalencia menor a 1 por cada 5.000 personas, según la Ley 1392 de 2010 modificada por la Ley 1438 de 2011) tienen muy pocos casos, dispersos entre instituciones. Para ellas, cerca del 72 % tiene origen genético (Nguengang Wakap et al., 2020).

Se necesita un sistema que, a partir de los síntomas y datos clínicos básicos de un paciente, estime **si es posible que sufra alguna enfermedad**, tanto común como huérfana, y que el médico pueda usar **en su computador local** o **mediante peticiones a un servidor o a la nube**.

### 1.2 Formulación como problema de ML

El problema abierto del enunciado se concreta en **tres salidas** que el sistema entrega en cada consulta:

| # | Salida | Tipo de tarea | Módulo |
|---|---|---|---|
| 1 | Probabilidad de que el paciente tenga **alguna** enfermedad y **nivel de severidad** (`NO ENFERMO`, `ENFERMEDAD LEVE`, `ENFERMEDAD AGUDA`, `ENFERMEDAD CRÓNICA`, `ENFERMEDAD TERMINAL`) | Clasificación multiclase calibrada | A (común) |
| 2 | Las **5 enfermedades comunes** más probables (grupos CIE-10) | Clasificación multiclase, salida top-k | A (común) |
| 3 | **Alerta de posible enfermedad huérfana** con las 10 candidatas más compatibles (códigos ORPHA) | Ranking por similitud fenotípica + few-shot | B (huérfanas) |

Los cinco niveles de severidad son los mismos del prototipo Docker de las unidades 1 y 2. Así se mantiene el contrato de la API que el médico ya conoce (ver [sección 10](#10-relación-con-las-unidades-del-curso)).

### 1.3 Objetivos

- **Objetivo general:** diseñar un pipeline MLOps reproducible, auditable y automatizado para desarrollar, desplegar y mantener un modelo de apoyo al diagnóstico de enfermedades comunes y huérfanas a partir de síntomas.
- **Objetivos específicos:**
  1. Ingerir datos clínicos de varias instituciones de forma segura, anonimizada y validada.
  2. Entrenar y validar un modelo dual: supervisado para enfermedades comunes y basado en conocimiento + few-shot para huérfanas.
  3. Automatizar la integración, la entrega y el entrenamiento continuo (CI/CD/CT) con quality gates explícitos.
  4. Desplegar la misma imagen en dos modos: **local** (sin conexión) y **servidor/nube**.
  5. Monitorear el servicio, los datos y el desempeño del modelo, y reentrenarlo con reglas claras.

### 1.4 Alcance

| Dentro del alcance (v2) | Fuera del alcance (posibles versiones futuras) |
|---|---|
| Datos tabulares: síntomas, signos vitales, datos demográficos, antecedentes | Imágenes médicas, señales (ECG) y secuenciación genómica |
| Texto libre de la historia clínica, solo para **extraer** síntomas | Modelos de lenguaje generativos para redactar diagnósticos |
| Apoyo a la decisión: el médico decide | Diagnóstico automático o prescripción |
| Adultos y población pediátrica con datos estructurados | Neonatología (requiere variables y validación propias) |

### 1.5 Indicadores de éxito del proyecto

Todos son supuestos de diseño que se acordarán con el comité clínico (ver S-13):

| Indicador | Meta inicial |
|---|---|
| Sensibilidad (recall) para "tiene alguna enfermedad" | ≥ 0,90 |
| Recall macro de los 5 niveles de severidad | ≥ 0,80 |
| Huérfanas: el diagnóstico confirmado aparece entre las 10 candidatas (top-10 recall) | ≥ 0,60 |
| Error de calibración esperado (ECE) | ≤ 0,05 |
| Diferencia máxima de recall entre subgrupos (sexo, edad, región) | ≤ 5 puntos porcentuales |
| Latencia p95 del servicio (modo servidor) | ≤ 300 ms |
| Disponibilidad mensual (modo servidor) | ≥ 99,5 % |
| Tiempo desde la detección de deriva hasta un modelo candidato evaluado | ≤ 10 días hábiles |

---

## 2. Supuestos

El enunciado es abierto. Estos son los supuestos sobre los que se construye toda la propuesta. Cada etapa indica cuáles usa, y la columna **Implicación** dice qué cambia si el supuesto no se cumple.

| ID | Supuesto | Implicación si se cumple / qué hacer si no |
|---|---|---|
| **S-01** | El sistema lo opera un **consorcio** de 3 a 5 IPS colombianas y un centro de referencia de enfermedades huérfanas, con un acuerdo de intercambio de datos firmado. | Permite reunir casos huérfanos de varias fuentes. Si solo hay una IPS, el módulo B depende casi por completo del conocimiento (HPO/Orphanet) y la validación externa se hace con datos temporales. |
| **S-02** | Las IPS exponen sus historias clínicas electrónicas (HCE) mediante **HL7 FHIR R4**, o pueden entregar extractos periódicos en CSV/Parquet. | La ingesta usa conectores FHIR. Si una IPS no tiene FHIR, se agrega un conector por lotes (SFTP + validación de esquema) sin cambiar el resto del pipeline. |
| **S-03** | Las entradas son **datos tabulares estructurados**: hasta ~150 síntomas o signos binarios, signos vitales, edad, sexo, antecedentes y duración de los síntomas. El texto libre solo se usa para extraer síntomas. | Los modelos de árboles (LightGBM/XGBoost) son la mejor opción costo-beneficio. Si se incorporan imágenes o genómica, se necesita un módulo nuevo con GPU (fuera del alcance). |
| **S-04** | Volumen estimado de **10⁵ a 10⁶ consultas por año** en el consorcio, es decir, decenas de GB al año. | **No se necesita Spark**: los datos caben en un solo nodo con pandas/Polars. Si el volumen supera ~100 GB por entrenamiento, se activa Spark (ver E4). |
| **S-05** | Las etiquetas (diagnósticos confirmados, CIE-10) llegan con **retraso de 2 a 8 semanas** respecto a la consulta. Para huérfanas, la confirmación (genética o por especialista) puede tardar meses. | El desempeño real solo se mide con retraso. Por eso el monitoreo en tiempo real se apoya en la **deriva de datos y de predicciones** (E15). |
| **S-06** | Los **niveles de severidad** se derivan de desenlaces registrados en la HCE: sin diagnóstico confirmado → NO ENFERMO; manejo ambulatorio → LEVE; urgencias u hospitalización → AGUDA; diagnóstico crónico o síntomas por más de 30 días → CRÓNICA; cuidados paliativos → TERMINAL. | Las reglas de etiquetado se versionan en el código (E4). Si el comité clínico cambia la definición, se genera una nueva versión del dataset y del modelo. |
| **S-07** | Hay **menos de 50 casos confirmados** por cada enfermedad huérfana, y para muchas no hay ninguno. | No se puede entrenar un clasificador supervisado por enfermedad huérfana. Se usa similitud fenotípica con HPO (no necesita casos) y few-shot (aprovecha los pocos casos disponibles). |
| **S-08** | El médico en **modo local** tiene un PC con Windows o Linux, CPU de 4 núcleos, **8 GB de RAM**, sin GPU, y conectividad intermitente (zonas rurales). | El modelo debe correr solo en CPU, con inferencia < 1 s y una imagen < 500 MB. Por eso PyTorch no va en la imagen de inferencia: el módulo few-shot se exporta a **ONNX**. |
| **S-09** | El **modo servidor** se aloja en **AWS** (región con acuerdo de tratamiento de datos), o en un servidor propio de la IPS cuando la política institucional no permita la nube. | Los componentes se eligieron para que funcionen en ambos casos (contenedores, PostgreSQL, almacenamiento compatible con S3). La [tabla 4.2](#42-equivalencias-entre-proveedores) muestra las equivalencias con Azure y GCP. |
| **S-10** | El equipo de ML es pequeño: 1 líder clínico, 1 ingeniero de datos, 1 científico de datos, 1 ingeniero de ML/MLOps y 1 DevOps a medio tiempo. | Se prefieren **servicios administrados** (MWAA, RDS, ECS Fargate) frente a operar Kubernetes. Si el equipo crece, la arquitectura puede migrar a EKS sin cambiar las imágenes. |
| **S-11** | El código vive en **GitHub**, con el flujo de ramas y PR de la unidad 2 y **GitHub Actions** como motor de CI/CD. | Se reutiliza lo aprendido y el repositorio de la U2. GHCR es el registro de imágenes. |
| **S-12** | Los datos de pacientes **no salen de la IPS sin seudonimizar**, y nunca se publican en GitHub. | Solo se versionan en Git el código, la configuración y los **punteros DVC** (hashes), nunca los datos. |
| **S-13** | Existe un **comité clínico** (médicos de las IPS + genetista) que fija los umbrales, revisa los casos dudosos y aprueba cada versión del modelo antes de producción. | Cada liberación tiene un paso de aprobación humana. Sin comité no hay paso a producción. |
| **S-14** | El sistema es de **apoyo a la decisión** y no reemplaza al médico. Su clasificación regulatoria como *software como dispositivo médico* (SaMD) debe revisarla un asesor regulatorio (INVIMA) antes del uso clínico real. | Se documenta todo como si fuera a auditarse (model cards, trazabilidad). El uso clínico queda condicionado al concepto regulatorio. |
| **S-15** | La frecuencia de uso esperada es de **5 a 20 predicciones por segundo** en hora pico para todo el consorcio. | Bastan 2 tareas de contenedor con autoescalado hasta 6. No se necesita inferencia por GPU ni colas asíncronas. |
| **S-16** | Las bases de conocimiento **HPO** y **Orphanet** (anotaciones fenotipo-enfermedad) se pueden usar con su licencia y se actualizan varias veces al año. | Cada actualización de HPO/Orphanet se trata como un **cambio de datos** que dispara reentrenamiento del módulo B (E16). |

---

## 3. Arquitectura general

La arquitectura se organiza en **cuatro carriles** (ver Figura 1) más una capa de gobernanza transversal:

| Carril | Pasos | Responsabilidad | Pregunta que responde |
|---|---|---|---|
| **1. Datos** | 1–5 | Traer, anonimizar, validar, transformar y versionar los datos | ¿Con qué datos, confiables y trazables, se entrena? |
| **2. Modelado** | 6–10 | Experimentar, entrenar el modelo dual, evaluarlo, registrarlo y empaquetarlo | ¿Qué modelo es mejor y por qué se puede confiar en él? |
| **3. CI/CD y despliegue** | 11–15 | Probar, construir, publicar y desplegar la imagen en modo servidor y en modo local | ¿Cómo llega el modelo al médico de forma segura y repetible? |
| **4. Operación** | 16–20 | Servir predicciones, registrarlas, monitorear, alertar y reentrenar | ¿Sigue funcionando bien el modelo en el mundo real? |

**Principios de diseño:**

1. **Todo versionado:** código (Git), datos (DVC), modelos (MLflow Model Registry), imágenes (GHCR + SemVer) e infraestructura (Terraform). Cualquier predicción se puede rastrear hasta el commit, el dataset y el modelo que la produjeron.
2. **Una sola imagen, dos modos de despliegue:** el mismo artefacto Docker corre en la nube, en el servidor de una IPS y en el PC del médico. Así se evita que el modelo se comporte distinto según el lugar.
3. **Mismo preprocesamiento en entrenamiento y en inferencia:** las transformaciones viajan dentro del artefacto del modelo, con el `Pipeline` de scikit-learn empaquetado como MLflow *pyfunc*, para evitar el *training-serving skew*.
4. **Quality gates automáticos + aprobación humana:** ninguna etapa avanza sin cumplir su criterio, y ningún modelo llega a producción sin aprobación del comité clínico.
5. **Privacidad desde el diseño:** la seudonimización ocurre **dentro** de la IPS, antes de que los datos salgan.
6. **Simplicidad proporcional al equipo:** servicios administrados y herramientas maduras. Lo que no se necesita hoy (Spark, feature store, Kubernetes) se deja documentado con el criterio para adoptarlo.

---

## 4. Stack tecnológico y justificación

### 4.1 Tecnologías elegidas

| Necesidad | Tecnología elegida | Alternativas consideradas | Por qué se eligió |
|---|---|---|---|
| Control de versiones de código | **Git + GitHub** | GitLab, Bitbucket | Ya se usa en el curso (U2). Integra PR, revisiones, protección de ramas y Actions en un solo lugar. |
| CI/CD | **GitHub Actions** | Jenkins, GitLab CI | Viene con el repositorio, no requiere servidores propios, y el workflow de la U2 sirve como base. |
| Registro de imágenes | **GitHub Container Registry (GHCR)** | Docker Hub, Amazon ECR | Ya se usa en la U2 y comparte permisos con el repositorio. ECR se usa como réplica para ECS si la política de red lo exige. |
| Contenedores | **Docker** (imagen `python:3.12-slim`) | Podman | Estándar de facto, visto en la U1. Las imágenes OCI también corren en Podman o Rancher Desktop. |
| Orquestación de pipelines | **Apache Airflow** (Amazon MWAA) | Prefect, Kubeflow Pipelines, Dagster | Es maduro, programa los DAG en Python y tiene conectores para S3, PostgreSQL y HTTP. El repositorio de referencia del curso (Fintech) lo propone. MWAA evita operar el clúster de Airflow (S-10). Kubeflow se descarta porque exige Kubernetes. |
| Versionado de datos | **DVC** con remoto en S3 | LakeFS, Delta Lake | Versiona datasets con punteros en Git sin subir los datos (S-12), y su curva de aprendizaje es baja para un equipo pequeño. |
| Almacenamiento de datos | **Amazon S3** (Parquet, cifrado SSE-KMS); **MinIO** en modo on-premise | HDFS, Azure Blob | Es barato, durable y compatible con DVC, MLflow y Airflow. MinIO ofrece la misma API S3 dentro de una IPS (S-09). |
| Base de datos operativa | **PostgreSQL** (Amazon RDS) | MySQL, MongoDB | Guarda metadatos de MLflow, el registro de predicciones y la retroalimentación. Es relacional, auditable y Grafana lo consulta directamente. |
| Validación de datos | **Pandera** | Great Expectations | Los contratos se escriben en Python junto al código y se prueban con pytest. Es más liviano que Great Expectations para un equipo pequeño. |
| Anonimización de texto libre | **Microsoft Presidio** (con modelo en español) | Reglas regex propias | Detecta nombres, documentos y teléfonos con NLP y es extensible con reconocedores colombianos (cédula, NIT). |
| Procesamiento | **pandas / Polars**, **scikit-learn** `Pipeline` | Apache Spark | El volumen cabe en un nodo (S-04). Spark queda documentado como evolución si se superan ~100 GB por entrenamiento. |
| Ontologías clínicas | **HPO**, **Orphanet**, **CIE-10**, librería `pyhpo` | Diccionario propio | Son estándares internacionales que conectan síntomas con enfermedades huérfanas y no requieren casos de entrenamiento (S-07). |
| Modelos de enfermedades comunes | **LightGBM** (principal) y **XGBoost** (alternativo) | Random Forest, redes neuronales | Funcionan muy bien con datos tabulares, tienen inferencia rápida en CPU (S-08), manejan valores faltantes de forma nativa y SHAP los explica de forma exacta. |
| Modelo few-shot de huérfanas | **PyTorch** (redes prototípicas) → exportado a **ONNX Runtime** | TensorFlow | PyTorch es el estándar en investigación few-shot. ONNX Runtime ocupa ~15 MB frente a ~700 MB de PyTorch, lo que mantiene liviana la imagen local. |
| Ajuste de hiperparámetros | **Optuna** | Grid search, Hyperopt | La optimización bayesiana con poda reduce el costo de cómputo y se integra con MLflow. |
| Seguimiento de experimentos y registro de modelos | **MLflow** (Tracking + Model Registry) | Weights & Biases, Neptune | Es open source, se puede alojar en el consorcio (los datos no salen), y sus alias *champion/challenger* simplifican la promoción de modelos. |
| Explicabilidad | **SHAP** | LIME | Da valores exactos y consistentes para árboles (TreeSHAP), y el médico ve qué síntomas pesaron en cada predicción. |
| Equidad | **Fairlearn** (`MetricFrame`) | AIF360 | Calcula métricas por subgrupo con poco código y se integra al quality gate. |
| API de inferencia | **FastAPI** + Uvicorn/Gunicorn | Flask (U1/U2), BentoML | Valida las entradas con tipos (Pydantic), genera la documentación OpenAPI automáticamente y su rendimiento es alto. El prototipo Flask de la U1/U2 se conserva como referencia funcional (ver CHANGELOG). |
| Interoperabilidad con la HCE | **HL7 FHIR R4** (recurso `RiskAssessment`) | HL7 v2, integración propia | Es el estándar que adopta Colombia para la historia clínica interoperable (Ley 2015 de 2020). La predicción se puede guardar en la HCE como un recurso estándar. |
| Despliegue en la nube | **Amazon ECS Fargate** + Application Load Balancer | EKS (Kubernetes), EC2, Lambda | Corre contenedores sin administrar servidores ni clúster (S-10). Lambda se descarta por los arranques en frío con modelos pesados. |
| Despliegue en servidor propio | **Docker Compose** | Kubernetes on-premise | Una IPS mediana puede operarlo con un solo servidor. |
| Despliegue local | **Docker Desktop**, o **Rancher Desktop/Podman Desktop** si la IPS no tiene licencia de Docker Desktop | Instalador nativo (.exe) | Es la misma imagen que en el servidor. Docker Desktop requiere suscripción paga en organizaciones grandes; Rancher y Podman son gratuitos. |
| Autenticación y autorización | **Keycloak** (OpenID Connect) | Amazon Cognito, Auth0 | Es open source, se federa con el directorio activo de cada IPS y funciona igual en la nube y on-premise. |
| Infraestructura como código | **Terraform** | AWS CloudFormation | Es declarativo, se versiona en Git y sirve para varios proveedores (S-09). |
| Secretos | **AWS Secrets Manager** + *GitHub Encrypted Secrets* | Variables de entorno en texto plano | Ninguna credencial queda en el código ni en la imagen. |
| Seguridad de la cadena de suministro | **Trivy** (escaneo) + **cosign** (firma de imágenes) | Snyk | Son gratuitos y corren en GitHub Actions. La firma permite que el modo local verifique que la imagen es auténtica antes de actualizarse. |
| Monitoreo del servicio | **Prometheus + Grafana** (versiones administradas de AWS) | Datadog, CloudWatch | Son open source y estándar. Grafana unifica métricas de servicio, de modelo y de PostgreSQL en un solo tablero. |
| Monitoreo de datos y del modelo | **Evidently** | NannyML, WhyLabs | Es open source, calcula deriva (PSI, KS, chi²) y genera reportes HTML para el comité. |
| Alertas | **Grafana Alerting** → Microsoft Teams / correo | PagerDuty | Usa canales que el equipo ya tiene, y el volumen de alertas no justifica una herramienta de guardia. |
| Calidad de código | **ruff** (lint/format), **pytest**, **pre-commit** | flake8 + black | ruff reemplaza varias herramientas con una sola, muy rápida. pytest se usó en la U1 y la U2. |

### 4.2 Equivalencias entre proveedores

La arquitectura no depende de AWS (S-09). Si el consorcio usa otro proveedor:

| Componente | AWS (referencia) | Azure | Google Cloud | On-premise (IPS) |
|---|---|---|---|---|
| Contenedores | ECS Fargate | Azure Container Apps | Cloud Run | Docker Compose |
| Objetos | S3 | Blob Storage | Cloud Storage | MinIO |
| Base de datos | RDS PostgreSQL | Azure Database for PostgreSQL | Cloud SQL | PostgreSQL |
| Airflow | MWAA | Airflow en Container Apps | Cloud Composer | Airflow con Docker Compose |
| Secretos | Secrets Manager | Key Vault | Secret Manager | HashiCorp Vault |

### 4.3 Tecnologías evaluadas y descartadas por ahora

| Tecnología | Por qué no se usa en la v2 | Cuándo se adoptaría |
|---|---|---|
| **Apache Spark** | El volumen (S-04) cabe en un nodo, y Spark aumenta el costo y la complejidad operativa. | Si un entrenamiento supera ~100 GB, o si se agregan muchas IPS nuevas. |
| **Feature store** (Feast) | Las variables llegan en la misma petición del médico. No hay variables precalculadas que compartir entre modelos, y el `Pipeline` empaquetado evita el *skew*. | Si se agregan variables históricas del paciente (por ejemplo, número de consultas en 12 meses) que deban servirse en línea. |
| **Kubernetes** (EKS) | El equipo es pequeño (S-10) y la carga es baja (S-15). | Si hay más de 10 servicios o se necesita inferencia con GPU. |
| **Aprendizaje federado** (Flower) | Requiere infraestructura de cómputo en cada IPS y acuerdos legales adicionales. | Fase 3 del [plan](#8-plan-de-implementación-por-fases), si alguna IPS no puede compartir ni siquiera datos seudonimizados. |

---

## 5. Etapas del pipeline en detalle

Cada etapa sigue la misma plantilla: **objetivo**, **entradas**, **proceso**, **tecnologías**, **decisiones y justificación**, **supuestos**, **salidas** y **criterio de salida** (quality gate). Los números entre paréntesis corresponden a los pasos de la Figura 1.

### E0. Diseño del problema y gobernanza

**Objetivo.** Acordar qué debe predecir el sistema, con qué límites y bajo qué reglas, antes de escribir código.

**Proceso.**
1. Taller con el comité clínico (S-13) para definir las tres salidas (sección 1.2), las reglas de etiquetado de severidad (S-06) y las metas (sección 1.5).
2. **Evaluación de impacto de privacidad** de los datos (EIPD) y registro de bases de datos ante la SIC, según la Ley 1581 de 2012.
3. Firma del acuerdo de intercambio de datos entre las IPS (S-01): qué variables, con qué periodicidad y quién responde por cada base.
4. Definición del **contrato de datos** (esquema de variables, tipos, rangos y obligatoriedad), que luego implementa Pandera en E3.
5. Creación del repositorio, la protección de la rama `main` y la plantilla de PR (como en la U2).

**Salidas.** Documento de requisitos, contrato de datos v1, EIPD aprobada, acuerdo firmado y repositorio inicial.

**Criterio de salida.** Las tres salidas, las metas y el contrato de datos están firmados por el líder clínico y el líder técnico.

---

### E1. Fuentes de datos (paso 1)

**Objetivo.** Identificar de dónde salen los datos y qué aporta cada fuente.

| Fuente | Contenido | Volumen esperado | Frecuencia | Aporta a |
|---|---|---|---|---|
| HCE de las IPS (vía FHIR R4) | Consultas, síntomas, signos vitales, diagnósticos CIE-10, desenlaces | 10⁵–10⁶ consultas/año (S-04) | Diaria | Módulo A + etiquetas de severidad |
| Registro de enfermedades huérfanas (centro de referencia) | Casos confirmados con su fenotipo (términos HPO) y código ORPHA | Decenas a cientos de casos (S-07) | Mensual | Módulo B (few-shot) |
| **HPO** (`phenotype.hpoa`) | Relación fenotipo ↔ enfermedad para miles de enfermedades | Archivo de decenas de MB | Con cada versión publicada (S-16) | Módulo B (similitud) |
| **Orphanet** (*Orphadata*) | Catálogo de enfermedades raras, prevalencias y genes | Archivos XML | Semestral | Módulo B + catálogo de nombres |
| Retroalimentación del médico (E14) | Si estuvo de acuerdo con la sugerencia y cuál fue el diagnóstico final | Crece con el uso | Continua | Reentrenamiento (E16) |

**Decisiones y justificación.**
- Se usan **bases de conocimiento** (HPO, Orphanet) como fuente de primera clase, no solo como apoyo. Para la mayoría de enfermedades huérfanas no habrá casos locales (S-07), pero sí habrá fenotipos descritos en la literatura.
- La literatura científica no se ingiere directamente. Llega ya estructurada a través de HPO y Orphanet, que la curan expertos.

**Supuestos:** S-01, S-02, S-04, S-07, S-16.
**Salidas.** Catálogo de fuentes (`docs/` del repositorio de datos) con su responsable, licencia y frecuencia.
**Criterio de salida.** Cada fuente tiene responsable, licencia verificada y un conector probado con datos de muestra.

---

### E2. Ingesta y anonimización (paso 2)

**Objetivo.** Traer los datos de cada fuente a la zona de llegada (*landing*) **ya seudonimizados**.

**Proceso.**
1. Un **DAG de Airflow por fuente** se ejecuta a diario a las 02:00 (fuera de horas clínicas).
2. En la IPS, un contenedor de ingesta:
   - extrae los recursos FHIR (`Patient`, `Encounter`, `Observation`, `Condition`) desde el último corte (carga incremental);
   - reemplaza el documento del paciente por un **identificador seudónimo** `SHA-256(documento + sal secreta del consorcio)`, que permite unir registros del mismo paciente sin conocer su identidad;
   - elimina nombres, direcciones y teléfonos, y generaliza la fecha de nacimiento a la edad en años y el municipio a la región;
   - pasa el texto libre por **Presidio** para borrar datos personales y luego extrae términos de síntomas.
3. Los datos seudonimizados viajan cifrados (TLS 1.2+) a `s3://consorcio-datos/landing/<fuente>/<fecha>/` en formato Parquet.
4. Los archivos de HPO y Orphanet se descargan de sus sitios oficiales y se guardan con su número de versión.

**Tecnologías.** Airflow (MWAA), contenedor de ingesta en Python, Presidio, S3 con cifrado SSE-KMS.

**Decisiones y justificación.**
- La seudonimización ocurre **en la IPS** y no en la nube: los datos identificables nunca salen de la institución (S-12, Ley 1581 de 2012).
- Se usa **seudonimización** y no anonimización total, porque hay que unir la consulta con el diagnóstico confirmado semanas después (S-05). La sal se guarda en Secrets Manager y solo la conoce el proceso de ingesta.
- La carga es **incremental** para reducir el tráfico y la carga sobre la HCE.

**Supuestos:** S-02, S-05, S-12.
**Salidas.** Datos crudos seudonimizados en `landing/`, más un registro de la ejecución (filas leídas, filas escritas, duración).
**Criterio de salida.** El 100 % de los registros tiene identificador seudónimo, y la prueba automática de "no hay datos personales" (regex de cédulas, nombres de una lista de control y correos) da cero coincidencias.

---

### E3. Validación de datos (paso 3)

**Objetivo.** Detener los datos malos antes de que contaminen el entrenamiento o el monitoreo.

**Proceso.**
1. Cada lote de `landing/` se valida contra el **contrato de datos** escrito con Pandera:
   - esquema: columnas obligatorias y tipos;
   - rangos fisiológicos: temperatura entre 34 y 43 °C, frecuencia cardíaca entre 20 y 250 lpm, saturación entre 50 y 100 %, edad entre 0 y 110 años;
   - códigos válidos: CIE-10 y términos HPO existentes en la versión vigente;
   - reglas de negocio: la fecha del diagnóstico no puede ser anterior a la consulta;
   - completitud: ninguna variable clave con más de 30 % de faltantes en el lote.
2. Si el lote **aprueba**, pasa a `validated/`.
3. Si **falla**, va a `quarantine/`, el DAG se detiene y se envía una alerta al ingeniero de datos con el reporte de errores.
4. Además, se compara la distribución del lote con la del último lote válido. Una deriva extrema (PSI > 0,5) indica un probable cambio en el sistema de la IPS y se revisa manualmente.

**Tecnologías.** Pandera, tareas de Airflow, pytest para probar el propio contrato (los contratos también tienen pruebas unitarias en CI).

**Decisiones y justificación.**
- Se usa **cuarentena** y no descarte: los datos se conservan para diagnosticar el problema con la IPS.
- La validación es **bloqueante**: es preferible entrenar con datos de ayer que con datos corruptos de hoy.

**Supuestos:** S-02, S-03.
**Salidas.** Lote en `validated/` o en `quarantine/`, y un reporte de validación en HTML.
**Criterio de salida.** El lote cumple el 100 % de las reglas bloqueantes. Las reglas de advertencia (por ejemplo, faltantes entre 10 y 30 %) quedan registradas, pero no bloquean.

---

### E4. Procesamiento e ingeniería de características (paso 4)

**Objetivo.** Convertir los datos validados en un dataset listo para entrenar, con las etiquetas y las características definidas.

**Proceso.**
1. **Unión** de consultas con diagnósticos confirmados por identificador seudónimo, con una ventana de 8 semanas (S-05). Las consultas sin confirmación todavía no se usan para entrenar y quedan en espera.
2. **Etiquetado:**
   - severidad según las reglas versionadas de S-06;
   - grupo de enfermedad común: los ~50 grupos CIE-10 más frecuentes, más un grupo "otros";
   - código ORPHA para los casos huérfanos confirmados.
3. **Características:**
   - síntomas → vector binario de términos HPO (por ejemplo, fiebre = HP:0001945), con lo que el módulo A y el módulo B hablan el mismo idioma;
   - signos vitales → valores numéricos más indicadores de valor anormal;
   - duración de los síntomas → días, y categoría (< 7, 7–29, ≥ 30);
   - datos demográficos → edad, sexo y región;
   - faltantes → LightGBM los maneja de forma nativa, y para los otros modelos se usa imputación por mediana con un indicador de faltante.
4. Las transformaciones se implementan como un **`sklearn.Pipeline`** que se guarda con el modelo, de modo que la API aplica exactamente las mismas en inferencia.

**Tecnologías.** pandas/Polars, scikit-learn, `pyhpo`, tareas de Airflow.

**Decisiones y justificación.**
- Se usa **HPO como vocabulario común** de síntomas porque es el idioma en que Orphanet describe las enfermedades huérfanas. Sin él, el módulo B no podría comparar al paciente con el conocimiento médico.
- **No se aplica SMOTE en esta etapa.** El balanceo se maneja en el entrenamiento con pesos de clase (E7). Generar pacientes sintéticos antes de separar los datos causaría fuga de información hacia la prueba.
- **No se usa Spark** (S-04). El código se escribe con funciones puras sobre DataFrames, para que una migración futura a Spark o Polars sea directa.

**Supuestos:** S-03, S-04, S-05, S-06.
**Salidas.** Tablas `features/` y `labels/` en Parquet, y el pipeline de preprocesamiento serializado.
**Criterio de salida.** Las pruebas unitarias de las transformaciones pasan en CI, y el dataset tiene al menos 1.000 casos por nivel de severidad (si no, se alerta para ajustar la estrategia de muestreo).

---

### E5. Almacenamiento y versionado (paso 5)

**Objetivo.** Guardar cada dataset de forma inmutable, para que cualquier modelo se pueda reproducir exactamente.

**Estructura del lago de datos** (S3, cifrado y con versionado de objetos activo):

```
s3://consorcio-datos/
├── landing/      # crudo seudonimizado (E2), retención 90 días
├── quarantine/   # lotes rechazados (E3), retención 30 días
├── validated/    # lotes aprobados (E3)
├── features/     # características y etiquetas (E4)
└── knowledge/    # HPO y Orphanet por versión
```

**Proceso.**
1. Cada dataset de entrenamiento se congela con **DVC**: `dvc add data/train_2026-12.parquet` crea un archivo `.dvc` con el hash, que se versiona en Git, mientras los datos se suben al remoto S3.
2. Los metadatos (versión, rango de fechas, número de filas por clase y versión del contrato) se guardan en PostgreSQL y se adjuntan al run de MLflow.

**Tecnologías.** S3 (o MinIO on-premise), DVC, PostgreSQL.

**Decisiones y justificación.**
- Con **DVC** se obtiene la pareja *(commit de código + hash de datos)*, que identifica de forma única un entrenamiento. Esto es lo que exige una auditoría clínica.
- Las **políticas de retención** cumplen el principio de minimización de la Ley 1581: los datos crudos no se guardan más de lo necesario.

**Supuestos:** S-04, S-09, S-12.
**Salidas.** Dataset versionado (hash DVC), metadatos en PostgreSQL.
**Criterio de salida.** `dvc pull` en una máquina limpia reproduce el dataset con el mismo hash.

---

### E6. Experimentación y orquestación del entrenamiento (paso 6)

**Objetivo.** Entrenar de forma automática, reproducible y trazable.

**Proceso.**
1. El **DAG `entrenamiento`** de Airflow se dispara de forma programada, por un evento de reentrenamiento (E16) o manualmente.
2. El DAG ejecuta: `dvc pull` → partición de datos → búsqueda de hiperparámetros con **Optuna** (50 ensayos, poda temprana) → entrenamiento final → evaluación (E8).
3. Cada ensayo se registra en **MLflow Tracking**: parámetros, métricas, hash DVC del dataset, commit de Git, imagen Docker de entrenamiento y artefactos (gráficas, matriz de confusión, reporte SHAP).
4. La exploración libre de los científicos de datos se hace en notebooks, pero **solo el código en el repositorio, revisado por PR, puede producir un modelo candidato**.

**Tecnologías.** Airflow (MWAA), Optuna, MLflow Tracking. El entrenamiento corre en una tarea ECS con 8 vCPU y 32 GB de RAM.

**Decisiones y justificación.**
- El entrenamiento corre **dentro de un contenedor versionado**, igual que la inferencia, para que el entorno sea idéntico en cada ejecución.
- **No se usa GPU** para el módulo A: los árboles en CPU bastan. Solo el módulo few-shot puede usar GPU durante el entrenamiento (tarea opcional), nunca en la inferencia.

**Supuestos:** S-04, S-10.
**Salidas.** Runs en MLflow con todos sus artefactos, y el mejor candidato por módulo.
**Criterio de salida.** El run es reproducible: repetirlo con la misma semilla, los mismos datos y el mismo commit da métricas idénticas (tolerancia de 0,005).

---

### E7. Modelado dual: enfermedades comunes y huérfanas (paso 7)

**Objetivo.** Combinar un modelo supervisado, fuerte cuando hay muchos datos, con un modelo basado en conocimiento y pocos ejemplos, que funcione cuando casi no hay datos.

#### Módulo A: enfermedades comunes y severidad (muchos datos)

| Aspecto | Decisión |
|---|---|
| Línea base | Regresión logística regularizada. Si un modelo complejo no la supera de forma significativa, no se usa. |
| Modelo principal | **LightGBM** multiclase: una cabeza para los 5 niveles de severidad y otra para los ~50 grupos CIE-10. |
| Desbalance | `class_weight="balanced"` más ajuste del umbral de decisión para priorizar el recall de "enfermo". SMOTE solo se evalúa como experimento, dentro de cada pliegue de CV. |
| Calibración | Calibración isotónica sobre un conjunto separado, para que una probabilidad de 0,8 signifique realmente 80 % (Guo et al., 2017). |
| Explicación | TreeSHAP: las 5 variables que más pesaron en cada predicción. |

#### Módulo B: enfermedades huérfanas (pocos datos)

| Componente | Cómo funciona | Por qué |
|---|---|---|
| **B1. Similitud fenotípica** (basado en conocimiento) | Compara los términos HPO del paciente con el perfil HPO de cada enfermedad de Orphanet, usando similitud semántica ponderada por contenido de información. Devuelve un ranking de enfermedades. | Funciona **sin ningún caso de entrenamiento** (S-07), para cualquiera de las miles de enfermedades descritas en HPO. |
| **B2. Few-shot** (redes prototípicas) | Una red aprende a representar pacientes en un espacio donde los casos de la misma enfermedad quedan cerca. Cada enfermedad huérfana con casos confirmados tiene un "prototipo" (el promedio de sus casos). | Aprovecha los pocos casos reales que existen (Snell et al., 2017), y se preentrena con enfermedades comunes (transfer learning). |
| **Combinación** | Puntaje final = promedio ponderado del ranking de B1 y de B2. B2 solo aporta en enfermedades con 3 o más casos confirmados. | B1 da cobertura y B2 da precisión donde hay evidencia. |
| **Disparo de la alerta** | Se muestra "posible enfermedad huérfana: considerar remisión" si el puntaje de la mejor candidata supera un umbral calibrado, **o** si el módulo A tiene baja confianza (probabilidad máxima < 0,4) con síntomas de más de 30 días. | Las enfermedades huérfanas suelen confundirse con comunes durante años. La baja confianza del módulo A es en sí misma una señal. |

**Tecnologías.** LightGBM, XGBoost (comparación), scikit-learn, PyTorch (entrenamiento de B2), ONNX (exportación de B2), `pyhpo` (B1), SHAP.

**Decisiones y justificación.**
- Se usan **dos módulos** y no un único clasificador, porque un clasificador único con miles de clases casi vacías ignoraría las huérfanas. Los separa la cantidad de datos, no la medicina.
- El módulo B2 se exporta a **ONNX** para que la imagen de inferencia no incluya PyTorch (S-08).
- **Random Forest** se descarta como principal: en datos tabulares similares, el *boosting* suele superarlo, y sus modelos ocupan más memoria. Se conserva como comparación en los experimentos.

**Supuestos:** S-03, S-06, S-07, S-08.
**Salidas.** Modelos candidatos A y B registrados en MLflow como un solo modelo *pyfunc* compuesto.
**Criterio de salida.** Ambos módulos superan su línea base: el módulo A a la regresión logística, y el módulo B a un ranking aleatorio ponderado por prevalencia.

---

### E8. Evaluación y validación (paso 8)

**Objetivo.** Demostrar, con evidencia, que el candidato es mejor que el modelo actual y que es seguro, justo y está bien calibrado.

**Esquema de validación.**

| Nivel | Cómo se hace | Qué evita |
|---|---|---|
| Partición por paciente | `StratifiedGroupKFold` (5 pliegues) agrupado por identificador seudónimo | Que el mismo paciente aparezca en entrenamiento y en prueba (fuga) |
| Validación temporal | Se entrena con datos hasta el mes *t* y se prueba con *t+1* a *t+3* | Sobreestimar el desempeño ignorando los cambios en el tiempo |
| Validación externa | *Leave-one-IPS-out*: se entrena sin una IPS y se prueba en ella | Que el modelo solo funcione en el hospital donde se entrenó |
| Huérfanas | *Leave-one-case-out* sobre los casos confirmados, con métrica top-10 recall | Evaluar con muy pocos casos sin desperdiciar ninguno |
| Revisión clínica | El comité revisa 50 casos aleatorios y todos los falsos negativos graves | Errores que las métricas no capturan |

**Métricas y umbrales del quality gate** (supuestos acordados con el comité, S-13):

| Métrica | Umbral | Comentario |
|---|---|---|
| Recall "tiene alguna enfermedad" | ≥ 0,90 | Prioridad clínica: no dejar pasar enfermos |
| Especificidad "tiene alguna enfermedad" | ≥ 0,70 | Evita saturar al médico con falsas alarmas |
| Recall macro (5 severidades) | ≥ 0,80 | Igual peso para TERMINAL y para LEVE |
| F1 macro (grupos CIE-10) | ≥ 0,60 | Muchas clases: umbral moderado |
| Top-10 recall huérfanas | ≥ 0,60 | El diagnóstico real aparece entre las 10 candidatas |
| ECE (calibración) | ≤ 0,05 | Las probabilidades se pueden interpretar |
| Brecha de recall entre subgrupos | ≤ 5 p.p. | Equidad por sexo, edad y región (Fairlearn) |
| Comparación con el *champion* | No inferior: recall ≥ champion − 0,01 **y** mejora en al menos una métrica principal | Evita reemplazar un modelo por otro que no aporta |
| Latencia de inferencia en CPU | p95 ≤ 200 ms por consulta | Requisito del modo local (S-08) |

Además, se generan siempre la **matriz de confusión** por severidad, las curvas precisión-recall (preferibles a ROC con clases desbalanceadas; Saito y Rehmsmeier, 2015), el diagrama de calibración y el reporte SHAP global.

**Tecnologías.** scikit-learn (métricas y CV), Fairlearn, SHAP, Evidently (reporte comparativo), MLflow (almacenamiento de reportes).

**Supuestos:** S-01, S-05, S-07, S-13.
**Salidas.** Reporte de evaluación (HTML + métricas en MLflow), y una decisión: aprueba o no aprueba.
**Criterio de salida.** Se cumplen **todos** los umbrales. Si alguno falla, el DAG marca el candidato como rechazado y regresa a E6/E7 (línea punteada verde de la Figura 1), con el reporte de la causa.

---

### E9. Registro del modelo (paso 9)

**Objetivo.** Tener un único catálogo de modelos con su versión, su evidencia y su estado de aprobación.

**Proceso.**
1. El candidato aprobado se registra en **MLflow Model Registry** como `prediccion-enfermedades`, con el alias `challenger`.
2. Se genera automáticamente una **model card** (Mitchell et al., 2019) con: uso previsto y no previsto, datos de entrenamiento (hash DVC y periodo), métricas globales y por subgrupo, limitaciones conocidas y fecha de caducidad (120 días).
3. El comité clínico revisa la model card y el reporte de E8, y **aprueba o rechaza**. La aprobación queda registrada como una etiqueta del modelo, con el nombre del aprobador y la fecha.
4. Solo tras la aprobación, y después de E12 (staging y canary), el alias `champion` pasa al nuevo modelo. El anterior queda como respaldo para hacer *rollback* en un clic.

**Tecnologías.** MLflow Model Registry (backend PostgreSQL, artefactos en S3).

**Decisiones y justificación.** Se usan **alias** (`champion`/`challenger`) en lugar de las etapas fijas de MLflow (*Staging/Production*), que están obsoletas en las versiones recientes. Además, los alias permiten apuntar el despliegue a un nombre estable.

**Supuestos:** S-13, S-14.
**Salidas.** Versión registrada, model card y registro de aprobación.
**Criterio de salida.** Model card completa y aprobación del comité registrada.

---

### E10. Empaquetado (paso 10)

**Objetivo.** Convertir el modelo aprobado en una imagen Docker lista para cualquiera de los dos modos de despliegue.

**Proceso.**
1. Se exporta el modelo *pyfunc* compuesto: preprocesamiento, módulo A, módulo B1, módulo B2 en ONNX y la versión de HPO/Orphanet usada.
2. El servicio **FastAPI** carga el modelo una sola vez al arrancar.
3. La imagen se construye con un Dockerfile *multi-stage*: la etapa de compilación instala las dependencias, y la final solo copia lo necesario sobre `python:3.12-slim`, con un usuario sin privilegios y un `HEALTHCHECK`, como en la U1.
4. El modelo **va dentro de la imagen** (no se descarga al arrancar), para que el modo local funcione sin conexión.
5. La etiqueta de la imagen combina la versión del código y la del modelo, por ejemplo `2.3.0-m14`.

**Tecnologías.** MLflow pyfunc, ONNX Runtime, FastAPI, Docker (*multi-stage build*).

**Decisiones y justificación.**
- Incluir el modelo en la imagen aumenta su tamaño, pero garantiza que código y modelo viajen juntos y que el modo local no dependa de la red (S-08).
- El tamaño objetivo es **< 500 MB**: ~130 MB de la base `python:3.12-slim`, ~250 MB de librerías (numpy, pandas, scikit-learn, LightGBM, ONNX Runtime, FastAPI) y < 100 MB de modelos y ontologías.

**Supuestos:** S-08.
**Salidas.** Imagen Docker construida localmente en el runner de CI.
**Criterio de salida.** La imagen arranca, `/health` responde y una predicción de prueba devuelve el mismo resultado que el modelo en MLflow (prueba de paridad).

---

### E11. CI/CD y registro de imágenes (pasos 11 y 12)

**Objetivo.** Que cada cambio de código o de modelo se pruebe, construya y publique automáticamente, sin pasos manuales propensos a errores.

**Flujo de trabajo** (extiende el workflow de la U2):

```mermaid
flowchart LR
    A["Rama feature/*"] --> B["Pull Request a main"]
    B --> C["CI: ruff + pytest<br/>pruebas de datos y del modelo<br/>build + escaneo Trivy"]
    C -->|"verde + 1 revisión aprobada"| D["Merge a main"]
    D --> E["Construir imagen final<br/>prueba de paridad"]
    E --> F["Publicar en GHCR<br/>tag SemVer + sha<br/>firma cosign"]
    F --> G["Desplegar en staging"]
```

**Workflows de GitHub Actions:**

| Workflow | Disparador | Pasos | Bloquea si falla |
|---|---|---|---|
| `ci.yml` | PR hacia `main` | ruff → pytest (unidad, contratos de datos, API) → construir imagen → Trivy (vulnerabilidades críticas o altas) → comentario en el PR con el resultado (como en la U2) | Sí: no se puede hacer merge |
| `cd.yml` | Push a `main` o etiqueta `v*` | Construir → prueba de paridad del modelo → push a GHCR (`ghcr.io/<org>/prediccion-enfermedades:<versión>`) → firmar con cosign → desplegar en staging | Sí: no hay despliegue |
| `modelo-aprobado.yml` | `repository_dispatch` emitido por el DAG cuando el comité aprueba un modelo | Actualiza la versión del modelo en `modelo.lock`, abre un PR automático y sigue el flujo normal | Sí |
| `infra.yml` | Cambios en `infra/` (Terraform) | `terraform fmt` → `validate` → `plan` publicado en el PR; `apply` solo con aprobación | Sí |

**Reglas del repositorio:** `main` está protegida (como en la U2): exige PR, CI en verde y al menos una revisión. Se usan *conventional commits* (`feat:`, `fix:`, `model:`) y versionado semántico.

**Decisiones y justificación.**
- Un **modelo nuevo entra por PR**, igual que el código. Así queda revisado y trazable en Git qué versión de modelo se desplegó y quién la aprobó.
- La firma con **cosign** permite que el agente de actualización del modo local verifique que la imagen proviene del pipeline oficial antes de instalarla.

**Supuestos:** S-11.
**Salidas.** Imagen firmada en GHCR y registro de la ejecución en Actions.
**Criterio de salida.** Todos los jobs en verde, sin vulnerabilidades críticas abiertas e imagen firmada.

---

### E12. Despliegue: staging, modo servidor y modo local (pasos 13 a 15)

Esta etapa responde a la restricción principal del enunciado: el médico puede **correr la solución en su computador** o **hacer peticiones a un servidor o a la nube**. La misma imagen sirve para ambos casos.

```mermaid
flowchart TB
    GHCR["Imagen firmada en GHCR"] --> STG["Staging<br/>pruebas de humo, carga y modo sombra"]
    STG -->|"aprobación manual"| CAN["Canary: 10 % del tráfico por 48 h"]
    CAN -->|"métricas OK"| PROD["Modo servidor: 100 %<br/>ECS Fargate o servidor IPS"]
    PROD -->|"sedes piloto primero"| LOC["Modo local<br/>PC del médico"]
```

#### Paso 13: staging y aprobación

1. Despliegue automático en el entorno de **staging** (copia de producción con datos sintéticos).
2. **Pruebas de humo:** `/health`, una predicción por cada nivel de severidad y un caso huérfano conocido.
3. **Prueba de carga** (Locust): 20 peticiones por segundo durante 10 minutos (S-15), con p95 ≤ 300 ms.
4. **Modo sombra** (*shadow*): el modelo nuevo recibe copia del tráfico real durante 7 días, pero sus respuestas no se muestran al médico. Se comparan sus predicciones con las del champion.
5. **Aprobación manual** con un *environment* protegido de GitHub: el líder técnico y el líder clínico aprueban el paso a producción.

#### Paso 14: modo servidor o nube

| Elemento | Configuración |
|---|---|
| Cómputo | ECS Fargate, 2 tareas mínimas (1 vCPU, 2 GB cada una), autoescalado hasta 6 cuando la CPU supera el 60 % |
| Red | Application Load Balancer con TLS (certificado de ACM). Las tareas corren en subredes privadas |
| Identidad | Keycloak (OIDC): el médico inicia sesión con su usuario institucional. La API exige un token JWT con rol `medico` |
| Liberación | **Canary**: 10 % del tráfico durante 48 h → 100 % si la tasa de errores y la latencia no empeoran. Si empeoran, *rollback* automático a la versión anterior |
| On-premise | Para la IPS que no use la nube: `docker compose up` con la API, PostgreSQL y Keycloak en un servidor propio (4 vCPU, 16 GB) |

#### Paso 15: modo local (PC del médico)

| Elemento | Detalle |
|---|---|
| Requisitos | Windows 10/11 o Linux, 4 núcleos, **8 GB de RAM** (Docker Desktop reserva parte), 5 GB de disco, sin GPU (S-08) |
| Instalación | Docker Desktop, o Rancher Desktop si la IPS no tiene licencia, y luego: `docker run -d -p 8000:8000 -v datos-locales:/datos ghcr.io/<org>/prediccion-enfermedades:<versión>` |
| Funcionamiento sin conexión | El modelo y las ontologías están dentro de la imagen. Las predicciones se guardan en SQLite dentro del volumen `datos-locales` |
| Sincronización | Al reconectarse, un agente (opcional, con consentimiento de la IPS) envía los registros **seudonimizados** y la retroalimentación a la API central, y descarga la nueva versión de la imagen si está firmada y aprobada |
| Caducidad | Si el modelo local tiene más de 120 días, la interfaz muestra la advertencia "modelo desactualizado, conéctese para actualizar" |
| Despliegue gradual | Primero en sedes piloto (2 consultorios por IPS) durante 2 semanas, luego al resto |

**Decisiones y justificación.**
- Se usa **una sola imagen** para todos los modos: probarla una vez garantiza el mismo comportamiento en todas partes.
- Se usa **ECS Fargate y no Kubernetes**, por el tamaño del equipo y de la carga (S-10, S-15).
- Se usa **canary + sombra** porque en salud no basta con que el modelo "funcione". Hay que comparar su comportamiento real con el del modelo vigente antes de exponer a todos los pacientes.

**Supuestos:** S-08, S-09, S-10, S-13, S-15.
**Salidas.** Versión en producción (servidor) y distribuida a los PC locales.
**Criterio de salida.** Canary sin degradación durante 48 h, aprobación registrada y sedes piloto sin incidentes.

---

### E13. Servicio de predicción e interfaz médica (paso 16)

**Objetivo.** Entregar al médico una respuesta útil, explicable y segura.

**Contrato de la API** (`POST /v2/predecir`). Ejemplo de entrada:

```json
{
  "edad": 34,
  "sexo": "F",
  "temperatura": 38.4,
  "frecuencia_cardiaca": 104,
  "saturacion_oxigeno": 95,
  "duracion_dias": 45,
  "sintomas_hpo": ["HP:0001945", "HP:0002315", "HP:0003326", "HP:0001824"]
}
```

Ejemplo de respuesta (valores ilustrativos, no son resultados reales):

```json
{
  "probabilidad_enfermedad": 0.93,
  "nivel_severidad": "ENFERMEDAD CRÓNICA",
  "candidatas_comunes": [
    {"cie10_grupo": "M30-M36", "nombre": "Trastornos sistémicos del tejido conectivo", "probabilidad": 0.41}
  ],
  "alerta_huerfana": {
    "activada": true,
    "mensaje": "Posible enfermedad huérfana: considerar remisión a especialista",
    "candidatas": [{"orpha": "ORPHA:XXXX", "nombre": "…", "puntaje": 0.72}]
  },
  "explicacion": ["Duración > 30 días", "Mialgia (HP:0003326)", "Pérdida de peso (HP:0001824)"],
  "version_modelo": "m14",
  "version_imagen": "2.3.0",
  "advertencia": "Herramienta de apoyo. No reemplaza la valoración del profesional de salud."
}
```

**Otras rutas:** `GET /health` (estado), `GET /v2/modelo` (versión, fecha y model card resumida), `POST /v2/retroalimentacion` (ver E14), `GET /metrics` (métricas para Prometheus) y `GET /docs` (OpenAPI generado por FastAPI).

**Interfaz web.** Formulario de síntomas con autocompletado de términos HPO en español, resultado con niveles de color, explicación SHAP en lenguaje sencillo, botón "¿Está de acuerdo?" y advertencia permanente. Evoluciona la interfaz de la U1.

**Integración con la HCE.** Si la IPS lo habilita, la predicción se escribe en la HCE como un recurso FHIR **`RiskAssessment`** asociado a la consulta.

**Decisiones y justificación.**
- Se usa **`/v2`** en la ruta para no romper a los clientes de la versión anterior: `/predecir` de la U1/U2 sigue funcionando durante la transición.
- Se muestran **candidatas, no un diagnóstico**, junto con la explicación, porque el médico decide (S-14).

**Supuestos:** S-03, S-14, S-15.
**Salidas.** Predicciones servidas y registradas.
**Criterio de salida (operativo).** Se cumplen los SLO: p95 ≤ 300 ms y disponibilidad ≥ 99,5 %.

---

### E14. Registro de predicciones y retroalimentación (paso 17)

**Objetivo.** Guardar la evidencia necesaria para monitorear, auditar y reentrenar.

**Tabla `predicciones`** (PostgreSQL; SQLite en modo local):

| Campo | Ejemplo | Uso |
|---|---|---|
| `id_prediccion` | UUID | Trazabilidad |
| `fecha_hora` | 2026-12-02T10:15:00Z | Series de tiempo |
| `id_paciente_seudonimo` | hash SHA-256 | Unir con el diagnóstico confirmado (S-05) |
| `id_ips`, `modo` | IPS-02, `servidor` | Desempeño por sede y modo |
| `entrada` | JSON con las variables (sin datos personales) | Deriva de datos |
| `salida` | JSON con la respuesta completa | Deriva de predicciones |
| `version_modelo`, `version_imagen` | m14, 2.3.0 | Comparar versiones |
| `latencia_ms` | 87 | Desempeño del servicio |

**Tabla `retroalimentacion`:** `id_prediccion`, ¿de acuerdo? (sí/no), diagnóstico final del médico (CIE-10 u ORPHA) y comentario opcional.

**Decisiones y justificación.**
- **No se guardan datos personales**: solo el seudónimo, igual que en E2.
- La retroalimentación del médico es la **etiqueta más rápida** disponible (minutos frente a semanas, S-05), aunque se trata como etiqueta "débil" hasta que el diagnóstico se confirme en la HCE.
- Retención: 5 años, alineada con las políticas de auditoría clínica que defina la EIPD (E0).

**Supuestos:** S-05, S-12.
**Salidas.** Registros consultables desde Grafana y Airflow.
**Criterio de salida.** El 100 % de las predicciones queda registrado (se verifica comparando los conteos de la API con los de la base).

---

### E15. Monitoreo y alertas (pasos 18 y 19)

**Objetivo.** Detectar a tiempo que el servicio, los datos o el modelo se están degradando.

**Tres niveles de monitoreo:**

| Nivel | Qué se mide | Herramienta | Frecuencia | Umbral de alerta (supuesto) |
|---|---|---|---|---|
| **Servicio** | Latencia p95, tasa de errores 5xx, uso de CPU y memoria, disponibilidad | Prometheus (`/metrics`) + Grafana | Continua | p95 > 300 ms por 10 min; errores > 1 %; caída de `/health` |
| **Datos** (deriva de entrada) | PSI por variable numérica, chi² por síntoma, % de faltantes, aparición de términos HPO nuevos | Evidently (tarea de Airflow) | Diaria | PSI > 0,2 en una variable clave, o > 0,1 en 3 o más variables |
| **Predicciones** (deriva de salida) | Distribución de niveles de severidad, tasa de alertas huérfanas, confianza media | Evidently + Grafana | Diaria | La proporción de un nivel cambia más de 10 p.p. frente a la línea base |
| **Desempeño real** | Recall, especificidad y calibración con las etiquetas confirmadas | Airflow + MLflow | Semanal, con retraso (S-05) | Recall de "enfermo" cae más de 3 p.p. frente a la validación |
| **Equidad** | Brecha de recall entre subgrupos | Fairlearn | Mensual | Brecha > 5 p.p. |
| **Retroalimentación** | % de desacuerdo de los médicos | SQL + Grafana | Semanal | Desacuerdo > 25 % en una IPS |

**Paso 19: alertas y decisión.**
1. **Grafana Alerting** envía la alerta a un canal de Microsoft Teams del equipo y por correo al responsable de turno.
2. Las alertas de **servicio** se atienden según el procedimiento operativo: reiniciar, escalar o hacer *rollback*.
3. Las alertas de **datos o modelo** generan un reporte de Evidently que revisan el científico de datos y el comité clínico. Este decide si se reentrena (E16), si se corrige un problema en la fuente (por ejemplo, una IPS cambió de sistema) o si solo se registra el hallazgo.

**Decisiones y justificación.**
- Se monitorea la **deriva** porque las etiquetas llegan tarde (S-05). Es la única forma de anticipar problemas antes de medir el desempeño real (Gama et al., 2014; Rabanser et al., 2019).
- Los umbrales de PSI (0,1 y 0,2) son convenciones de la industria. Se recalibrarán con los primeros 3 meses de operación.

**Supuestos:** S-05, S-13.
**Salidas.** Tableros de Grafana, reportes de Evidently y alertas.
**Criterio de salida.** Cada alerta tiene un responsable y queda documentada en un *issue* de GitHub con su resolución.

---

### E16. Reentrenamiento: entrenamiento continuo (paso 20)

**Objetivo.** Mantener el modelo vigente con reglas explícitas, no "cuando alguien se acuerde".

```mermaid
flowchart TB
    T1["Calendario: trimestral"] --> R{"¿Reentrenar?"}
    T2["Deriva de datos > umbral"] --> R
    T3["Caída de desempeño real"] --> R
    T4["10 o más casos huérfanos nuevos confirmados<br/>o nueva versión de HPO/Orphanet"] --> R
    R -->|"Sí"| D["DAG entrenamiento: E5 a E8"]
    R -->|"No: falsa alarma o causa en la fuente"| N["Se documenta en un issue<br/>y se sigue monitoreando"]
    D --> G{"¿Supera el quality gate<br/>y al champion?"}
    G -->|"Sí"| A["Aprobación del comité: E9"]
    G -->|"No"| K["Se mantiene el champion<br/>y se documenta el análisis"]
    A --> P["CI/CD: E11 a E12"]
```

**Disparadores:**

| Disparador | Condición | Qué se reentrena |
|---|---|---|
| Calendario | Cada 3 meses | Módulos A y B |
| Deriva de datos | Umbral de E15 confirmado por el científico de datos | Módulo A (y B si cambian los síntomas) |
| Caída de desempeño | Recall de "enfermo" cae más de 3 p.p. | Módulo A |
| Nuevos casos huérfanos | 10 o más casos confirmados desde el último entrenamiento | Módulo B2 (prototipos) |
| Nueva versión de HPO/Orphanet | Publicación oficial (S-16) | Módulo B1 |
| Caducidad | El modelo cumple 120 días | Revalidación con datos recientes, aunque no haya deriva |

**Datos para el reentrenamiento.** Ventana deslizante de los últimos 24 meses para el módulo A (equilibrio entre datos suficientes y vigencia). **Todos** los casos huérfanos confirmados para el módulo B, porque son escasos y no caducan. La retroalimentación de los médicos solo se usa cuando el diagnóstico está confirmado.

**Decisiones y justificación.**
- El reentrenamiento **nunca se despliega solo**: pasa por los mismos quality gates (E8), por la aprobación clínica (E9) y por el canary (E12). Automatizar el despliegue sin humano en el ciclo no es aceptable en un contexto clínico (S-13, S-14).
- La comparación con el **champion** evita la "rotación" de modelos sin mejora real.

**Supuestos:** S-05, S-07, S-13, S-16.
**Salidas.** Nuevo candidato evaluado, o la decisión documentada de mantener el actual.
**Criterio de salida.** Todo disparador termina en un modelo nuevo desplegado o en un análisis documentado de por qué no se cambió.

---

## 6. Seguridad, privacidad y cumplimiento

| Riesgo | Control |
|---|---|
| Exposición de datos de pacientes | Seudonimización en la IPS (E2), cifrado en tránsito (TLS 1.2+) y en reposo (KMS), subredes privadas y retención mínima (E5) |
| Acceso no autorizado a la API | Keycloak (OIDC) con roles (`medico`, `cientifico_datos`, `admin`), tokens de vida corta y límite de peticiones por usuario |
| Credenciales filtradas | Secrets Manager y GitHub Secrets, escaneo de secretos de GitHub y ninguna credencial en imágenes o código |
| Imagen manipulada | Escaneo con Trivy en CI, firma con cosign y verificación de la firma antes de actualizar el modo local |
| Vulnerabilidades en la API | Revisión con la guía **OWASP API Security Top 10**, validación estricta de entradas con Pydantic y dependencias actualizadas con Dependabot |
| Uso indebido del resultado | Advertencia permanente, model card pública para los médicos y capacitación antes del uso |
| Auditoría | Cada predicción enlaza con la versión del modelo, la imagen, el dataset (hash DVC) y el commit, y los registros de acceso se conservan |

**Marco normativo considerado:** Ley 1581 de 2012 (protección de datos personales), Ley 1392 de 2010 (enfermedades huérfanas), Ley 2015 de 2020 (historia clínica electrónica interoperable) y la guía de ética de IA en salud de la OMS (2021). La clasificación como SaMD (IMDRF, 2013) y el concepto del INVIMA quedan como requisito antes del uso clínico (S-14).

---

## 7. Equipo, roles y responsabilidades

| Rol | Responsable de | Etapas principales |
|---|---|---|
| Líder clínico / comité clínico | Definir metas y etiquetas, aprobar modelos, revisar casos y alertas de modelo | E0, E8, E9, E15, E16 |
| Ingeniero de datos | Conectores, anonimización, validación y lago de datos | E1–E5 |
| Científico de datos | Modelos, evaluación, análisis de deriva | E6–E8, E15 |
| Ingeniero de ML / MLOps | Orquestación, registro, empaquetado, CI/CD, monitoreo | E6, E9–E12, E14–E16 |
| DevOps (medio tiempo) | Infraestructura con Terraform, seguridad y operación del servicio | E11, E12, E15 |
| Oficial de privacidad de cada IPS | EIPD, consentimiento y cumplimiento | E0, E2 |
| Médicos usuarios | Usar la herramienta y dar retroalimentación | E13, E14 |

---

## 8. Plan de implementación por fases

| Fase | Duración estimada | Entregables | Criterio para pasar a la siguiente fase |
|---|---|---|---|
| **0. Fundaciones** | 1 mes | E0 completo, repositorio, CI básico, infraestructura con Terraform, Airflow y MLflow operativos | Pipeline vacío corre de punta a punta con datos sintéticos |
| **1. MVP módulo A** | 2–3 meses | Ingesta de 2 IPS, modelo de enfermedades comunes, modo servidor en staging | Supera el quality gate con datos reales |
| **2. Módulo B + modo local** | 2 meses | Similitud HPO, few-shot, imagen local, piloto en 2 consultorios por IPS | Piloto de 4 semanas sin incidentes graves |
| **3. Producción y CT** | 2 meses | Canary en producción, monitoreo completo, reentrenamiento automático | 3 meses de operación estable |
| **4. Evolución** | Continua | Más IPS, evaluación de aprendizaje federado (Flower), nuevas fuentes | Según la demanda |

---

## 9. Riesgos y mitigaciones

| Riesgo | Probabilidad | Impacto | Mitigación |
|---|---|---|---|
| Muy pocos casos huérfanos confirmados | Alta | Alto | Módulo B1 basado en conocimiento (no necesita casos) y alianza con el centro de referencia (S-01) |
| Falsos negativos que retrasen un diagnóstico | Media | Muy alto | Prioridad al recall en el quality gate, revisión clínica de los falsos negativos y advertencia de uso |
| Etiquetas de severidad inconsistentes entre IPS | Media | Alto | Reglas versionadas (S-06), validación por IPS y revisión del comité |
| Una IPS cambia su sistema de HCE | Media | Medio | Contratos de datos (E3) que detienen el pipeline y conectores aislados por fuente |
| Sesgo contra un subgrupo (por ejemplo, población rural) | Media | Alto | Métricas por subgrupo en el quality gate (Fairlearn) y monitoreo mensual |
| El médico confía ciegamente en el sistema (sesgo de automatización) | Media | Alto | Mostrar candidatas y explicación, no un diagnóstico único, más capacitación |
| PC locales sin capacidad para Docker | Media | Medio | Requisitos mínimos publicados, Rancher Desktop como alternativa y modo servidor como respaldo |
| Costos de la nube mayores a lo previsto | Baja | Medio | Fargate con autoescalado, etiquetas de costo por componente y alertas de presupuesto |

---

## 10. Relación con las unidades del curso

| Unidad | Qué se aprendió | Cómo se usa en la v2 |
|---|---|---|
| **U1. Pipeline MLOps y Docker** | Pipeline general (v1) y servicio Flask contenerizado con `/predecir` y `/health` | La v1 es la base de esta reestructuración (ver CHANGELOG). La imagen Docker evoluciona a FastAPI, manteniendo `/health`, el usuario sin privilegios y el `HEALTHCHECK` |
| **U2. GitHub y CI/CD** | Ramas, PR, rama `main` protegida, GitHub Actions para PR y push, publicación en GHCR, nuevas funcionalidades (categoría TERMINAL, estadísticas) | El workflow de la U2 es la base de `ci.yml` y `cd.yml` (E11). La categoría TERMINAL entra como quinto nivel de severidad. Las estadísticas evolucionan al registro de predicciones y a los tableros de Grafana (E14–E15) |
| **Reestructuración (este documento)** | Visión completa del ciclo de vida de ML | Se agregan el versionado de datos, el registro de modelos, el entrenamiento continuo, el monitoreo de deriva, los modos de despliegue y la gobernanza |

---

## 11. Estructura del repositorio

```
pipeline-mlops-enfermedades-v2/
├── README.md                     # Esta propuesta (pipeline v2 completo)
├── CHANGELOG.md                  # Cambios de la propuesta v1 (semana 1) a la v2
└── docs/
    ├── img/
    │   └── pipeline_v2_general.png   # Diagrama general (Figura 1)
    ├── diagramas/
    │   └── generar_diagrama.py       # Código que genera el diagrama
    └── v1/
        ├── Pipeline_MLOps_v1.pdf      # Propuesta original de la semana 1
        └── pipeline_v1_original.png   # Diagrama original de la semana 1
```

Para regenerar el diagrama después de modificar la arquitectura:

```bash
pip install matplotlib
python docs/diagramas/generar_diagrama.py
```

---

## 12. Referencias

1. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623–2631. https://doi.org/10.1145/3292500.3330701
2. Bird, S., Dudík, M., Edgar, R., Horn, B., Lutz, R., Milan, V., Sameki, M., Wallach, H., & Walker, K. (2020). *Fairlearn: A toolkit for assessing and improving fairness in AI* (MSR-TR-2020-32). Microsoft.
3. Breck, E., Cai, S., Nielsen, E., Salib, M., & Sculley, D. (2017). The ML test score: A rubric for ML production readiness and technical debt reduction. *2017 IEEE International Conference on Big Data*, 1123–1132. https://doi.org/10.1109/BigData.2017.8258038
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785
5. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), 1–37. https://doi.org/10.1145/2523813
6. Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM, 64*(12), 86–92. https://doi.org/10.1145/3458723
7. Google Cloud. (2020). *MLOps: Continuous delivery and automation pipelines in machine learning*. https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
8. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning*, 1321–1330. https://arxiv.org/abs/1706.04599
9. HL7 International. (2019). *FHIR Release 4 (R4): RiskAssessment resource*. https://hl7.org/fhir/R4/riskassessment.html
10. IMDRF SaMD Working Group. (2013). *Software as a Medical Device (SaMD): Key definitions* (IMDRF/SaMD WG/N10FINAL:2013). International Medical Device Regulators Forum.
11. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*, 3146–3154.
12. Köhler, S., Gargano, M., Matentzoglu, N., Carmody, L. C., Lewis-Smith, D., Vasilevsky, N. A., … Robinson, P. N. (2021). The Human Phenotype Ontology in 2021. *Nucleic Acids Research, 49*(D1), D1207–D1217. https://doi.org/10.1093/nar/gkaa1043
13. Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). Machine Learning Operations (MLOps): Overview, definition, and architecture. *IEEE Access, 11*, 31866–31879. https://doi.org/10.1109/ACCESS.2023.3262138
14. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*, 4765–4774. https://arxiv.org/abs/1705.07874
15. Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220–229. https://doi.org/10.1145/3287560.3287596
16. Nguengang Wakap, S., Lambert, D. M., Olry, A., Rodwell, C., Gueydan, C., Lanneau, V., Murphy, D., Le Cam, Y., & Rath, A. (2020). Estimating cumulative point prevalence of rare diseases: Analysis of the Orphanet database. *European Journal of Human Genetics, 28*(2), 165–173. https://doi.org/10.1038/s41431-019-0508-0
17. Organización Mundial de la Salud. (2021). *Ethics and governance of artificial intelligence for health: WHO guidance*. https://www.who.int/publications/i/item/9789240029200
18. OWASP Foundation. (2023). *OWASP API Security Top 10 – 2023*. https://owasp.org/API-Security/
19. Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). Failing loudly: An empirical study of methods for detecting dataset shift. *Advances in Neural Information Processing Systems 32*. https://arxiv.org/abs/1810.11953
20. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
21. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28*, 2503–2511.
22. Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1703.05175
23. Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., … Zumar, C. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39–45.
24. Congreso de la República de Colombia. (2010). *Ley 1392 de 2010*, por medio de la cual se reconocen las enfermedades huérfanas como de especial interés.
25. Congreso de la República de Colombia. (2011). *Ley 1438 de 2011*, por medio de la cual se reforma el Sistema General de Seguridad Social en Salud.
26. Congreso de la República de Colombia. (2012). *Ley Estatutaria 1581 de 2012*, por la cual se dictan disposiciones generales para la protección de datos personales.
27. Congreso de la República de Colombia. (2020). *Ley 2015 de 2020*, por medio de la cual se crea la historia clínica electrónica interoperable.

**Documentación oficial de las herramientas:** [Apache Airflow](https://airflow.apache.org/docs/), [DVC](https://dvc.org/doc), [MLflow](https://mlflow.org/docs/latest/), [Evidently](https://docs.evidentlyai.com/), [Pandera](https://pandera.readthedocs.io/), [Presidio](https://microsoft.github.io/presidio/), [FastAPI](https://fastapi.tiangolo.com/), [GitHub Actions](https://docs.github.com/actions), [Trivy](https://trivy.dev/), [Sigstore cosign](https://docs.sigstore.dev/), [Keycloak](https://www.keycloak.org/documentation), [Terraform](https://developer.hashicorp.com/terraform/docs), [Human Phenotype Ontology](https://hpo.jax.org/), [Orphanet](https://www.orpha.net/).

---

> **Advertencia.** Esta es una propuesta académica de arquitectura. No se entrenó ningún modelo real; los umbrales y volúmenes son supuestos de diseño, y el sistema no debe usarse para decisiones clínicas sin la validación y la aprobación regulatoria correspondientes.
