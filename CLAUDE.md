# Netvora — clustering de tweets de medios bolivianos

## Reglas (obligatorias)
- Responder siempre en español.
- Python: SIEMPRE el ambiente base `~/opt/anaconda3/bin/python` (el de /opt/anaconda3 tiene sklearn 0.24).
- NUNCA ejecutar sin aprobación explícita del usuario nada que escriba en MySQL:
  `aplicar_limpieza.py --aplicar`, `reconstruir.py --guardar`, `--restaurar`, `main.py` con
  `DRY_RUN=0`, ni INSERT/UPDATE/DELETE manuales. Tampoco reactivar Cloud Scheduler ni desplegar.
- `main.py` corre en simulación salvo que se fije `DRY_RUN=0` (por defecto `DRY_RUN=1`).
- NUNCA ejecutar `herramientas/calcular_media.py`: cambiaría el vector medio y rompería todos los
  centroides (escribe `media_embeddings.json` en la raíz).
- No cambiar la estructura de la base (ni ALTER ni CREATE TABLE).
- Credenciales: SOLO en `.env` (local, no se sube) o en las variables de entorno de Cloud Run.
  Nunca escribir host, usuario ni clave en el código ni en los .md.
- Las herramientas se ejecutan DESDE `datos/` (leen y escriben CSV/JSON en el directorio actual):
  `cd datos && ~/opt/anaconda3/bin/python ../herramientas/auditoria.py`.
- Se pueden ejecutar libremente: `herramientas/auditoria.py`, `herramientas/revisar_clasificacion.py`,
  `herramientas/reconstruir.py` (sin flags), `herramientas/aplicar_limpieza.py` (sin flags),
  `herramientas/simular_nuevas.py`, `herramientas/pendientes_v2.py`, `herramientas/clasificar_topicos.py`,
  `DRY_RUN=1 python main.py` y `python -m py_compile`.
- Antes de editar un archivo .py, mostrar el cambio. Después de editar, comprobar la sintaxis
  con `python -m py_compile archivo.py`.
- Si un resultado contradice lo esperado (por ejemplo, el plan toca muchos más tweets de los
  auditados), DETENERSE y reportar; no intentar arreglarlo escribiendo en la base.

## Arquitectura
```
/                       producción (lo único que entra en la imagen, ver .dockerignore)
  app.py, embbedings.py   servicio de embeddings (Cloud Run, Flask /embeddings)
  main.py                 Job: clasifica, agrupa noticias nuevas, ciclo de vida (PAUSADO en Scheduler)
  helper.py               referencias, centrar(), detectar_topic_especial (incl. minuto a minuto)
  nuevas_noticias.py      grupos chicos de varios medios (variante A), TOPICS_NO_REABRIBLES
  media_embeddings.json   vector medio v2 (lo lee helper.centrar)
  requirements.txt, Dockerfile, .dockerignore (lista blanca), .gitignore
  CLAUDE.md
herramientas/           mantenimiento (agregan la raíz a sys.path; se ejecutan desde datos/)
  auditoria.py, aplicar_limpieza.py, reconstruir.py, clasificar_topicos.py,
  revisar_clasificacion.py, simular_nuevas.py, pendientes_v2.py, calcular_media.py (no usar)
datos/                  NO SE SUBE: CSV de auditoría y decisiones, respaldos, media v1, cachés
.env                    NO SE SUBE: DB_HOST, DB_PORT, DB_USER, DB_PASS, DB_NAME (solo local)
```
- `embeddings` (Cloud Run): gemini-embedding-001, 768 dims, task_type CLUSTERING. Limpia el texto con
  `limpiar_tweet` y guarda en `tweet_embeddings` con `model_name = 'gemini-embedding-001-v2'`.
- Conexión: `main.DB_CONFIG` usa `DB_HOST` si existe (local, por IP); si no, el socket de Cloud SQL
  (`INSTANCE_CONNECTION_NAME`). En local, `main.py` carga `.env` (python-dotenv o un cargador mínimo).
  `embbedings.py` usa solo el socket.
- La misma imagen sirve para los dos: CMD `python app.py` (servicio) y `python main.py` (Job).
- Servicio: `/embeddings` y `/clasificar` (GET/POST). `/clasificar` = `main.clasificar_pendientes`:
  especiales, __FORMATO__ y clasificar_lote sobre los tweets sin tópico de las últimas 6 h (lotes de
  200, tope 25 s, caché de referencias 10 min). No agrupa, no crea, no reabre, no desactiva ni recalcula
  centroides (eso es del Job). Escribe solo si el servicio tiene DRY_RUN=0; `?dry_run=1` fuerza simulación.

## Datos clave
- `tweet_embeddings` tiene UNIQUE (tweetid, model_name): conviven filas MiniLM (384) y Gemini (768).
  Desde el 30-11-2026 también filas v2 (`gemini-embedding-001-v2`, limpieza v2).
  TODA consulta debe filtrar `e.model_name = 'gemini-embedding-001-v2'` (usar `MODEL_NAME`).
- Centrado: `helper.centrar()` resta el vector medio de `media_embeddings.json` (v2, norma 0.883).
  Los centroides de `topic_embeddings` están guardados YA CENTRADOS.
- `main.get_topic_embeddings` filtra `t.active = 1` e ignora los centroides de 384 dims.
- El medio de cada tweet está en `Tweets.TweetUser_idTweetUser`. Las entidades NER están en
  `Tweets.Persona`, `Organizacion`, `Lugar` y `Locacion`.
- Tópicos especiales: los 7 originales más `__FORMATO__` (id 977).
- `TOPIC_PRINCIPAL_SQL` (helper): la asignación principal es la fila de topic_tweets con menor id.

## Historial
Rutas (desde la limpieza del 30-11-2026): los CSV, `respaldo_*.json`, `media_embeddings_v1.json` y
`pendientes_simulacion.json` están en `datos/`. Los reportes por etapa se eliminaron; lo esencial está aquí.

### Resumen por etapa (decisión, umbral, número que la justificó)
- 2.1: clasificar con referencias, no solo con el centroide (AUC referencias top-5 0.933 vs centroide 0.841).
- 2.2-1b: UMBRAL_CANDIDATO 0.60 (antes 0.40): precisión 30/45 = 67% (0.55: 29/45 = 64%; 0.40: ~55%),
  asigna el 14%. Los errores restantes vienen de tópicos amplios y plantillas, no del umbral.
- 2.2-3a-bis: limpieza v2 con lista blanca de etiquetas de medio: 11/12 pruebas, cambia 8.607 tweets,
  0 hashtags de contenido perdidos, tweets que empiezan en minúscula 533 -> 140. Sin lista blanca
  borraba contenido en ~700 tweets.
- 2.2-3b: embeddings v2; UMBRAL_NUEVO_TOPIC y UMBRAL_NOVEDAD_CENTROIDE 0.75 -> 0.80 (p90 entre centroides
  v2 = 0.806), SECONDARY_TOPIC_THRESHOLD 0.65 -> 0.70 (p90 ajeno = 0.691). Precisión 34/45 = 76% (v1: 67%).
- 3: un tópico = una noticia concreta; de 148 activos, 94 NOTICIA, 46 TEMA, 8 FORMATO -> 60 desactivados
  (incl. 6 fusiones), quedan 88.
- 2.2-2: UMBRAL_GRUPO 0.60 (0.50 y 0.55 descartados): 22/25 COHERENTE, 0 MEZCLADO (0.50: 1 MEZCLADO);
  cubre el 26% de los pendientes con contenido.
- 2.2-2b: variante A, centroide >= 0.75 para asignar y reabrir: asignación 14/20 (B: 12/20),
  reaperturas 4/6 (B: ninguna); medios hermanos: solo Fides (33,8% de textos idénticos).
- 2.2-4: A integrada en main.py (DRY_RUN por defecto); minuto a minuto -> __FORMATO__ (231 tweets, todos
  @LaRazon_Bolivia, 0 de otros medios); 152 TOPICS_NO_REABRIBLES -> reaperturas 4/4 correctas;
  ~25 s por ejecución; nuevos en seco 31/46/59 vs simulación A 29/45/57.

### 2.1 — CERRADO (29-11-2026)
- Limpieza: 2.253 tweets liberados, 676 movidos, 98 tópicos desactivados, 127 tweets a __FORMATO__.
  Respaldo: respaldo_limpieza_20261129_213419.json.
- Centroides migrados: 135 tópicos. Respaldo: respaldo_centroides_20261129_214056.json.
- Métricas (algo infladas, porque se midieron sobre tópicos ya limpiados):
  AUC referencias top-5 = 0.933, AUC centroide = 0.841.
- Espacio centrado:
  - tweet vs su centroide: p10 = 0.425, p25 = 0.561
  - tweet vs el centroide ajeno más parecido: p90 = 0.637
  - centroide vs el centroide más parecido: p90 = 0.746
  - top-5 con su tópico: p10 = 0.536, p25 = 0.626 | con el vecino: p75 = 0.514, p90 = 0.615

### 2.2 parte 1 — umbrales (aplicados)
- helper: UMBRAL_PROMEDIO_TOP5 = 0.60, UMBRAL_REFERENCIA = 0.58, MIN_REFERENCIAS_TOPIC = 5,
  SIMILITUD_TOPICOS_DUPLICADOS = 0.85.
- main: UMBRAL_CANDIDATO = 0.40, CANDIDATOS_POR_TWEET = 5, UMBRAL_NUEVO_TOPIC = 0.75,
  UMBRAL_NOVEDAD_CENTROIDE = 0.75, SECONDARY_TOPIC_THRESHOLD = 0.65, MARGEN_REFERENCIAS = 0.05.
- Primera validación (UMBRAL_CANDIDATO = 0.40): 2.862 de 14.669 asignados (20%).
  Precisión en una muestra de 30: ~55%. Casi todos los errores tienen similitud con el
  centroide < 0.55 y caen en tópicos amplios (Fútbol boliviano, Código Minero, Aniversarios,
  Audios de Cerimedo), que absorben tweets del mismo rubro aunque sean otra noticia.
## Resultado 2.2 parte 1b (29-11-2026)
- UMBRAL_CANDIDATO = 0.60 (elegido). 45 revisados: 30 BIEN, 13 TEMA, 2 MAL. Asigna el 14%.
- A nivel de tema acierta ~96%; a nivel de noticia, 67%. Causas: (1) los tópicos viejos son temas
  amplios; (2) las plantillas de los medios (hashtags al inicio, "RT @Sports_360Bol: #sports360bolivia",
  "#GrupoFides | #ANF #Política", "[⚛️Innovación y Educación]") quedan dentro del embedding;
  (3) letras decoradas Unicode (𝐋𝐚𝐫𝐚) sin normalizar.

## Resultado 2.2 parte 3a (29-11-2026)
- v2 con NFKC + corchete inicial + "lea" funciona bien. El regex del bloque inicial sin lista blanca
  borraba contenido en ~700 tweets (lugares, clubes, nombres de casos).

## Resultado 2.2 parte 3a-bis (29-11-2026)
- `limpiar_tweet_v2` probada: 11/12 pruebas OK (1 caso mal planteado). En 30 días cambia 8.607 tweets
  y no borra hashtags de contenido. El código final está en `embbedings.py` (`limpiar_tweet`).

### 2.2 parte 3b — embeddings v2 (30-11-2026)
- App de embeddings redesplegada con la limpieza v2 (+ `justicia` en la lista blanca y `´` -> `'`).
  Guarda `model_name = 'gemini-embedding-001-v2'` (la API sigue llamando a gemini-embedding-001).
  21.205 tweets de los últimos 30 días con embedding v2. `MODEL_NAME` en main.py y helper.py = v2.
- Media v2: norma 0.883, 21.204 tweets (v1: 0.889, 19.500). Coseno v1-v2 = 0.9985.
  Respaldo de la media v1: media_embeddings_v1.json.
- Centroides v2: 172 recalculados (4.578 tweets v2 asignados, 269 tópicos con tweets v2).
  Desactivados 370 tópicos activos no especiales sin recalcular: todos tenían centroide MiniLM
  (384 dims, que main.py ya ignoraba); 293 sin tweets en 30 días. Respaldo (centroides + ids
  desactivados): respaldo_centroides_20261130_001915.json.
- Percentiles v2 (espacio centrado; 172 tópicos, no solo los limpiados, así que no es 100% comparable con 2.1):
  - tweet vs su centroide: p10 = 0.452, p25 = 0.582
  - tweet vs el centroide ajeno más parecido: p90 = 0.691 (v1 0.637, +0.054)
  - centroide vs el centroide más parecido: p90 = 0.806 (v1 0.746, +0.060)
  - top-5 con su tópico: p10 = 0.500, p25 = 0.610 | con el vecino: p75 = 0.517, p90 = 0.635
  - 3.ª mejor con su tópico: p10 = 0.493 | con el vecino: p90 = 0.625
  - AUC referencias top-5 = 0.897, AUC 3.ª mejor = 0.900, AUC centroide = 0.832,
    12.1% de tweets más cerca de otro centroide
- Umbrales cambiados (main.py): UMBRAL_NUEVO_TOPIC 0.75 -> 0.80, UMBRAL_NOVEDAD_CENTROIDE 0.75 -> 0.80
  (p90 entre centroides 0.806), SECONDARY_TOPIC_THRESHOLD 0.65 -> 0.70 (por encima del p90 ajeno 0.691;
  se puede pisar con la variable de entorno del mismo nombre: revisar Cloud Run).
  Sin cambios: UMBRAL_CANDIDATO 0.60, UMBRAL_PROMEDIO_TOP5 0.60, UMBRAL_REFERENCIA 0.58.
- Clasificación v2 (UMBRAL_CANDIDATO 0.60): 2.215 de 15.787 asignados (14%). 45 revisados:
  34 BIEN, 9 TEMA, 2 MAL (76%; 1b v1: 30/13/2, 67%). "Fútbol boliviano" (3) pasa de 362 a 6 tweets
  y los formatos de Unifranz (21, 628) dejan de atraer; crecen los hilos de opinión en inglés
  (133, 135, 745).

### 3 — separar noticias de temas (30-11-2026)
- 148 tópicos activos clasificados: 94 NOTICIA, 46 TEMA, 8 FORMATO (datos/clasificacion_topicos.csv).
- Limpieza aplicada: 60 tópicos desactivados (46 TEMA, 8 FORMATO, 6 fusionados: 841→838, 871→859,
  877→434, 917→975, 80→57, 934→89). Quedan 88 activos no especiales.
  1.260 tweets liberados, 589 movidos (472 a __FORMATO__, 9 a __PROGRAMACION__, 108 por fusiones).
  Respaldo: respaldo_limpieza_20261130_104655.json.
- Los 24 tópicos inactivos que aún tienen tweets v2 quedaron sin tocar (ok).

### 2.2 parte 2 — detección de noticias nuevas, simulación (30-11-2026)
- UMBRAL_GRUPO = 0.60 aprobado (22/25 COHERENTE, 0 MEZCLADO).
- 2b: variante A aprobada (centroide del grupo >= 0.75 para asignar y reabrir; reabrir solo si el
  último tweet tiene < 14 días; ciclo de vida 72 h; MEDIOS_HERMANOS = {129827792: 209279715}, Fides).
  A: 442 nuevos, 209 asignados, 14/20 asignaciones correctas.

### 2.2 parte 4 — variante A integrada en main.py, SIN desplegar (30-11-2026)
- Eliminado UMAP+HDBSCAN. Flujo: especiales y formato -> clasificar_lote -> grupos de las últimas 72 h
  (nuevas_noticias.procesar_ventana) -> asignar / reabrir / crear -> ciclo de vida 72 h -> centroides.
  `DRY_RUN` (por defecto 1) y `AHORA` (solo pruebas). Nombre provisional = texto limpio del tweet más
  cercano al centroide (100 caracteres) hasta el 2.4.
- Filtro de minuto a minuto (helper.es_minuto_a_minuto -> __FORMATO__): 231 tweets en 30 días, todos de
  @LaRazon_Bolivia. TOPICS_NO_REABRIBLES: 152 (auditoría 3 + clasificación TEMA/FORMATO + 98 del 2.1 + 161).
- En seco: ~25 s por ejecución (hasta ~2 min con la base en frío). La primera ejecución real desactivaría
  71 de los 88 tópicos activos.
- Tweets.created está en hora de Bolivia (UTC-4); NOW() de la base es UTC (`HORAS_UTC_TWEETS = -4`).

### Limpieza del repo (30-11-2026)
- Estructura nueva (ver Arquitectura). Credenciales fuera de main.py (a `.env` y variables de entorno);
  la clave vieja sigue en el historial de git (5 commits): HAY QUE CAMBIARLA en MySQL.
- requirements sin hdbscan ni umap-learn; Dockerfile sin build-essential (todo instala desde wheels).
- Borrados: salidas (grupos_*.md, simulacion_*.txt, validacion_v2.txt, topicos_para_revisar.md) y el
  respaldo duplicado respaldo_centroides_20261130_001233.json (idéntico al de 001915).

## HECHA: 2.2 parte 3b — regenerar los embeddings v2
### Fase 1: preparar (sin escribir en la base)
1. En `probar_limpieza.py`, a `limpiar_tweet_v2`:
   a. Agregar `|justicia` a `_ETIQUETAS_MEDIO`.
   b. Agregar `texto = texto.replace("´", "'")` justo ANTES de la normalización NFKC.
   c. Agregar estos casos a `CASOS` y ejecutar `python probar_limpieza.py` (solo las pruebas):
      ("🔵 #GrupoFides | #ANF #Justicia El Tribunal Supremo define", "El Tribunal Supremo define"),
      ("La ´Verdecita´ ganó 2-0", "La 'Verdecita' ganó 2-0"),
2. En `embbedings.py` (la app de embeddings):
   a. Reemplazar desde `_RE_URL` hasta el final de `limpiar_tweet` por la versión final de
      `limpiar_tweet_v2` (con los cambios 1a y 1b), conservando el nombre `limpiar_tweet` para no tocar
      `insert_embeddings`. Agregar `import html`.
   b. Agregar `MODEL_TAG = "gemini-embedding-001-v2"` debajo de `model_name`. La llamada a la API sigue
      usando `model_name` ("gemini-embedding-001"); lo que se GUARDA en `tweet_embeddings.model_name` y lo que
      busca `get_tweets` (el `NOT EXISTS ... AND e.model_name = %s`) pasa a ser `MODEL_TAG`.
      Revisar `data_to_insert` y `cur.execute(sql, ...)`.
   c. Mantener el respaldo `limpiar_tweet(...) or str(texto)[:280] or "(sin texto)"`.
   d. `python -m py_compile embbedings.py`.
3. Crear `pendientes_v2.py` (solo lectura): imprime cuántos tweets de los últimos 30 días NO tienen
   fila con model_name = 'gemini-embedding-001-v2', y cuántos sí.
4. Mostrar el diff de `embbedings.py` y DETENERSE: el usuario redespliega la app en Cloud Run.

### Fase 2: esperar (el usuario avisa cuando esté desplegado)
5. Ejecutar `python pendientes_v2.py`. Si quedan más de 300 pendientes, informar el número y una
   estimación (~500 tweets cada 2 minutos) y DETENERSE. El usuario vuelve a pedir la fase 3 más tarde.

### Fase 3: migrar (cada paso que escribe requiere aprobación)
6. Copiar `media_embeddings.json` a `media_embeddings_v1.json` (respaldo).
7. Cambiar `MODEL_NAME = "gemini-embedding-001-v2"` en main.py y en helper.py.
8. Ejecutar `python calcular_media.py` (PEDIR APROBACIÓN). Reportar la norma nueva.
9. Modificar `reconstruir.py`: con `--guardar`, además de actualizar los centroides recalculados,
   desactivar (`active = 0`) los tópicos activos y no especiales que NO se pudieron recalcular
   (sus centroides quedarían en el espacio v1, con las mismas 768 dims). Guardar sus ids en el
   JSON de respaldo, junto a los centroides. Imprimir cuántos se desactivan.
10. Ejecutar `python reconstruir.py` (simulación) y comparar con los valores de "Historial 2.1":
    p10 y p25 propios, p90 ajeno, p90 entre centroides, top-5 propio y vecino, y AUC.
    Si algún percentil se mueve más de 0.05, avisarlo y proponer los umbrales nuevos.
11. Ejecutar `python reconstruir.py --guardar` (PEDIR APROBACIÓN).
12. Ejecutar `python revisar_clasificacion.py` con la configuración actual (UMBRAL_CANDIDATO = 0.60)
    y evaluar 45 tweets (30 al azar más los 15 más dudosos) como BIEN / TEMA / MAL.
13. Reportar: norma de la media v1 vs v2, percentiles y AUC v1 vs v2, tópicos recalculados y
    desactivados, clasificación comparada con el 1b (2.070, 14%, 30/13/2) y umbrales recomendados.
14. DETENERSE.

## HECHA: 3 — separar noticias de temas
Decisión vigente: un tópico = una NOTICIA CONCRETA.
1. Crear `clasificar_topicos.py` (solo lectura) que genere `topicos_para_revisar.md` con cada tópico
   activo y no especial: id, nombre, tweets (v2), medios distintos, días con actividad, primera y última
   fecha, cohesión mediana (top-5 con referencias), y 8 tweets (los 4 más cercanos al centroide y 4 al azar).
2. Leer `topicos_para_revisar.md` y clasificar CADA tópico como:
   - NOTICIA: un hecho o evento concreto y acotado (ej.: "Renuncia del fiscal Jimmy López").
   - TEMA: rubro amplio que agrupa noticias distintas (ej.: "Fútbol boliviano", "Actualidad Educativa").
   - FORMATO: plantilla recurrente de un medio (columnas, programas, campañas, pronósticos diarios).
   En caso de duda entre NOTICIA y TEMA: si agrupa hechos de más de una semana sin un hilo único, es TEMA.
3. Guardar `clasificacion_topicos.csv` (topic_id, nombre, tipo, motivo) y reportar los conteos y la
   lista de TEMA y FORMATO (con motivo). DETENERSE.
4. (Después de la confirmación del usuario) Generar `decisiones_manuales.csv` a partir de la clasificación:
   TEMA -> desactivar; FORMATO -> formato con el especial que corresponda (__FORMATO__, __PROGRAMACION__,
   __EPAPER__...); NOTICIA -> ok (o la acción que sugiera la auditoría). Luego `python auditoria.py`,
   `python aplicar_limpieza.py` (simulación) y reportar. `--aplicar` solo con aprobación.

## HECHA (resumen): 2.2 parte 3b — regenerar los embeddings v2
- En la app de embeddings: usar `limpiar_tweet_v2`, guardar con `model_name = "gemini-embedding-001-v2"`
  (la API sigue llamando a "gemini-embedding-001"), y que `get_tweets` busque los que no tienen v2.
- Redesplegar (requiere aprobación), esperar a que no queden pendientes, respaldar `media_embeddings.json`,
  recalcular la media con v2, cambiar `MODEL_NAME` en main.py y helper.py a v2, `reconstruir.py --guardar`
  (con aprobación) y repetir `revisar_clasificacion.py` para comparar con la parte 1b.
- Agregar NFKC al inicio de `helper.detectar_topic_especial`.

## HECHA: 2.2 parte 2 — detección de noticias nuevas (SOLO SIMULACIÓN)
(Integrada en main.py en la parte 4; los umbrales finales son los de la variante A, ver Historial.)
Objetivo: reemplazar en main.py el flujo UMAP+HDBSCAN (detectar_nuevos_clusters, filtrar_clusters_por_calidad,
calcular_centroides_nuevos y la creación con MIN_TWEETS_CLUSTER = 38) por grupos chicos con varios medios.
En esta tarea NO se modifica main.py: se crea `nuevas_noticias.py` con la lógica y `simular_nuevas.py`,
que la prueba sin escribir en la base.

### Lógica (nuevas_noticias.py)
1. Entrada: tweets pendientes (la salida de clasificar_lote), con vector v2 CENTRADO, `created`,
   `medio` (Tweets.TweetUser_idTweetUser) y `texto_preprocesado`. Leerlos con una función propia;
   no modificar get_tweet_embedding todavía.
2. Excluir los tweets sin contenido: menos de 4 palabras en texto_preprocesado (en la parte 4 irán a __SOLO_LINK__).
3. Ventanas de tiempo. Producción: tweets de las últimas 72 h. Backfill: recorrer los 30 días en ventanas
   de 72 h que avanzan de a 24 h, de la más antigua a la más nueva, quitando de las siguientes ventanas los tweets ya agrupados.
4. En cada ventana: AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
   distance_threshold = 1 - UMBRAL_GRUPO).
5. Un grupo es válido si tiene >= 4 tweets, >= 2 medios distintos y >= 3 textos no casi duplicados
   (similitud < 0.95). Antes de validarlo, quitar la periferia: los tweets con similitud al centroide
   del grupo < UMBRAL_GRUPO - 0.05.
6. Para cada grupo válido, con su centroide (ya centrado):
   a. Si la similitud con algún tópico ACTIVO es >= UMBRAL_NUEVO_TOPIC (0.80): asignar sus tweets a ese tópico.
   b. Si no, y es >= 0.85 con un tópico INACTIVO no especial cuyo último tweet sea de hace menos de 14 días:
      reabrirlo y asignar.
   c. Si no: crear un tópico nuevo (nombre provisional NUEVO_CLUSTER_...; el 2.4 lo renombra).
7. Ciclo de vida: desactivar los tópicos no especiales cuyo tweet MÁS RECIENTE (MAX(Tweets.created)
   de sus miembros; NO topics.last_seen) tenga más de 72 h. En el backfill, aplicarlo solo al final.

### Simulación (simular_nuevas.py, solo lectura, todo en memoria)
- Correr el backfill completo para UMBRAL_GRUPO = 0.50, 0.55 y 0.60.
- Por cada umbral: ventanas procesadas, grupos válidos, tweets cubiertos (y % de los pendientes con
  contenido), cuántos grupos irían a un tópico existente, cuántos reabrirían uno y cuántos serían nuevos,
  y la distribución de tamaños y de medios por grupo.
- Guardar en `grupos_<umbral>.md` TODOS los grupos nuevos, con 5 tweets de ejemplo cada uno.
- Evaluar 25 grupos al azar por umbral: COHERENTE (una sola noticia), AMPLIO (mismo rubro, varias
  noticias) o MEZCLADO (sin relación).
- Informar cuántos tópicos desactivaría el ciclo de vida al final.

### Reporte
Tabla por umbral (grupos, tweets cubiertos, COHERENTE/AMPLIO/MEZCLADO de 25),
10 ejemplos de grupos buenos, todos los MEZCLADO, umbral recomendado y riesgos. DETENERSE.
No modificar main.py hasta la aprobación del usuario.

## PENDIENTE (no empezar sin confirmación)
- **Antes de actualizar la imagen del Job, ponerle la variable DRY_RUN=0.** main.py lee DRY_RUN del
  entorno y, si no está, simula (no escribe). El Job cloustering sigue con su imagen actual; por ahora
  solo se despliega /clasificar en el servicio.
- Antes de desplegar main.py: cambiar la clave de MySQL; configurar las variables del Job (ver
  Arquitectura); revisar SECONDARY_TOPIC_THRESHOLD en Cloud Run; decidir el backfill de los pendientes
  de más de 72 h; recién después DRY_RUN=0 y reactivar Scheduler (con aprobación).
- 2.2 parte 3: normalizar con NFKC en `detectar_topic_especial` (letras decoradas de GrupoFides/ANF).
- 2.2 parte 4 (resto): otros formatos para `__FORMATO__` (plantilla repetida, 1–2 medios, varios días),
  tweets sin contenido (< 4 palabras) a `__SOLO_LINK__`, y el tópico 8 a `__FORMATO__`.
- 2.3: que los centroides sigan la evolución de la noticia (quitar el bloqueo
  SIMILITUD_MINIMA_ACTUALIZACION = 0.97 y usar una media móvil).
- 2.4: nombres de tópicos con LLM (Gemini) y alertas de temas emergentes (volumen × medios distintos).