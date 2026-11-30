# Netvora — clustering de tweets de medios bolivianos

## Reglas (obligatorias)
- Responder siempre en español.
- NUNCA ejecutar sin aprobación explícita del usuario nada que escriba en MySQL:
  `aplicar_limpieza.py --aplicar`, `reconstruir.py --guardar`, `--restaurar`, `main.py`
  (sin simular), ni INSERT/UPDATE/DELETE manuales. Tampoco reactivar Cloud Scheduler.
- NUNCA ejecutar `calcular_media.py`: cambiaría el vector medio y rompería todos los centroides.
- No cambiar la estructura de la base (ni ALTER ni CREATE TABLE).
- Se pueden ejecutar libremente: `auditoria.py`, `revisar_clasificacion.py`,
  `reconstruir.py` (sin flags), `aplicar_limpieza.py` (sin flags) y `python -m py_compile`.
- Antes de editar un archivo .py, mostrar el cambio. Después de editar, comprobar la sintaxis
  con `python -m py_compile archivo.py`.
- Si un resultado contradice lo esperado (por ejemplo, el plan toca muchos más tweets de los
  auditados), DETENERSE y reportar; no intentar arreglarlo escribiendo en la base.

## Arquitectura
- `embeddings` (Cloud Run, Flask `/embeddings`): gemini-embedding-001, 768 dims,
  task_type CLUSTERING. Limpia el texto con `limpiar_tweet` y guarda en `tweet_embeddings`.
- `main.py`: clasifica los tweets sin tópico y detecta temas nuevos. **PAUSADO** en Cloud Scheduler.
- `helper.py`: referencias por tópico (`cargar_referencias_topics`, `puntuar_candidatos`),
  `centrar()`, `detectar_topic_especial`, `guardar_relaciones_nuevas`.
- Scripts de mantenimiento: `reconstruir.py` (centroides y diagnóstico), `auditoria.py`,
  `aplicar_limpieza.py`, `revisar_clasificacion.py`, `calcular_media.py` (no usar).

## Datos clave
- `tweet_embeddings` tiene UNIQUE (tweetid, model_name): conviven filas MiniLM (384) y Gemini (768).
  TODA consulta debe filtrar `e.model_name = 'gemini-embedding-001'`.
- Centrado: `helper.centrar()` resta el vector medio de `media_embeddings.json` (norma 0.889).
  Los centroides de `topic_embeddings` están guardados YA CENTRADOS.
- `main.get_topic_embeddings` filtra `t.active = 1` e ignora los centroides de 384 dims.
- El medio de cada tweet está en `Tweets.TweetUser_idTweetUser`. Las entidades NER están en
  `Tweets.Persona`, `Organizacion`, `Lugar` y `Locacion`.
- Tópicos especiales: los 7 originales más `__FORMATO__` (id 977).
- `TOPIC_PRINCIPAL_SQL` (helper): la asignación principal es la fila de topic_tweets con menor id.

## Historial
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
- Detalle: REPORTE_2_2_1b.md

## Resultado 2.2 parte 3a (29-11-2026)
- v2 con NFKC + corchete inicial + "lea" funciona bien. El regex del bloque inicial sin lista blanca
  borraba contenido en ~700 tweets (lugares, clubes, nombres de casos).
- Detalle: REPORTE_2_2_3a.md

## Resultado 2.2 parte 3a-bis (29-11-2026)
- `limpiar_tweet_v2` probada: 11/12 pruebas OK (1 caso mal planteado). En 30 días cambia 8.607 tweets
  y no borra hashtags de contenido. Detalle y código: REPORTE_2_2_3a_bis.md.

## TAREA ACTUAL: 2.2 parte 3b — regenerar los embeddings v2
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
13. Crear `REPORTE_2_2_3b.md`:
    - Norma de la media v1 vs v2
    - Tabla de percentiles y AUC v1 vs v2
    - Tópicos recalculados y desactivados
    - Clasificación: asignados, %, BIEN/TEMA/MAL, comparado con el 1b (2.070, 14%, 30/13/2)
    - Umbrales recomendados (si cambian)
14. Mostrar el reporte y DETENERSE.

## TAREA SIGUIENTE (no empezar sin confirmación): 3 — separar noticias de temas
Decisión vigente: un tópico = una NOTICIA CONCRETA.
1. Crear `clasificar_topicos.py` (solo lectura) que genere `topicos_para_revisar.md` con cada tópico
   activo y no especial: id, nombre, tweets (v2), medios distintos, días con actividad, primera y última
   fecha, cohesión mediana (top-5 con referencias), y 8 tweets (los 4 más cercanos al centroide y 4 al azar).
2. Leer `topicos_para_revisar.md` y clasificar CADA tópico como:
   - NOTICIA: un hecho o evento concreto y acotado (ej.: "Renuncia del fiscal Jimmy López").
   - TEMA: rubro amplio que agrupa noticias distintas (ej.: "Fútbol boliviano", "Actualidad Educativa").
   - FORMATO: plantilla recurrente de un medio (columnas, programas, campañas, pronósticos diarios).
   En caso de duda entre NOTICIA y TEMA: si agrupa hechos de más de una semana sin un hilo único, es TEMA.
3. Guardar `clasificacion_topicos.csv` (topic_id, nombre, tipo, motivo) y crear `REPORTE_3.md` con los
   conteos y la lista de TEMA y FORMATO (con motivo). DETENERSE.
4. (Después de la confirmación del usuario) Generar `decisiones_manuales.csv` a partir de la clasificación:
   TEMA -> desactivar; FORMATO -> formato con el especial que corresponda (__FORMATO__, __PROGRAMACION__,
   __EPAPER__...); NOTICIA -> ok (o la acción que sugiera la auditoría). Luego `python auditoria.py`,
   `python aplicar_limpieza.py` (simulación) y reportar. `--aplicar` solo con aprobación.

## SIGUIENTE (no empezar sin confirmación): 2.2 parte 3b — regenerar los embeddings v2
- En la app de embeddings: usar `limpiar_tweet_v2`, guardar con `model_name = "gemini-embedding-001-v2"`
  (la API sigue llamando a "gemini-embedding-001"), y que `get_tweets` busque los que no tienen v2.
- Redesplegar (requiere aprobación), esperar a que no queden pendientes, respaldar `media_embeddings.json`,
  recalcular la media con v2, cambiar `MODEL_NAME` en main.py y helper.py a v2, `reconstruir.py --guardar`
  (con aprobación) y repetir `revisar_clasificacion.py` para comparar con la parte 1b.
- Agregar NFKC al inicio de `helper.detectar_topic_especial`.
## PENDIENTE (no empezar sin confirmación)
- 2.2 parte 2: reemplazar UMAP+HDBSCAN (MIN_TWEETS_CLUSTER = 38) por la detección de temas nuevos
  desde 4 tweets de 2 o más medios distintos, con clustering aglomerativo en el espacio centrado.
- 2.2 parte 3: normalizar con NFKC en `limpiar_tweet` (embeddings) y en `detectar_topic_especial`
  (letras decoradas de GrupoFides/ANF), y regenerar solo los embeddings afectados.
- 2.2 parte 4: detectar en producción los formatos para `__FORMATO__` (plantilla repetida,
  1–2 medios, varios días) y mandar el tópico 8 a `__FORMATO__`.
- 2.3: que los centroides sigan la evolución de la noticia (quitar el bloqueo
  SIMILITUD_MINIMA_ACTUALIZACION = 0.97 y usar una media móvil).
- 2.4: nombres de tópicos con LLM (Gemini) y alertas de temas emergentes (volumen × medios distintos).