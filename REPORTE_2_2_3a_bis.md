## Reporte 2.2 parte 3a-bis — regex con lista blanca

Solo lectura (SELECT) y sin API. Script: `probar_limpieza.py --barrido`.
Salida completa en `salida_prueba_limpieza.txt` y muestra de 60 en `prueba_limpieza.csv`.

### Resultado de las pruebas
**11 de 12 OK, 1 observado (mal planteado, no se modificó).**

Ajuste necesario en el regex: la regla `(?!\s+[a-záéíóúñ])` también frenaba ante el separador "l" de Visión360, porque es una minúscula.
Fallaban los casos 2 y 3. Se corrigió excluyendo ese separador:
```diff
-    r"(?!\s+[a-záéíóúñ])"
+    r"(?!\s+(?!l(?:\s|[A-ZÁÉÍÓÚÑ]))[a-záéíóúñ])"
```

Caso observado: `#CasoConsorcio | El exvocal Yván Córdova` → se obtiene `Caso Consorcio`, se esperaba `CasoConsorcio El exvocal Yván Córdova`.
Está mal planteado por dos motivos ajenos al regex nuevo:
1. El texto de prueba es corto: ` | El exvocal Yván Córdova` (< 40 caracteres) coincide con `_RE_FIRMA` de v1 (" | Diario X" al final) y se borra. Con el tweet real, más largo, no pasa: `Caso Consorcio El exvocal Yván Córdova afirma que vendió un vehículo y quitó de comer a sus hijos para pagar`.
2. La regla e ("los hashtags dentro de la frase pasan a palabras") separa por mayúsculas: `CasoConsorcio` → `Caso Consorcio`.

En el script queda en `CASOS_OBSERVADOS`, con este motivo: se muestra pero no se exige.

### Barrido de 30 días (19.500 tweets Gemini)
| Medida | v1 | v2 |
|---|---|---|
| Cambian respecto de v1 | — | 8.607 |
| Pierden algún hashtag | — | 5.650 (casi todos etiquetas de medio: #grupofides 2.660, #visión360 1.523, #anf 1.315, #nacional 486…) |
| Pierden un hashtag poco frecuente (< 20) | — | 151 |
| Empiezan en minúscula | 533 | 140 |
| Menos de 5 palabras | 519 * | 532 |
| Vacíos | 230 * | 272 |

\* v1 calculado con la función, sin el respaldo de la app.
En la base `texto_preprocesado` nunca está vacío porque `insert_embeddings` guarda el texto original cuando la limpieza devuelve vacío ([embbedings.py:154](embbedings.py#L154)).

**Hashtags poco frecuentes perdidos: 25 distintos, y ninguno es contenido.**
- Variantes de etiquetas de medio (lo buscado): #radioloyolafides, #radiofidesinternacional, #vision360, #radiofides, #brujuladigital, #ed24noticiasenvivo, #radiofidescobija, #ed24noticiasvivo, #policial, #radiofidesbolivia, #loyolafidessucre, #eldeber, #ultimo, #politica, #economia, #sports360, #loultimoenvivo, #tendencia(s).
- Tweets que son solo un hashtag y una URL (`#Comunicado https://…`, `#Pronunciamiento`, `#POLAND 🇵🇱`, `#Hoyenelmundo`, `#diamundialdelcancerdepulmon`, `Lee la nota completa … #Chile`). v1 también los deja vacíos; solo "conservan" el hashtag por el respaldo de la app.
- `#educación` (48) no se pierde de verdad: es la palabra "Educación" de la etiqueta `[⚛️Innovación y Educación]`, que se elimina a propósito.

10 ejemplos de tweets que pierden un hashtag poco frecuente:
| Hashtag | Original | v2 |
|---|---|---|
| #comunicado | `#Comunicado https://t.co/xZUb8R0Qw9` | (vacío; v1 también) |
| #radioloyolafides | `🟩 #GrupoFides \| #RadioLoyolaFides Los fiscales a cargo del caso evitaron…` | Los fiscales a cargo del caso evitaron brindar declaraciones… |
| #radiofidesinternacional | `🟩 #GrupoFides \| #RadioFidesInternacional El jefe militar operativo de la OTAN…` | El jefe militar operativo de la OTAN ha ordenado… |
| #radiofidescobija | `🟩 #GrupoFides \| #RadioFidesCobija Maestros urbanos de Pando protagonizaron…` | Maestros urbanos de Pando protagonizaron una marcha… |
| #vision360 | `RT @Sports_360Bol: 🔴 #Sports360Bolivia #Vision360 𝗔𝗗𝗥𝗜𝗔́𝗡 𝗘𝗦𝗧𝗔𝗖𝗜𝗢 𝗙𝗨𝗘 𝗘𝗟 𝗠𝗘𝗝𝗢𝗥…` | ADRIÁN ESTACIO FUE EL MEJOR DEL PARTIDO ANTE BLOOMING… |
| #ed24noticiasenvivo | `📹#ED24NoticiasENVIVO\| EDICIÓN MEDIO DÍA VIERNES 06-11-26` | EDICIÓN MEDIO DÍA VIERNES 06-11-26 |
| #brujuladigital | `🔵#BrujulaDigital \| El presidente de Ecuador Daniel Noboa animó…` | El presidente de Ecuador Daniel Noboa animó… |
| #eldeber | `Carla Cordero, de la Fundación Jubileo… 📌Infórmate en … #ELDEBER` | Carla Cordero, de la Fundación Jubileo, explicó… |
| #pronunciamiento | `#Pronunciamiento https://t.co/IRAD03WoNs` | (vacío; v1 también) |
| #chile | `👉🏽 Lee la nota completa https://… #SiempreBolivia #NotaDePrensa #Chile` | (vacío; v1 también) |

**Vacíos solo en v2: 42**, todos plantillas sin texto propio.
Son 38 `#Visión360 #FraseDestacada | URL` (una imagen con una frase) y 4 `RT @Sports_360Bol: #sports360bolivia #visión360 Lea la nota…`.
v1 dejaba solo las etiquetas ("Visión360 Frase Destacada"), que tampoco son contenido. Son candidatos a `__FORMATO__` (parte 4).

Los 140 que empiezan en minúscula en v2 son continuaciones de hilos o tweets cortados ("no se fija un precio único…", "y la Ceremonia de los Premios Bursátiles…"), no hashtags borrados.

### 10 ejemplos ORIGINAL → v1 → v2
| Medio | ORIGINAL | v1 | v2 |
|---|---|---|---|
| GrupoFides | 🟩 #GrupoFides \| #RadioFidesSantaCruz El Magisterio Rural de Santa Cruz se movilizó… | Grupo Fides Radio Fides Santa Cruz El Magisterio Rural de Santa Cruz se movilizó… | El Magisterio Rural de Santa Cruz se movilizó la tarde de este viernes contra la descentralización de los institutos técnicos. |
| ANF (decorado) | 🔵 #GrupoFides \| #ANF #Economía 𝐆𝐨𝐛𝐢𝐞𝐫𝐧𝐨 𝐬𝐮𝐛𝐞 𝐞𝐥 𝐩𝐫𝐞𝐜𝐢𝐨 𝐝𝐞𝐥 𝐝𝐢é𝐬𝐞𝐥… Lea la nota aquí 👉 | Grupo Fides ANF Economía 𝐆𝐨𝐛𝐢𝐞𝐫𝐧𝐨 𝐬𝐮𝐛𝐞… Lea la nota aquí | Gobierno sube el precio del diésel a Bs 20,57 por litro desde hoy |
| ANF (decorado) | 🔵 #GrupoFides \| #ANF #Justicia 𝐄𝐥 𝐓𝐫𝐢𝐛𝐮𝐧𝐚𝐥 𝐒𝐮𝐩𝐫𝐞𝐦𝐨… Lea la nota aquí | Grupo Fides ANF Justicia 𝐄𝐥 𝐓𝐫𝐢𝐛𝐮𝐧𝐚𝐥… Lea la nota | Justicia El Tribunal Supremo de Justicia define la situación de la Presidencia, Saucedo no se presentó |
| GrupoFides (decorado) | 🔵 #GrupoFides \| ¡Ú𝐧𝐞𝐭𝐞 𝐚 𝐧𝐮𝐞𝐬𝐭𝐫𝐨 𝐜𝐚𝐧𝐚𝐥 𝐝𝐞 #𝐖𝐡𝐚𝐬𝐭𝐀𝐩𝐩!… | Grupo Fides ¡Ú𝐧𝐞𝐭𝐞 𝐚 𝐧𝐮𝐞𝐬𝐭𝐫𝐨… | ¡Únete a nuestro canal de Whast App! Conoce las noticias más relevantes… |
| Sports360 | RT @Sports_360Bol: 🔴 #sports360bolivia #visión360 La FBF dio a conocer la nómina… | sports360bolivia visión360 La FBF dio a conocer… | La FBF dio a conocer este viernes por la noche la nómina de convocados… |
| Sports360 / Visión360 | RT @Sports_360Bol: 🔴 #Sports360Bolivia #Visión360 El conjunto nacional clasificó de forma invicta… | Sports360Bolivia Visión360 El conjunto nacional… | El conjunto nacional clasificó de forma invicta a los cuartos de final… |
| Visión360 | 🟠 #Visión360 l Denunciante dice que citarán a Toasó y Tadic… | Visión360 l Denunciante dice… | Denunciante dice que citarán a Toasó y Tadic… |
| Unifranz | [⚛️Innovación y Educación] A diferencia de una grabación convencional… | [ Innovación y Educación] A diferencia de… | A diferencia de una grabación convencional en la que la ubicación de los sonidos es limitada… |
| El Deber | …la selección boliviana de talla baja, se enfrentará a Marruecos… 📌Infórmate en … #ELDEBER | …Infórmate en ELDEBER … | …la selección boliviana de talla baja, se enfrentará a Marruecos… |
| La Razón | La Verde despide el año con otra derrota, Ecuador gana 2-0 #Bolivia #Ecuador #SelecciónBoliviana #FIFA @LaRazon_Bolivia | …Ecuador gana 2-0 Bolivia Ecuador Selección Boliviana FIFA La Razon_Bolivia | (igual que v1) |

Detalles menores que quedan (los dos existían en v1 o son de NFKC):
- **#Justicia**: no está en la lista blanca y queda como "Justicia" al inicio en 43 tweets. Es una etiqueta de sección de ANF, como #Política; conviene agregar `justicia` a `_ETIQUETAS_MEDIO`.
- **´ (acento suelto)**: NFKC lo convierte en espacio + acento combinado (`´Verdecita´` → ` ́Verdecita ́`) en 8 tweets. Se arregla con `texto.replace("´", "'")` antes de NFKC.
- **@LaRazon_Bolivia al final** queda como "La Razon_Bolivia" (igual que en v1, porque es una sola mención y `_RE_MENCIONES_BORDE` exige dos o más). No es de esta tarea.

Muestra de 60: v1 → 0 vacíos y 1 con menos de 5 palabras; v2 → 0 vacíos y 1 con menos de 5 palabras.

### Versión final de `limpiar_tweet_v2` (probada; lista para copiar a la app de embeddings)
Reemplaza en `embbedings.py` desde `_RE_URL` hasta `limpiar_tweet`. Requiere `import html, re, unicodedata`.
```python
import html
import re
import unicodedata

_RE_URL = re.compile(r"https?://\S+|www\.\S+|\bpic\.twitter\.com/\S+", re.I)
_RE_RT = re.compile(r"^\s*RT\s+@\w+\s*:\s*", re.I)
_RE_MENCIONES_BORDE = re.compile(
    r"^(?:\s*@\w+[\s,:]*)+|"                       # menciones al inicio (respuestas)
    r"(?:\s*(?:\||vía|via|por:?)\s*@\w+)+\s*$|"     # "vía @medio" al final
    r"(?:\s+@\w+){2,}\s*$",                         # cadena de 2+ menciones al final
    re.I,
)
_RE_HASHTAGS_COLA = re.compile(r"(?:\s*#\w+)+\s*$")
_RE_CAMEL = re.compile(r"(?<=[a-záéíóúñ])(?=[A-ZÁÉÍÓÚÑ])")
_MULETILLAS = re.compile(
    r"\b(?:lee|lea|leer|mira|conoce|descubre|entérate|enterate|accede)\s+(?:más|mas|aquí|aqui|"
    r"la nota|el video|el vídeo|los detalles)\b[^.\n]*|"
    r"\b(?:más|mas) (?:información|info|detalles)\b[^.\n]*|"
    r"\b(?:en vivo|envivo|último momento|ultimo momento|ahora|urgente|atención|atencion|"
    r"lo último|lo ultimo|exclusivo)\b\s*[:|\-–—]\s*|"
    r"\binf[oó]rmate en\b[^.\n]*|"                                   # El Deber
    r"\blea la noticia completa(?: acá| aca| aquí| aqui)?\b[^.\n]*|"  # La Razón
    r"\blea la\s*$",                                                  # "Lea la" final cortado
    re.I,
)
_RE_URGENCIA = re.compile(
    r"#?\b(?:[uú]ltimo\s?momento|[uú]ltima\s?hora|en\s?vivo|breaking|flash|urgente)\b\s*[:|\-–—]?\s*",
    re.I,
)
_RE_SIMBOLOS = re.compile(r"[←-⇿─-➿⬀-⯿\U0001F000-\U0001FAFF️‍]+")
_RE_FIRMA = re.compile(r"\s+[|•·]\s+[^|•·]{2,40}$")   # " | Diario X" al final

# Solo etiquetas de medio o sección. Los lugares (santacruz, lapaz, bolivia, potosí...) son contenido.
_ETIQUETAS_MEDIO = (
    r"grupofides|anf|visi[oó]n360|sports360(?:bolivia)?|radiofides\w*|radioloyolafides\w*|loyolafides\w*|"
    r"nacional|internacional|mundo|pol[ií]tica|sociedad|econom[ií]a|seguridad|judicial|polic[ií]al|"
    r"ciudades|innovaci[oó]nyeducaci[oó]n|unifranz|endirecto|envivo|[uú]ltimo|lo[uú]ltimo\w*|"
    r"br[uú]juladigital|frasedestacada|tendencias?|eldeber|larazon\w*|unitel|ed24\w*"
)
_RE_BLOQUE_ETIQUETAS = re.compile(
    r"^\s*(?:"
    rf"#(?i:{_ETIQUETAS_MEDIO})(?![\wáéíóúñ])"     # etiqueta conocida, completa
    r"(?!\s+(?!l(?:\s|[A-ZÁÉÍÓÚÑ]))[a-záéíóúñ])"   # si sigue una minúscula (salvo el separador "l"), es parte de la frase
    r"\s*(?:[|•·:/\-–—]+|l(?=\s|[A-ZÁÉÍÓÚÑ]))?"    # separador opcional, incluido el "l" de Visión360
    r"\s*)+"
)
_RE_CORCHETE_INICIAL = re.compile(r"^\s*\[[^\]]{1,40}\]\s*")   # "[⚛️Innovación y Educación]"


def limpiar_tweet_v2(texto):
    texto = html.unescape(str(texto or ""))              # &amp; -> & (y el resto de entidades)
    texto = unicodedata.normalize("NFKC", texto)         # 𝐋𝐚𝐫𝐚 -> Lara
    texto = _RE_RT.sub("", texto)
    texto = _RE_URL.sub(" ", texto)
    texto = _RE_SIMBOLOS.sub(" ", texto)
    texto = _RE_BLOQUE_ETIQUETAS.sub("", texto)          # etiquetas de medio/sección al inicio
    texto = _RE_CORCHETE_INICIAL.sub("", texto)          # [Etiqueta] al inicio
    texto = _RE_MENCIONES_BORDE.sub(" ", texto.strip())
    texto = _RE_HASHTAGS_COLA.sub(" ", texto)            # hashtags de relleno al final
    texto = _RE_FIRMA.sub("", texto)
    texto = _MULETILLAS.sub(" ", texto)
    texto = _RE_URGENCIA.sub(" ", texto)
    # menciones / hashtags dentro de la frase se conservan como palabras
    texto = re.sub(r"[@#](\w+)", lambda m: _RE_CAMEL.sub(" ", m.group(1)), texto)
    texto = re.sub(r"\s[-–—|]+\s", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip(" -–—|:·•")
    return texto
```
Opcionales, no probados en el barrido: agregar `|justicia` a `_ETIQUETAS_MEDIO` y `texto = texto.replace("´", "'")` antes de NFKC.

### Recomendación
**Sí, listo para la parte 3b.**
Las pruebas pasan (11 de 12; el caso observado está mal planteado, no es un error del regex).
En 30 días v2 no borra ningún hashtag que sea contenido. Baja los textos que empiezan en minúscula de 533 a 140, y corrige las letras decoradas y las etiquetas de medio en 8.607 tweets.

Tres cosas a tener en cuenta en la 3b:
1. Conservar en la app el respaldo `limpiar_tweet_v2(...) or texto original` para los 272 vacíos. O mejor: mandar esos tweets sin texto propio (FraseDestacada, "#Comunicado + URL") directo a `__FORMATO__` en la parte 4.
2. Decidir si se incluyen los dos opcionales (#Justicia y ´) antes de regenerar, porque cambiarlos después obliga a regenerar de nuevo.
3. Copiar el bloque de arriba tal cual, con las secuencias `←…` en `_RE_SIMBOLOS`: el bloque se probó así.
