## Reporte 2.2 parte 1b
### Resultados por umbral
| UMBRAL_CANDIDATO | Tweets sin tópico | Asignados | % | BIEN | TEMA | MAL | Precisión (BIEN/45) |
|---|---|---|---|---|---|---|---|
| 0.55 | 14669 | 2346 | 16% | 29 | 15 | 1 | 64% |
| 0.60 | 14669 | 2070 | 14% | 30 | 13 | 2 | 67% |

Referencia: con 0.40 se asignaban 2862 (20%), con una precisión de ~55% en 30 tweets.
Desglose: 0.55 → muestra al azar 23/7/0, más dudosas 6/8/1. 0.60 → muestra al azar 22/7/1, más dudosas 8/6/1.

### Distribución por rango de similitud (umbral elegido)
| similitud | tweets |
|---|---|
| (0.0, 0.5] | 0 |
| (0.5, 0.55] | 0 |
| (0.55, 0.6] | 0 |
| (0.6, 0.7] | 929 |
| (0.7, 0.8] | 819 |
| (0.8, 1.0] | 322 |

### Errores (TEMA y MAL) del umbral elegido
| similitud | tópico | tweet (80 caracteres) | tipo | por qué |
|---|---|---|---|---|
| 0.63 | 33 Putin y política exterior rusa | RT @tomselliott: @EU_Commission This you? https://t.co/SQYcjnmXz3 | MAL | Sin contenido: solo una mención y un enlace |
| 0.60 | 3 Fútbol boliviano | RT @Sports_360Bol: 🔴 #sports360bolivia #visión360 El piloto italiano, actual ca | MAL | Automovilismo, no fútbol; lo atrae la plantilla de Sports360 |
| 0.61 | 3 Fútbol boliviano | 🟠 #Visión360 #EnDirecto I El Servicio Departamental de Deportes (SEDEDE La Paz) | TEMA | Premiación de periodistas deportivos, no fútbol |
| 0.73 | 3 Fútbol boliviano | RT @Sports_360Bol: 🔴 #sports360bolivia #Visión360 El partido ante Países Bajos | TEMA | Fútbol europeo (Alemania), no boliviano |
| 0.78 | 3 Fútbol boliviano | RT @Sports_360Bol: 🔴 #Sports360Bolivia #Visión360 El martes perdió por 2-1 con | TEMA | Partido contra Ferro Carril Oeste (Argentina) |
| 0.66 | 533 Bolívar, líder del fútbol boliviano | Guabirá golea 5-1 a San Antonio y quiere un cupo internacional #Guabirá #SanAnto | TEMA | Otro partido de la liga |
| 0.64 | 533 Bolívar, líder del fútbol boliviano | Después de negarlos a la selección, Always Ready hace jugar a Gómez y Maraude ht | TEMA | Otra noticia: conflicto entre el club y la selección |
| 0.60 | 938 Always Ready vence a Real Potosí… | Masloren Castro 41' ST, anota para Perú, Perú 🇵🇪 (2) vs. (0) Bolivia 🇧🇴 en el | TEMA | Amistoso de la selección, no la Copa Bolivia; lo atrae la plantilla de goles |
| 0.64 | 469 Mariaca trasladado a cárcel Cantumarca | El exjuez Hebert Zeballos se descompensó la mañana de este jueves en el penal de | TEMA | Otro reo, otro caso (maletas) |
| 0.67 | 907 Perdonazo tributario en Santa Cruz | La Paz: Alcaldía presenta observaciones a la ley de alivio tributario y posterga | TEMA | Alivio tributario de La Paz, no de Santa Cruz |
| 0.60 | 898 Cumbre trilateral Trump, Xi y Putin | #Mundo I La presidenta de México, Claudia Sheinbaum, afirmó el martes que las re | TEMA | Relación México-China, no la cumbre |
| 0.60 | 794 Propuesta y debate del nuevo Código Minero | 🟠 #Visión360 l Alza del diésel: mineros asalariados en emergencia y cooperativis | TEMA | Sector minero, pero la noticia es el alza del diésel (176) |
| 0.60 | 38 Vicepresidente Lara: Críticas y destitución | Lara denunció penalmente a los tres legisladores implicados en cuoteo de cargos | TEMA | Es el caso cuoteos (975); comparte solo al protagonista |
| 0.60 | 19 Actualidad Educativa Bolivia | MINISTERIO DE EDUCACIÓN SOCIALIZA NORMATIVA Y RECOGE PROPUESTAS PARA FORTALECER | TEMA | Formación técnica, no el conflicto del magisterio |
| 0.60 | 29 Crisis humanitaria en Gaza | 🟠 #Visión360 \| Irán dice que dos petroleros chocaron con minas en Ormuz y reivin | TEMA | Estrecho de Ormuz; el tópico real es la tensión Irán–Israel |

Nota: los errores están repartidos en todo el rango de similitud (0.60 a 0.78), no solo cerca del umbral.
Subir más el umbral recortaría cobertura sin eliminarlos: la causa está en los tópicos amplios y en las plantillas de los medios.

### Tópicos que absorben tweets de otras noticias
- 3 Fútbol boliviano: 3 TEMA + 1 MAL. Absorbe cualquier tweet de Sports360 (fútbol extranjero, automovilismo, premiaciones)
- 533 Bolívar, líder del fútbol boliviano: 2 TEMA (cualquier partido de la liga)
- 938 Always Ready vence a Real Potosí en la final de ida: 1 TEMA (más 1 TEMA con 0.55: otro partido de la liga)
- 469 Mariaca trasladado a cárcel Cantumarca: 1 TEMA (más 2 TEMA con 0.55: otros casos judiciales y penitenciarios)
- 794 Propuesta y debate del nuevo Código Minero: 1 TEMA (más 2 TEMA con 0.55: cualquier noticia minera)
- 19 Actualidad Educativa Bolivia: 1 TEMA
- 38 Vicepresidente Lara: 1 TEMA
- 898 Cumbre trilateral: 1 TEMA
- 907 Perdonazo tributario: 1 TEMA
- 29 Crisis humanitaria en Gaza: 1 TEMA
- 33 Putin y política exterior rusa: 1 MAL
- 176 Eliminación subvención y alza diésel (con 0.55): 2 TEMA (ley de hidrocarburos, reservas de gas)
- 897 Declaración de Leonardo Loza (con 0.55): 1 MAL (paro del transporte de Cochabamba por el diésel)

### Tópicos con nombre engañoso
- 92, "Visita del Rey de España a Bolivia": viajes internacionales del presidente Paz (Madrid, Lima, Cumbre Iberoamericana)
- 538, "Aniversarios militares de Bolivia": aniversario del departamento del Beni (184 años)
- 861, "Intervención policial en el Instituto Pedro Domingo Murillo": represión policial a las protestas del magisterio urbano en La Paz (FELCC, Anaí Bozo)
- 469, "Mariaca trasladado a cárcel Cantumarca": atentado en el penal El Abra de Cochabamba contra el exfiscal
- 938, "Always Ready vence a Real Potosí en la final de ida…": la Copa Bolivia completa (semifinales y final), con minuto a minuto de goles
- 19, "Actualidad Educativa Bolivia": paro y conflicto del magisterio por la descentralización educativa
- 295, "Ley antibloqueos Santa Cruz": declaraciones del gobernador Juan Pablo Velasco sobre cualquier tema
- 29, "Crisis humanitaria en Gaza": tensión Irán–Israel/EE.UU. (posible ataque, armas químicas)
- 91, "Trump convoca cumbres Bolivia invitada": nominación de Kara Frederick como embajadora de EE.UU. en Bolivia
- 628, "Evento Futures Week 2026 en Santa Cruz": notas de Unifranz publicadas por GrupoFides (#InnovaciónyEducación #Unifranz)
- 907, "Perdonazo tributario en Santa Cruz de la Sierra": alivios tributarios municipales de Santa Cruz y de La Paz
- 541, "Elección de Carlos Ortega como presidente del TSJ": sucesión en la presidencia del TSJ (Ruiz, Rosell, Ortega)
- 33, "Putin y política exterior rusa": sus tweets centrales son los mismos que los del 898 (cumbre trilateral); probable duplicado

### Formatos no detectados
- 8, "Columnas Brújula Noticias": plantilla "Brújula Noticias te invita a leer la columna de…"
- 21, "Unifranz educación innovadora y global": plantilla "[⚛️Innovación y Educación]", con textos idénticos repetidos
- 628, "Evento Futures Week 2026 en Santa Cruz": notas patrocinadas de Unifranz en GrupoFides
- 138, "Innovación alimentaria y censo agropecuario": campaña del INE #CensoAgropecuario 2026 ("¡X también cuenta!")
- 144, "Temperaturas y tiempo en Bolivia": pronóstico diario (Senamhi)
- 938 (en parte): plantilla de minuto a minuto "X anota a los N'PT, @Club (1) vs (0) @Club…", que atrae cualquier partido
- 3 (en parte): plantilla "RT @Sports_360Bol: 🔴 #sports360bolivia #Visión360", que atrae cualquier deporte
- Temas de opinión permanentes con RT en inglés (no son noticias): 133 Israel, 135 Irlanda, 311 Críticas a la UE, 863 Ucrania

### Valor elegido y motivo
UMBRAL_CANDIDATO = 0.60

Es el de mejor precisión (30/45 = 67%, frente a 29/45 = 64% con 0.55) y asigna el 14% (más del 12% exigido).
AVISO: los dos valores quedan por debajo del 75% de precisión, así que se deja 0.60 según la regla.
Los errores restantes no dependen del umbral, sino de tópicos amplios (3, 533, 938, 794, 469) y de plantillas de medios.
La mejora vendrá de la parte 4 (formatos a __FORMATO__) y de dividir o renombrar esos tópicos, no de subir más el umbral.
