# Plan de cierre: evaluación del proyecto y quién hace qué (22/11)

Evaluación del proyecto completo (Claude, a pedido de Tomás), críticas, mejoras que suman valor
y el reparto entre Tomás y Bauty hasta la entrega. Reemplaza el «Camino a la entrega» de
[ANALISIS-ESTADO](ANALISIS-ESTADO.md). Los números salen de la [BITACORA](BITACORA.md); la
historia de la red de entrada, de [RED-ENTRADA](RED-ENTRADA.md).

**Fechas:** congelar el 4/12, entrega el 7/12 (informe IEEE ≤ 8 páginas + póster), expo el
12/12. **Reemplazadas el 3/12: mandan las de la sección 0.**

## 0. Plan del 3/12 al 15/12 (reemplaza el calendario de la sección 7)

Fechas informadas por Bauty el 3/12. Lo marcado «a confirmar» se confirma hoy con la cátedra.

| Fecha | Qué | Qué tiene que estar |
|---|---|---|
| **vie 4/12** | Entrega parcial | **Confirmado por el tutor (Agus) el 4/12:** «algo que tengan con resultados» y un resumen de lo que hay. Sirve el póster aunque no sea el final, o un primer boceto del informe. Va el **póster en borrador** con los resultados, más un mail corto que cuente el estado |
| **lun 7/12** | Defensa del TP | Póster **impreso**, presentación oral y demo en vivo si el lugar lo permite |
| **mar 15/12** | Entrega final | Código, enlaces a los datos, informe ≤ 8 páginas (que va con esta entrega: **a confirmar**) y póster |

La expo del 12/12 de la nota del 18/11: **a confirmar** si sigue.

### 0.1 Reglas hasta el 15

- **Desde el 4/12, `main` queda siempre lista para la demo.** Lo nuevo va en ramas y entra
  apagado por defecto hasta probarse en la Mac con la ELP.
- **El póster del 7 cuenta lo medido hasta el sábado 5.** Lo que se mida después va al informe.
- **Póster:** un editor (Bauty); Tomás entrega figuras y correcciones. Cada número, con su
  entrada de BITACORA (sección 4 de [POSTER-INSUMOS](POSTER-INSUMOS.md)).
- **Imprenta:** para tenerlo el lunes 7 hay que mandarlo el sábado 5 a la mañana. Confirmar hoy
  el lugar, el horario y el tamaño (A0 o A1, vertical).
- Lo que suma nota, en orden:
  1. demo en vivo que anda;
  2. números con la cámara real, no solo de simulación;
  3. un aporte propio claro (red de entrada, autocalibración y U-Net), con los resultados
     negativos contados como hallazgos;
  4. un póster claro, que tiene puntaje propio;
  5. modos medidos con personas.

### 0.2 Día por día

| Día | Bauty (Mac, ELP, `depth/`) | Tomás (PC, `app/`, coordinación) |
|---|---|---|
| **jue 3** | Ensayo de la app desde `main` con la ELP ([PRUEBA-EN-VIVO](PRUEBA-EN-VIVO.md), `uv sync` con todos los extras): cuatro modos, voz y distancia precisa. Grabar 2–3 min de video de respaldo. Con Claude, sin cámara: evaluar el lugar 2 (`bench marcar`, `bench evaluar` con tablero, perfil `camara-desconocida-2` y U-Net) y escribir la entrada del 24/11 en BITACORA. Esqueleto del póster | Confirmar con la cátedra qué piden el 4 y el 7, y si el informe va el 15. Subir por PR lo que tenga sin integrar desde el 24/11, **solo si ya está probado**. Figuras: E0 por cámara, capturas del stand y de «Cámara nueva», diagrama del sistema. Imprenta |
| **vie 4** | Entrega parcial: app + video + póster borrador. A la tarde: prototipo del corrimiento por desplazamiento sobre clips, sin cámara (sección 0.3) | Revisar el borrador del póster y mandar correcciones. Empezar en rama los arreglos del lugar 1 (sección 0.4) |
| **sáb 5** | Cerrar el póster al mediodía con el lugar 2 y, si ya hay número, el corrimiento sobre clips (si no, va como próximo paso). Mandar a imprimir | Revisar cada número del póster contra BITACORA |

**Estado al 4/12 a la mañana:** el lugar 2 ya está evaluado (BITACORA 2026-12-03, T04/A). Con
el tablero mide 1,3 % de error mediano; tratada como desconocida, 46 %, y casi todo es el
corrimiento (corregido, 1,2 %). Eso cambia dos cosas: el número central del póster pasa a ser
el 1,3 %, y Tomás suma los puntos 5 y 6 de la sección 0.4.

#### Viernes 4 y sábado 5, en detalle

**Bauty (con Claude):**

| Cuándo | Tarea | Listo cuando |
|---|---|---|
| vie 4, mañana | Si el ensayo del 3 no se hizo: `git pull` en `main`, `uv sync` con todos los extras y abrir la app con la ELP ([PRUEBA-EN-VIVO](PRUEBA-EN-VIVO.md)). Probar buscar, distancia, leer y describir, y la voz | Los cuatro modos responden por voz al menos una vez |
| vie 4, mañana | Grabar 2–3 min de pantalla con la app en uso (video de respaldo para la entrega y la defensa) | Video guardado fuera de Git, con el enlace en BITACORA |
| vie 4, lo antes posible | Póster en borrador: estructura, textos cortos, los números de [POSTER-INSUMOS](POSTER-INSUMOS.md) §5 (incluido el lugar 2) y las figuras que haya | PDF del borrador |
| vie 4 | **Entrega parcial:** mandarle a Agus el póster en borrador y un mail corto con el estado (qué anda, qué se midió, qué falta hasta el 15). El video de la app, si está, como enlace | Mail enviado |
| vie 4, tarde y noche | Prototipo del corrimiento por desplazamiento sobre los clips (sección 0.3, paso 1), sin cámara | `c` comparado contra el tablero en BITACORA, salga bien o mal |
| sáb 5, hasta el mediodía | Incorporar las correcciones de Tomás. Si el prototipo dio número, sumarlo; si no, va como próximo paso | Póster final en PDF |
| sáb 5, mediodía | Mandar a imprimir (tamaño y lugar confirmados por Tomás) | Confirmación de la imprenta |
| sáb 5, tarde | Decidir con Tomás el `b_factor` de la ELP (0,6 seguro y ancho; 0,1–0,3 más justo). Si cambia, va en rama y se prueba en la Mac antes de entrar | Decisión en BITACORA |

**Tomás:**

| Cuándo | Tarea | Listo cuando |
|---|---|---|
| vie 4, temprano | Lo del 4 ya está confirmado (póster en borrador con resultados). Falta confirmar con la cátedra qué piden el 7, si el informe va el 15 y si sigue la expo del 12. Avisarle a Bauty | Respuesta en el grupo y en BITACORA |
| vie 4 | Imprenta: lugar, horario del sábado, tamaño (A0 o A1, vertical) y formato del archivo | Datos pasados a Bauty |
| vie 4 | Figuras para el póster: diagrama del sistema, E0 por cámara, capturas del stand y de «Cámara nueva». Mandarlas como PNG o SVG | Figuras en manos de Bauty |
| vie 4, tarde | Revisar el borrador del póster y mandar correcciones (textos y figuras) | Correcciones enviadas |
| vie 4 en adelante, en rama | Arreglos del lugar 1 (sección 0.4), empezando por **el punto 5**, que explica parte del error del lugar 2 | PR con tests, apagado por defecto hasta probarse en la Mac |
| sáb 5, mañana | Revisar cada número del póster contra BITACORA y POSTER-INSUMOS | Visto bueno antes de imprimir |
| sáb 5 | PR #99 (README en inglés): actualizar fechas y la línea vieja de «Bauty, desde el 21/11», e integrarlo o cerrarlo | PR integrado o cerrado |
| sáb 5, tarde | Decidir el `b_factor` con Bauty | Decisión en BITACORA |
| **dom 6** | Preparar la Mac de la demo (checklist de [EXPO](EXPO.md)) | Dos ensayos completos de la defensa entre los dos, con las preguntas difíciles (0.5) |
| **lun 7** | **Defensa** | **Defensa** |
| **mar 8 – jue 10** | Estimador del corrimiento en `depth/` con tests y evaluado en clips. Sesión M8/M10 con la cámara ([MEDICION-MODOS](MEDICION-MODOS.md)) | Paso «corrite de costado» en «Cámara nueva» y arreglos del lugar 1. Sesión M8/M10 por Discord. Si los corre en su PC: el corrimiento en recorridos simulados con verdad conocida |
| **vie 11 – sáb 12** | **Medición real final con la ELP** (0.3, paso 3). D435i si se consiguió | Evaluar lo que se pueda en la PC; figuras del informe |
| **dom 13 – lun 14** | Informe: método de profundidad, datos y resultados de profundidad. Reproducir lo de Tomás desde cero | Informe: introducción, sistema (app, voz, detección y modos) y sus resultados. Reproducir lo de Bauty desde cero. README (PR #99), ROADMAP y BITACORA al día |
| **mar 15** | **Entrega final** | **Entrega final** |

La discusión del informe se escribe entre los dos. En el archivo final edita uno por vez.

### 0.3 La mejora: medir el corrimiento con un desplazamiento

**El problema (lugar 1, BITACORA 23/11):**
- La ELP tratada como desconocida mide con 41,6 % de error mediano.
- La causa es un corrimiento de ~18 px de disparidad (a 1920): el giro horizontal entre los
  ojos más la diferencia de centros.
- Ese giro no deja rastro en las filas, ni en un solo par.
- La calibración con dos objetos lo corrige a ±10 %, pero se pierde al girar la cámara o
  reiniciar, porque la alineación en vivo se vuelve a ajustar.

**La idea:**
- Siempre hay una persona que puede mover la cámara. Al girarla se mide la focal y la lente
  (ya hecho: −0,6 % en la ELP real con G).
- Al **correrla de costado 30–50 cm o dar dos o tres pasos**, el mismo ojo ve la escena desde
  dos lugares. Con la focal ya medida, eso da la profundidad de cada punto salvo un factor de
  escala, sin el giro entre ojos.
- Para cada punto, la disparidad estéreo tiene que ser `a · (1/z) + c`. La ordenada `c` de la
  recta ajustada sobre muchos puntos es el corrimiento.
- No hace falta saber cuánto se movió la cámara. La escala sale de la separación (hoja de
  datos) o de un objeto.
- Es la autocalibración clásica de un par estéreo que se mueve. Reutiliza el emparejamiento
  entre cuadros que ya usa `src/visionx/app/autocalibracion.py`.

**El alta quedaría así (~40 s, guiada por voz):**
1. girar (focal y lente);
2. correrse de costado (corrimiento);
3. separación o un objeto (escala);
4. un objeto a distancia conocida como **control**, no para ajustar. Si falla, la cámara queda
   «aproximada».

**Requisitos del gesto:** ≥ 20–30 cm de desplazamiento y una escena con cosas cerca y lejos.
Contra una pared lisa, la recta no queda determinada.

**Pasos:**
1. **Sin cámara, 4–5/12 (Bauty / Claude).** Sobre los clips con la cámara en movimiento
   (`dev-1114-buscar-a/b/c`, `acercarse-*`), con la focal de G, comparar `c` contra el
   corrimiento que da el tablero.
2. **Integración, 8–10/12.** Bauty: estimador en `depth/` con tests y una interfaz pública
   (pares + focal → corrimiento en px, su σ y la cantidad de puntos). Tomás: el paso en
   «Cámara nueva» y guardar el corrimiento en el perfil junto con la alineación. Volver a
   estimarlo mientras se camina es opcional y va apagado por defecto.
3. **Medición real, 11–12/12 (Bauty con la ELP).** Dos lugares nuevos con cinta y plomada, ~8
   stickers cada uno (repartidos como en la sección 6), con el alta completa. Comparar en la
   misma escena:
   - el tablero;
   - el perfil sin corrimiento (como el lugar 1);
   - el perfil con corrimiento por desplazamiento;
   - el perfil calibrado con dos objetos.

**Criterio de éxito, escrito antes de medir:**
- En los clips, `c` a ≤ 0,3 px (a 1920) del tablero en la mediana de los tramos. Con
  f·B ≈ 36 px·m, eso es < 3 % a 3 m.
- En la cinta, error mediano por objeto a ≤ 2 puntos del tablero, sin ningún objeto de
  referencia (solo la separación de 6 cm).
- Si no llega: queda la calibración con dos objetos y la alineación congelada, y se informa
  como resultado negativo.

### 0.4 Arreglos del lugar 1 (Tomás, en rama, del 4 al 10)

1. **Congelar la alineación al calibrar.** «Calibrá» y el corrimiento se guardan con la
   alineación con la que se midieron. Si la alineación en vivo cambia, se vuelve a estimar
   el corrimiento.
2. **El contador del giro y del desplazamiento avanza con el movimiento**, no con el tiempo, y
   pide «movela más» o «apuntá a algo con cosas cerca y lejos».
3. **La alineación en vivo (C) escribe sus eventos en la traza**, para que se pueda observar.
4. **Duda total:**
   - suma la duda de cada paso del alta: la de la focal, el residuo de la recta del
     corrimiento y la tolerancia de la escala;
   - en el lugar 1 dijo «a más o menos 1 metro» para una botella a 2,4 m.
5. **Después de «calibrá», la distancia sale del modelo continuo (agregado el 4/12).** En el
   lugar 2 las respuestas posteriores a calibrar vinieron de `640x360-i4p2w30` y no del
   preciso, aunque el preciso se calculó. Los dos objetos usados para calibrar quedaron a −8 %
   y −10 %, cuando deberían volver exactos (BITACORA 2026-12-03, T04/A). Revisar qué modelo
   usa «calibrá» para medir y cuál usa la respuesta, y que sean el mismo.
6. **«Calibrá» con un objeto, si la separación es conocida, corrige solo el corrimiento
   (agregado el 4/12).** En el lugar 2, offline, un objeto lejano (el bolso a 3,2 m) dejó el
   resto en 1,6 % de error mediano; dos objetos, ajustando escala y corrimiento, 3,3 %. Con dos
   objetos la escala se ajusta al ruido. La escala tiene que salir de la separación del perfil;
   el objeto, cuanto más lejos, mejor.

### 0.5 Preguntas que hay que tener respondidas para la defensa

- «¿Esto está medido en simulación o con la cámara?». Separar siempre: simulación (+0,2
  puntos sobre la calibrada) y real (focal −0,6 %; lugar 1 y lugar 2).
- «¿Qué hicieron ustedes y qué es preentrenado?». CREStereo y YOLO congelados. Son propias la
  red de entrada, la autocalibración, la U-Net de incertidumbre, la app y la voz.
- «¿Por qué abandonaron la red de alineación?». El clásico le ganó (19/11). El problema real
  no era alinear: era no conocer la cámara.
- «¿Cuándo se equivoca?». El giro horizontal entre ojos (lugar 1 y lugar 2: sin corregirlo,
  46 % con la ELP tratada como desconocida), las paredes lisas y la duda que todavía promete de
  más.
- «¿Qué tan bien mide?». Con la cámara calibrada, 1,3 % de error mediano contra cinta y
  plomada (lugar 2, 8 objetos de 0,5 a 3,5 m). Desconocida y con el corrimiento corregido,
  1,2 %. El ±6 % del lugar 1 venía de la referencia, no del sistema.

### 0.6 Fuera hasta el 15 (se informa como continuidad, no se borra)

- Raspberry y portátil (T19), alerta (T20), Lite (T17), Fusion-FFS (T18) y comparadores (T14).
- Video real para la parte real de D y reentrenar la U-Net con cámaras variadas.
- Prueba con personas (E): solo si sobra tiempo del 8 al 10.
- Test público reservado de B5 y Fusion: **a decidir** si se corre una vez para la tabla de
  Fusion del informe o se informa como no corrido.

## 1. Veredicto

El discurso es bueno y alcanza para la materia con margen. Hay tres cosas que pocos trabajos
tienen juntas:

1. **Un sistema que funciona de punta a punta.** Cuatro modos por voz, CREStereo, detección y
   Claude solo para lo abierto.
2. **Una pregunta de investigación con números:** ¿se puede usar cualquier cámara estéreo sin
   calibrarla? E0 mide el problema. La red de entrada más el movimiento lo atacan.
3. **Resultados negativos bien documentados:** Fusion, y la red de alineación contra el clásico.

**Lo que hay hoy, en números:**

| Qué | Resultado |
|---|---|
| Enchufar sin calibrar (E0) | 33–78 % de error en distancia, contra 3–8 % calibrada |
| Red de entrada v2, sola | 12,7 % de error en la focal por cuadro (8 escenas × 9 cámaras); bien en Replica y mal en las casas de HSSD |
| Red + 15 s girando la cámara (autocalibración) | **0,9 % de error en la focal** (P90 3,6 %), con la duda bien puesta (cubre el 89 %) |
| Sin la red como punto de partida | Falla en todo el gran angular de 130 °: la red es el seguro contra cámaras raras |
| Sistema completo con la focal de la red (E3) | 8,7 % de error medio en distancia, contra 9,8 % suponiendo una ELP y 5,2 % calibrada |
| **Sistema completo: red + 15 s girando + separación + objeto (E3)** | **5,4 % (mediana 3,4 %): +0,2 puntos sobre la calibrada.** Con la focal de la red sola, 13,5 % |
| Pantalla «Cámara nueva» con todo integrado | ZED 2 simulada: midió 109 ° (real 110 °), alineó los ojos de 6,8 a 0,2 px y quedó «precisa» |

### Qué se puede afirmar hoy (y qué no)

- **Sí, en simulación:** con 15 s girando la cámara, la separación de la hoja de datos y un
  objeto a distancia conocida, una cámara estéreo desconocida mide con el mismo error que una
  calibrada con tablero (+0,2 puntos; 9 cámaras × 8 escenas).
- **Sí:** en modo continuo y por píxel, el error que queda es casi todo de CREStereo.
- **Sí, con matiz, en modo preciso y por objeto** (lo que usa la voz):
  - la cámara estimada da **0,83 % de mediana** contra 0,34 % de la calibrada (9 cámaras);
  - los objetos con más de 10 % de error pasan de 2 a 4 %;
  - la diferencia es el resto de la focal (~1 %): a 2 m son ±2 cm.
  - BITACORA 22/11 (noche).
- **Todavía no:** «funciona con cámaras reales». Falta la prueba A con la ELP. La autocalibración
  ya mide la lente (G, simulación: focal 1,2 % de mediana con lentes de hasta k1 −0,3), pero
  falta probarla con una lente real.
- **No:** «sin hacer nada». Hacen falta los mini-setups: girar, la separación o un objeto.

## 2. Críticas, de la más grave a la menos grave

1. **Casi todo está medido en simulación.** La prueba real (E5) está en 0. Plug and play, red,
   movimiento e incertidumbre se midieron sobre renders. Es lo primero que van a preguntar.
2. **La historia está dispersa.** En 8 páginas no entra todo: Fusion, alineación, YOLOE, VLM,
   sonar, U-Net, red de entrada, movimiento. Hace falta una columna vertebral (sección 5).
3. **El pedido original del profesor** era adaptar CREStereo a pares sin rectificar con una red
   de alineación. Terminó en «el clásico le gana a la red» (19/11). Hay que contarlo como
   hallazgo que lleva al giro actual: el problema real no era alinear, era no conocer la cámara.
4. **La incertidumbre total no llega a la voz.** Hoy la voz usa solo la U-Net, entrenada con la
   ELP. No suma la duda de la cámara ni la de la escala (PLUG-AND-PLAY, sección 6). Con una
   cámara desconocida, la simulación mostró que la cobertura cae de 96 % a 47–84 %: la voz diría
   «precisa» sin serlo.
5. **La autocalibración no manejaba distorsión.** Resuelto en simulación el 22/11 (G,
   BITACORA): focal y k1 juntas. Falta la prueba con la ELP, y la duda es optimista (cobertura
   73 %).
6. **Documentos viejos.** El ROADMAP es del 18/11, dice que no hay código y que la entrega es el
   10/12.
7. **El informe y el póster no empezaron.**

## 3. Mejoras que suman valor, por valor sobre costo

| # | Mejora | Por qué suma | Quién |
|---|---|---|---|
| **A** | **Plug and play real con la ELP:** tratarla como desconocida (`camara-nueva --fuente usb --dispositivo "Otra"`), girarla 15 s y comparar con su calibración de tablero; después, cinta con 10–15 objetos | El primer número real del aporte central | Bauty |
| **B** | **Duda total en la voz:** la duda de la cámara (focal medida, escala) se suma a la de la U-Net antes de elegir «a 2 metros», «a unos 2 metros» o «no puedo medir bien» | Cumple la promesa de honestidad con cualquier cámara | Tomás: **hecho el 22/11**, falta probarlo en la ELP |
| **C** | **Se recalibra sola:** alinea los ojos al arrancar y, si el desfase sube (golpe), vuelve a alinear sola | Útil (una cámara en el pecho se golpea) y fácil de mostrar. Además tapaba un hueco: el perfil de «Cámara nueva» no guardaba la alineación | Tomás: **hecho el 22/11**, falta probarlo en la ELP |
| **D** | **La geometría entrena a la red (v3):** etiquetas del movimiento, primero en simulación y después con video real | El costado de investigación más fuerte: auto-supervisión sin tableros | Tomás etiqueta y evalúa; Bauty entrena |
| **E** | **Prueba con personas:** 5–6 compañeros con los ojos vendados, 3 tareas (encontrar, distancia, leer), éxito y tiempo, con consentimiento | Evaluación con usuarios: muy valiosa en un trabajo de asistencia | Bauty con la cámara; Tomás organiza |
| **F** | **Demo «traé tu cámara» en la expo:** cualquier cámara estéreo se calibra en vivo | La frase de la expo; sale de A + C | Los dos |
| G | **Distorsión en la autocalibración:** buscar k1 junto con la focal | Necesario para cámaras baratas reales | Tomás (Codex) |

**Lo que no se hace:** Raspberry/portátil, Lite, Fusion-FFS, detectores nuevos, más renders. Hay
datos de sobra; el cuello de botella es validar en real y escribir.

## 4. Quién hace qué

| | **Bauty** | **Tomás** |
|---|---|---|
| Equipos | Mac M2 Max (entrena con MPS; corre todo muy bien), **la ELP** | PC con Radeon (CREStereo ONNX, Habitat), **todos los datos en `D:`** |
| Planes | Claude 100 USD | 2 × Claude 20 USD, 1 × Codex 20 USD |

### Bauty (todo lo que necesita la cámara o entrenar)

1. **A: plug and play real con la ELP.** Guía en la sección 6. Incluye la medición con cinta
   grabada, que reemplaza al banco ELP (paso 4).
2. **D: entrenar la v3** con las etiquetas de la geometría (`outputs/autoetiquetas/`, en el
   Drive), más el control con la cámara verdadera. Mezclar con los datos de siempre, partir de
   la v2. Detalle en [RED-ENTRADA](RED-ENTRADA.md).
3. **Video real para la v3:** grabar recorridos girando la ELP en 5–10 lugares distintos.
   Después, la D435i cuando se consiga. Tomás los etiqueta en la PC.
4. **U-Net con cámaras variadas** (`cache-crestereo`, en el Drive), y guardar el factor de b en
   el checkpoint de la red de entrada (×1,79 en val; fuera de val hace falta ×3,6).
5. **Todas las pruebas con cámara:** probar en la ELP real lo que programe Tomás (B, C, G); la
   D435i (calibración de fábrica, «Cámara nueva», cinta); la prueba con personas (E).
6. **Ensayar la expo en la Mac**, que es la máquina de la demo.

### Tomás (código sin cámara, evaluación, coordinación)

1. **B y C**: hechas y probadas en simulación el 22/11 (guía para la ELP en la sección 6).
2. **D:** etiquetas de la geometría (`gtsynth autoetiquetas`) y **evaluar cada checkpoint** que
   entrene Bauty con el mismo protocolo (8 escenas × 9 cámaras + E3 en la Radeon), el mismo día.
3. **G: distorsión** en la autocalibración: hecha en simulación el 22/11 (BITACORA). Falta
   ajustar la duda y el modo rápido.
4. **Martes 25/11 en la facultad:** pedir la otra ELP y ver si hay RealSense para la expo.
5. **Organizar E:** tareas, planilla y consentimiento.
6. **Poner al día ROADMAP y TECNICO.**

### Sin dueño todavía

- **Informe y póster.** Se decide después, pero conviene arrancarlos antes del 26/11.

## 5. El discurso (columna vertebral del informe y del póster)

> Enchufá cualquier cámara estéreo, girala 15 segundos y VisionX la calibra sola: mide la lente
> con menos de 1 % de error, alinea los dos ojos y te dice a qué distancia están las cosas, con
> un margen honesto. Y cada cámara que se calibra así le enseña a la red a reconocer la
> siguiente.

El número que lo sostiene (simulación, 72 recorridos, 9 cámaras): con 15 s girando, la
separación de la hoja de datos y un objeto a distancia conocida, una cámara desconocida mide con
**+0,2 puntos** de error sobre una calibrada con tablero (5,4 % contra 5,2 % por píxel).

Para que sea verdad: **A** (real) y **B** (margen honesto en la voz). «Le enseña a la red» es
**D**. Lo demás ya está.

Orden del informe propuesto: problema (E0) → por qué la red de alineación no alcanzaba (19/11) →
red de entrada + movimiento (E2, autocalibración) → sistema completo (E3) → incertidumbre →
prueba real (A, E5) → prueba con personas (E) → la geometría entrena a la red (D).

## 6. Guía para A (Bauty, con la ELP)

1. `git pull` de `main`. Tener `outputs/camara_net/e2-v2/mejor.pt` (Drive
   `pesos/camara-net/e2-v2/`).
2. Tratar la ELP como desconocida, girarla despacio 15 s hacia los costados y decir la
   separación (6 cm):

       uv run python -m visionx.app camara-nueva --fuente usb --dispositivo "Camara desconocida" --escala 6 --captura outputs/plug-and-play/elp-alta-1.png --guardar --config configs/local.yaml

   - El nombre **no puede contener «ELP»**: el perfil `elp` se reconoce por ese texto, la carga
     como conocida y salta a «Lista» sin girar (23/11). Sin `--dispositivo` pasa lo mismo.
   - Sin `--config configs/local.yaml` abre la cámara 0, que con el iPhone conectado es el iPhone.
   - El contador del giro corre con el tiempo, no con el movimiento: empezar a girar apenas lo
     pide. Si no, dice «no alcancé a medir bien la lente» y hay que girar otra vez.
   - Al aparecer «Lista», cerrar con `q`: recién ahí guarda el perfil.
3. Anotar el campo que midió (pantalla y `configs/camaras/locales/camara-desconocida.yaml`, campo
   `campo_horizontal_deg` y `extra.sigma_focal`) contra la calibración de tablero de la ELP.
   Repetir 3 veces en lugares distintos.
4. Con ese perfil, correr la app. La **alineación en vivo (C)** se activa sola con perfiles de
   «Cámara nueva»: alinea los ojos al arrancar y vigila el desfase.

       uv run python -m visionx.app ejecutar --fuente usb --camara camara-desconocida --detector yolo --profundidad crestereo --profundidad-precisa crestereo-preciso --voz --config configs/local-cinta.yaml --traza outputs/plug-and-play/voz-s1-eMM.jsonl

   (`local-cinta.yaml` = `local.yaml` + `depth.precisa.espera_s: 3.0`, para que el preciso no
   venza. Sin `--detector yolo` la app usa el detector de prueba y no arranca con `usb`.)

   Cinta con 10–15 objetos entre 0,5 y 4 m (modo preciso), igual que M9. Anotar también qué
   nivel dice la voz: con la **duda total (B)**, una cámara dada de alta no debería decir
   «precisa» si no lo es.

   **Esta medición reemplaza al banco ELP** (decisión del 22/11). En vez de 40 escenas en 5
   sesiones con stickers, es una sola sesión que sirve para tres cosas:
   - el número real del plug and play (A);
   - la duda de la U-Net en la ELP;
   - la prueba de B.

   Para eso, además de anotar, se **graban los pares**. Se reutiliza del protocolo de TECNICO
   («Protocolo de grabación del banco ELP») la planilla, la cinta y el comando de grabación.

   - **Antes:**
     - ELP transmitiendo 40 min (`camera ver`): la disparidad deriva con la temperatura.
     - Cámara nivelada.
     - Una línea de cinta de papel en el piso, bajo el vidrio de las lentes.
   - **Dónde:** dos lugares distintos, con 1–2 escenas cada uno.
   - **Qué objetos:** 10–15 en total, entre 0,5 y 4 m, de clases de la app (botella, taza, silla,
     mochila…). Al menos 2 sobre superficies lisas o con reflejo.
   - **Stickers:** uno chico (~1 cm) y numerado en la cara de cada objeto que mira a la cámara.
     Ahí se mide.
   - **Medir** cada sticker con cinta:
     - la distancia **perpendicular** desde la línea del piso (profundidad axial, no en diagonal);
     - en metros con milímetros, sin sumar los 13 mm;
     - un sticker por lugar se mide tres veces.
   - **Grabar** 10 s con la cámara quieta, por escena:

         uv run python -m visionx.camera grabar recordings/banco-s1-eMM --segundos 10 --cada 4 --config configs/local.yaml --nota "s1 eMM: lugar, luz, qué hay"

     Completar `datasets/banco-elp-plantilla.yaml` y guardarla como
     `recordings/banco-s1-eMM/escena.yaml`, con `sesion: s1`. Sacar una foto del armado con el
     teléfono.
   - **Voz:**
     - Con la app andando con el perfil `camara-desconocida`, apuntar a cada sticker en modo preciso.
       Girar la cámara en el lugar, sin sacarla de la línea.
     - Anotar en la planilla la distancia y el nivel que dijo (`voz_m`, `voz_nivel`).
   - **Después, sin cámara (Bauty / Claude):**
     - `bench marcar` (una vez, con la calibración de tablero) y `bench evaluar` dos veces: con la
       calibración de tablero (la referencia) y con el perfil de «Cámara nueva»
       (`--camara camara-desconocida`). Con el perfil, cada sticker se traslada solo a la imagen que
       rectifica el perfil y el ojo derecho se alinea con el clásico, como en la app. Rangos hasta
       4 m.
     - El factor de b de la U-Net se ajusta en un lugar y se comprueba en el otro.
   - **Sin test real reservado:** las sesiones `s3`–`s5` ya no se graban. Sobre estas escenas no
     se ajusta nada, salvo ese factor de b.
5. **Distancia conocida en la app:** con la app andando, apuntar a algo y decir «calibrá, está a
   N metros»; después alejarse o acercarse un paso y repetirlo con la nueva distancia. La
   primera corrige el corrimiento; la segunda, escala y corrimiento. Se guarda en el perfil.
6. **Probar C:** con la app andando, golpear o torcer un poco la cámara y ver que vuelva a
   alinearse sola. **Hoy no se puede observar** (23/11): `FuenteAlineada` guarda su `historial`
   pero la app no lo muestra en la terminal, la traza ni la pantalla. Además, mover la ELP entera
   no desalinea un ojo del otro. Pendiente (Tomás): escribir sus eventos en la traza y probarla
   con un video desalineado (precinto del 09/11).
7. Todo a la BITACORA con tabla. Si la focal sale muy distinta de la del tablero, sospechar de
   la distorsión (G).

### Segunda sesión con la ELP: lugar 2 + video girando para D (agregado el 23/11)

Una sola sesión para las dos cosas que necesitan la cámara: la cámara queda caliente para las dos.
Correr todo desde la rama `a/T13-intervalo-voz` o desde `main` cuando esté integrada:
`configs/local-cinta.yaml` ahora trae `spatial.b_factor`, que el código anterior no conoce.

**1. Lugar 2 (`banco-s1-e02`), corregido con lo que pasó en el lugar 1 (BITACORA 23/11):**
- Calentamiento: 40 min de `camera ver` con la ELP donde va a grabar.
- Mismos objetos de la app, más 1–2 si hay (una caja con una cara plana grande).
- **Medir cada sticker al milímetro con plomada, sin marcas puestas antes.** Un sticker, 3 veces.
- Repartir: 1 sticker cerca de 0,5 m, 2 entre 1 y 2 m, 3 entre 2 y 3 m, 2 entre 3 y 4 m.
- Ningún sticker pegado al borde de otro objeto en la imagen. Sobre tela oscura, sticker grande.
- Elegir antes los dos objetos para «calibrá» (~1,5 y ~3 m): cerca del centro, cada uno solo en
  su columna de la imagen.
- Grabar como el lugar 1; alta con **otro nombre**, para no pisar el perfil del lugar 1:
  `--dispositivo "Camara desconocida 2"`.
- Voz: la app con `--camara camara-desconocida-2` y `configs/local-cinta.yaml`. Ahora el modo
  preciso suma la duda de la U-Net (factor 0,6 del lugar 1), así que «precisa» o «a unos» depende
  también de la distancia. Primero sin calibrar, después «calibrá» con los dos objetos, después
  los controles.
- Después (Claude, sin cámara): `bench marcar` y `bench evaluar --incertidumbre
  outputs/crestereo_inc/v2-s0/mejor.pt`. La cobertura del intervalo del 90 % comprueba el factor.

**2. Video girando para la parte real de D (5–10 lugares, ~40 s cada uno):**
- No hace falta calentamiento ni cinta: la etiqueta es la focal, que no deriva con la temperatura.
- Ambientes distintos: cuartos, cocina, pasillo, patio o balcón. Mucha textura y buena luz.
- Cámara en la mano a la altura del pecho. Girar **despacio** a los costados (±45°) y arriba y
  abajo (±20°), dar un par de pasos. No apuntar a una pared lisa ni mover rápido (se desenfoca).
  Es lo que tenían los clips `dev-1114-buscar-*`: el movimiento midió los 21 tramos. En los
  de lectura y distancias, con la cámara casi quieta, no midió ninguno.
- Un lugar por grabación:

      uv run python -m visionx.camera grabar recordings/d-real-<lugar> --segundos 40 --cada 4 --config configs/local.yaml --nota "D real: <lugar>, luz"

  `--cada 4` guarda 15 pares/s. `desde-grabacion` toma uno de cada 2: tramos de 60 cuadros en
  ~8 s, 5 por lugar.
- Después (Claude, sin cámara): `camara_net desde-grabacion recordings/d-real-* --calibracion
  configs/calib/elp-2026-11-11-corregida.yaml` y `camara_net etiquetar-real`. La calibración se usa
  solo como control. **Ojo:** en video real la focal pinhole sale +6 % por la lente y con G
  (`lente_por_movimiento`) −0,6 % (BITACORA 23/11, noche): las etiquetas reales tienen que salir
  con G, y `autoetiquetas` todavía usa la pinhole.

## 7. Calendario

| Fecha | Bauty | Tomás |
|---|---|---|
| 22–24/11 | A con la ELP; entrenar la v3 con las etiquetas | B y C; evaluar la v3; ROADMAP al día |
| 25/11 | Video real girando la ELP | Facultad: ELP y RealSense para la expo |
| 26–29/11 | U-Net con cámaras variadas; probar B y C en la ELP; E (con personas) | G; etiquetar el video real; evaluar la v3 real |
| 30/11–4/12 | Ensayo de la expo en la Mac | Figuras; cerrar documentos |
| 4/12 | Congelar | Congelar |
| hasta el 7/12 | Informe y póster (dueño a definir) | |
