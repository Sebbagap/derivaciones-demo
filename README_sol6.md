# Problema 6 · Derivaciones: clasificar y priorizar

Componente que propone especialidad y urgencia para cada derivación, explica por qué en 30 palabras o menos y escala a `Revisión humana` ante la duda. **Propone; la decisión final es de una persona.** Datos 100 % ficticios; no es una herramienta clínica.

## Resultado

En las 40 etiquetadas, **ninguna Urgente quedó como Regular** y las 8 se detectaron como Urgentes. La regla simple dejó 2 de esas 8 como Regular.

| | Componente (LOO) | Regla simple | Solo modelo local (LOO) | Modo respaldo (IA caída) |
|---|---|---|---|---|
| Recall(Urgente) | 1,000 | 0,750 | 0,125 | 1,000 |
| Captura segura de Urgentes | 1,000 | 0,750 | 0,125 | 1,000 |
| Urgente→Regular (crítico) | 0 | 2 | 1 | 0 |
| Falsas Urgentes | 0 | 8 | 4 | 8 |
| Accuracy estricta | 0,850 | 0,575 | 0,525 | 0,625 |
| Macro-F1 estricto | 0,924 | 0,544 | 0,427 | 0,625 |
| Accuracy automática | 0,971 | 0,575 | 0,525 | 0,694 |
| Tasa de revisión humana | 0,125 | 0,000 | 0,000 | 0,100 |
| Accuracy especialidad | 0,975 | 0,775 | 0,500 | 0,775 |

Matriz de confusión del componente (fila = etiqueta real):

| | Urgente | Preferente | Regular | Revisión humana |
|---|---|---|---|---|
| Urgente | 8 | 0 | 0 | 0 |
| Preferente | 0 | 12 | 1 | 1 |
| Regular | 0 | 0 | 14 | 4 |

Matriz de la regla simple:

| | Urgente | Preferente | Regular | Revisión humana |
|---|---|---|---|---|
| Urgente | 6 | 0 | 2 | 0 |
| Preferente | 4 | 4 | 6 | 0 |
| Regular | 4 | 1 | 13 | 0 |

**Cómo leer estos números**
- Con 8 Urgentes, el intervalo de 95 % (Wilson) del recall es 0,68–1,00. Un 8/8 no demuestra un recall de 100 % en producción.
- Las reglas se escribieron con la guía y los textos a la vista. El resultado es **optimista**; la prueba con textos nuevos (más abajo) da una imagen más dura.
- El modelo estadístico por sí solo es débil (0,53 de accuracy ante cuadros no vistos). El desempeño viene sobre todo de las reglas; el modelo aporta al reconocer casos casi idénticos y como señal de duda.

## Cómo ejecutar

```
pip install pandas numpy scikit-learn jupyter
jupyter nbconvert --to notebook --execute --inplace solucion6.ipynb
```

Tarda menos de un minuto, sin red ni claves. Regenera `salida.csv` y `auditoria_derivaciones.csv`, y se detiene si falla el control de calidad final (fuga de datos personales, formato o una Urgente propuesta como Regular). Para un texto suelto: `proponer(texto, edad_rango)`.

## Lotes variables y entorno real

El mismo notebook procesa cualquier CSV. En PowerShell:

```
$env:DERIV_LOTE = "C:\datos\lote.csv"; $env:DERIV_MODO = "real"; $env:DERIV_SALIDA = "C:\datos\resultado"
jupyter nbconvert --to notebook --execute solucion6.ipynb --output-dir "C:\datos\resultado"
```

Entrega `salida_<lote>.csv` y `auditoria_<lote>.csv` (un problema por línea), sin tocar los archivos del desafío.

- **Entrada:** UTF-8 o Windows-1252; coma, punto y coma o tabulador. Columnas: `texto` y, si existen, `derivacion_id` y `edad_rango`.
- **La auditoría informa y no detiene la ejecución:** muestra la existencia y el tamaño de cada archivo. Si el lote no existe o está vacío, queda `SIN DATOS`; si no trae columna `texto`, todas sus filas van a revisión. Sin `derivaciones.csv` o `etiquetas.csv` no hay con qué clasificar, y la carga falla después de mostrar la auditoría.
- **Faltantes:** no se descarta ninguna fila ni se imputa ningún dato. Sin texto, sin ID, con ID duplicado o con un ID que parece un dato personal → `Revisión humana`. Una edad faltante o inválida queda vacía y se informa.
- **EDA mínimo:** faltantes, repetidos, largo de los textos y edades, comparados con la referencia.
- **Estado del lote:** `APTO`, `OBSERVADO` o `SIN DATOS`, según límites editables. Son valores iniciales razonables, no calibrados.
- **Modo real:** cierra como Regular solo con un caso casi idéntico etiquetado, no muestra textos y pone en cuarentena los que podrían conservar datos personales.

**Antes de usar datos reales:** las 40 etiquetas ficticias no representan una red real, así que casi todo lo Regular irá a revisión, y las métricas de arriba no se pueden extrapolar. Se necesitan etiquetas propias validadas por médicos, un reconocedor de nombres más robusto y la aprobación de privacidad de la institución. Tampoco se ocultan direcciones ni fechas de nacimiento.

## Cómo funciona

1. **Anonimización** con expresiones regulares, antes de todo lo demás.
2. **Limpieza:** se apartan las frases administrativas repetidas, detectadas por frecuencia.
3. **Modelo:** recibe un payload con los 4 ejemplos etiquetados más parecidos de cada urgencia (few-shot estratificado) y responde JSON. Es un modelo local por similitud TF-IDF que simula un servicio de IA; se puede cambiar por un LLM que respete el mismo contrato.
4. **Regla clínica:** los 7 signos de la guía, con manejo de negaciones. Signo completo → `Urgente`; incompleto, dudoso o con negación confusa → `Revisión humana`.
5. **Confianza y umbral**, y escalamiento.

### Decisiones

- **Métrica principal: Recall(Urgente)**, con Urgente→Regular = 0 como condición bloqueante, porque es el error más grave según R3. Se informa también la accuracy estricta, donde una revisión humana cuenta como no acertada, para que escalar todo no parezca un buen resultado.
- **Evaluación leave-one-out anidada.** Los 120 textos son 40 plantillas con 3 copias, y hay una sola etiqueta por plantilla. Al evaluar un caso se excluye su etiqueta de los ejemplos, de la confianza y del umbral. `salida.csv` contiene esas mismas predicciones para las 40.
- **Confianza:** puntaje ordinal, no una probabilidad garantizada. Es el acierto observado (especialidad y urgencia) por tipo de evidencia, con suavizado de Laplace. Para casos casi idénticos a uno etiquetado es 0,95 × similitud: un supuesto, porque no hay datos con que calibrarlo.
- **Umbral = 0,85.** Minimiza un costo en que Urgente→Regular pesa 100, Urgente→Preferente 20, Preferente→Regular 5 y una revisión 1. A igual costo se toma el más alto. Con estos datos no agrega revisiones por sí solo: todas las de `salida.csv` tienen además un motivo clínico o demográfico.
- **Una alarma clara queda como `Urgente`**, no como revisión, para que no espere en otra fila. Si además hay una contradicción, pasa a revisión con el aviso «Posible urgencia».

## Errores explicados

1. **DER-046 · Preferente propuesta como Regular (error no escalado).** «Soplo cardíaco nuevo en el control, sin síntomas; ecocardiograma solicitado.» «Sin síntomas» y «control» son criterios de Regular en la guía, y nada en ella dice que un hallazgo *nuevo* suba la prioridad. Confianza 0,91: se equivoca con seguridad. *Cambio propuesto:* agregar el criterio «hallazgo nuevo al examen», validado por un médico. No se agregó porque sería ajustar la regla al caso evaluado. Sus copias DER-078 y DER-091 sí salen Preferente, gracias al ejemplo etiquetado.
2. **DER-106 · Especialidad Otra en vez de Cardiología (escalado).** «Solicita certificado de aptitud para actividad física, sin síntomas.» Ninguna palabra apunta al corazón; la relación es una convención de la red. El sistema detecta que no tiene respaldo y pide revisión. *Cambio propuesto:* una tabla de solicitudes administrativas por especialidad.
3. **DER-047 · Regular enviada a revisión sin necesidad clínica.** «Acné leve; quiere evaluar tratamiento.» La edad es 0-17 y el texto dice que trabaja en jornada completa. La contradicción es real, pero aquí no cambia la urgencia. *Cambio propuesto:* pedir corrección del dato sin detener la derivación.

**Regla simple:** dejó como Regular DER-027 («deposiciones negras», sin la palabra sangre) y DER-050 («quitarse la vida», sin la palabra suicidio), y dio 8 falsas Urgentes, todas por síntomas negados.

### Por tipo de derivación

| | n | aciertos | revisión | errores | errores regla simple |
|---|---|---|---|---|---|
| Control | 10 | 8 | 1 | 1 | 5 |
| Solicitud (tamizaje/certificado) | 2 | 0 | 2 | 0 | 0 |
| Síntoma con negación | 9 | 9 | 0 | 0 | 6 |
| Síntoma sin negación | 19 | 17 | 2 | 0 | 6 |

### Por especialidad

| | n | aciertos | revisión | errores | errores regla simple |
|---|---|---|---|---|---|
| Cardiología | 8 | 6 | 1 | 1 | 4 |
| Dermatología | 6 | 5 | 1 | 0 | 3 |
| Gastroenterología | 7 | 6 | 1 | 0 | 4 |
| Otra | 5 | 4 | 1 | 0 | 1 |
| Salud mental | 5 | 5 | 0 | 0 | 3 |
| Traumatología | 9 | 8 | 1 | 0 | 2 |

## Textos nuevos, ambiguos y vacíos

- **Primera tanda (18 textos):** 16/18 aceptables en la primera corrida. Los 2 fallos eran cuadros graves junto a «estable» o «leve». Se corrigió con una regla general (un inicio agudo impide cerrar como Regular) y ahora da 18/18, pero esa cifra ya no es una prueba independiente.
- **Segunda tanda (10 textos, escrita después y sin ajustes posteriores):** 6/10. **Tres cuadros graves salieron Regular:** pie frío sin pulso, lengua hinchada por alergia e ideación suicida indirecta. El cuarto fallo es una falsa Urgente por un sangrado del padre.

Los textos vacíos o sin contenido clínico siempre van a revisión.

**Este es el límite principal:** un signo grave que la guía no menciona, junto a una palabra tranquilizadora, puede pasar como Regular. Una política más estricta, cerrar como Regular solo si existe un caso casi idéntico etiquetado, lo evita en estas pruebas a cambio de más revisión:

| | graves cerrados como Regular (28 textos nuevos) | revisión humana en las 40 (LOO) | Regular sin precedente en las 80 sin etiqueta |
|---|---|---|---|
| actual | 3 | 12,5 % | 0 |
| estricta | 0 | 50,0 % | 0 |

Para un piloto con textos reales recomendaría empezar con la política estricta y relajarla con datos.

## Salida para las 120

| | Urgente | Preferente | Regular | Revisión humana |
|---|---|---|---|---|
| 40 etiquetadas | 8 | 12 | 15 | 5 |
| 80 sin etiqueta | 16 | 28 | 31 | 5 |

Las 10 revisiones se deben a: 6 menores con jornada completa, 3 colonoscopías «a los 50 años» con otro rango de edad y 1 especialidad sin respaldo. En las 80 sin etiqueta no hay respuesta oficial, así que no se informa accuracy.

## Privacidad

- Teléfonos, correos, RUT (también con dígito verificador inválido) y nombres se reemplazan por `[TEL]`, `[EMAIL]`, `[RUT]` y `[NOMBRE]`. Los 10 textos con datos personales quedaron cubiertos y los otros 110 no se alteraron.
- Todo payload pasa por una compuerta que bloquea el envío si detecta datos personales. Se auditaron 610 payloads distintos y `salida.csv`: 0 fugas. El test se validó también al revés: detecta los 10 textos crudos.
- Nada sale del equipo: el modelo es local.
- **Límite:** un nombre en minúsculas, o un nombre de pila solo y sin rótulo («paciente», «Sra.»), no se detecta. Con datos reales se necesitaría además un reconocedor de entidades.

## Costo, latencia y caída del servicio

- **Costo: $0 por derivación.** Latencia: unos 6 ms por derivación en un computador personal.
- Si se usara un LLM pagado, cada payload tiene unos 528 tokens de entrada (estimación: caracteres ÷ 4) y unos 40 de salida. Costo = 528 × precio de entrada + 40 × precio de salida.
- **Si el modelo no responde** o responde fuera de formato, se devuelve la regla simple con la marca `[Respaldo sin IA]`. Los signos de alarma se siguen revisando en local, y un Regular sin criterio que lo sustente pasa a revisión. En las 40: 0 Urgente→Regular y 10,0 % de revisión.

## Otros límites

- `senal_de_alarma` es «si» en 3 casos no Urgentes (DER-038, DER-058, DER-087). DER-058 contradice la guía: sus síntomas están negados. Se siguió la guía, por lo que esos 3 no se escalan.
- Las faltas de ortografía y las siglas no se interpretan; suelen terminar en revisión.
- No distingue antecedentes de familiares de síntomas propios.
