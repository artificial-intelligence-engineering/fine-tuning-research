# Build a Large Language Model (From Scratch) — Guía paso a paso

![Build an LLM from Scratch — 3 Stages](./images/llm_from_scratch_3_stages.png)

Cuaderno práctico de estudio basado en el libro *Build a Large Language Model (From Scratch)* de **Sebastian Raschka** (Manning). Aquí resumimos la teoría de cada capítulo y describimos los scripts `.py` que vamos construyendo paso a paso.

---

## Hoja de ruta del estudio (Figura 1.9 / Figura 7.21)

<table>
  <thead>
    <tr>
      <th>Etapa (<em>Stage</em>)</th>
      <th>Bloque</th>
      <th>Capítulo del libro</th>
      <th>Qué construimos</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong>STAGE 1: Building an LLM</strong><br><em>(Construcción del modelo)</em></td>
      <td><strong>1)</strong> Data preparation &amp; sampling</td>
      <td><strong>Capítulo 2</strong><br><em>Working with text data</em></td>
      <td><em>Pipeline</em> completo de preparación de texto, tokenización y muestreo por ventana deslizante.</td>
    </tr>
    <tr>
      <td><strong>2)</strong> Attention mechanism</td>
      <td><strong>Capítulo 3</strong><br><em>Coding attention mechanisms</em></td>
      <td>Mecanismos de auto-atención, atención causal y atención multicabezal desde cero.</td>
    </tr>
    <tr>
      <td><strong>3)</strong> LLM architecture</td>
      <td><strong>Capítulo 4</strong><br><em>Implementing a GPT model from scratch to generate text</em></td>
      <td>Bloques Transformer, normalizaciones y conexiones residuales para la arquitectura completa tipo GPT.</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>STAGE 2: Foundation model</strong><br><em>(Preentrenamiento)</em></td>
      <td><strong>4)</strong> Pretraining</td>
      <td rowspan="4"><strong>Capítulo 5</strong><br><em>Pretraining on unlabeled data</em></td>
      <td>Preentrenamiento base sobre datos sin etiquetar con un dataset pequeño didáctico.</td>
    </tr>
    <tr>
      <td><strong>5)</strong> Training loop</td>
      <td>Implementación paso a paso del bucle de entrenamiento y actualización de pesos.</td>
    </tr>
    <tr>
      <td><strong>6)</strong> Model evaluation</td>
      <td>Métricas de evaluación y seguimiento de la pérdida durante el entrenamiento.</td>
    </tr>
    <tr>
      <td><strong>7)</strong> Load pretrained weights</td>
      <td>Carga de pesos preentrenados reales (OpenAI) para evitar un coste computacional millonario.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>STAGE 3: Fine-tuning</strong><br><em>(Especialización del modelo)</em></td>
      <td><strong>8)</strong> Fine-tuning → Classifier<br><em>(Dataset with class labels)</em></td>
      <td><strong>Capítulo 6</strong><br><em>Fine-tuning for classification</em></td>
      <td>Ajuste del modelo base con datos etiquetados para convertirlo en un clasificador de texto (detector de <em>spam</em>).</td>
    </tr>
    <tr>
      <td><strong>9)</strong> Fine-tuning → Personal assistant<br><em>(Instruction dataset)</em></td>
      <td><strong>Capítulo 7</strong><br><em>Fine-tuning to follow instructions</em></td>
      <td>Ajuste con pares instrucción-respuesta para actuar como asistente conversacional, cerrando el ciclo de la Figura 1.9.</td>
    </tr>
  </tbody>
</table>

---

## Capítulo 2: Trabajando con datos de texto

Las secciones **2.1**, **2.2** y **2.3** del libro forman la primera parte del flujo de preparación de datos de un LLM: explican por qué el texto debe convertirse en números y cómo se pasa del texto sin procesar a los identificadores numéricos que alimentarán la capa de *embeddings*.

### *Understanding word embeddings* (Comprender los *word embeddings*)

* **Por qué hacen falta los *embeddings*:** Las redes neuronales profundas —incluidos los LLMs— no pueden procesar texto sin procesar directamente, ya que el texto es categórico e incompatible con las operaciones matemáticas usadas para implementar y entrenar estas redes. Por ello, es necesario representar las palabras como vectores de valores continuos mediante un proceso llamado **embedding**.
* **Modelos específicos por tipo de dato:** Un *embedding* mapea objetos discretos (palabras, imágenes o documentos completos) a puntos dentro de un espacio vectorial continuo. Cada formato de datos (audio, vídeo o texto) requiere su propio modelo de *embedding*; un modelo diseñado para texto no sirve para audio ni vídeo.
* **De Word2Vec a los LLMs:** Aunque existen *embeddings* de frases o documentos (muy usados en *retrieval-augmented generation*), los LLMs tipo GPT generan texto palabra a palabra, por lo que el libro se centra en *word embeddings*. En enfoques clásicos como **Word2Vec**, una red neuronal aprende *embeddings* prediciendo el contexto de una palabra (o viceversa), logrando que términos con significados similares aparezcan agrupados cerca en el espacio vectorial.
* **Dimensionalidad y entrenamiento propio:** Los *word embeddings* pueden tener desde una hasta miles de dimensiones; una mayor dimensionalidad captura relaciones más sutiles a costa de eficiencia computacional. A diferencia de usar *embeddings* preentrenados fijos como Word2Vec, los LLMs suelen generar sus propios *embeddings* en la capa de entrada y **actualizarlos durante el entrenamiento** para optimizarlos específicamente para su tarea y sus datos.

### *Tokenizing text* (Tokenizar el texto)

* **Qué es tokenizar:** Es el paso previo de preprocesamiento en el que el texto de entrada se divide en unidades individuales llamadas **tokens**, que corresponden a palabras individuales o caracteres especiales (incluidos los signos de puntuación).
* **El conjunto de datos de ejemplo:** Para poder ejecutar los ejemplos en hardware de consumo en un tiempo razonable, el libro utiliza el relato de dominio público *"The Verdict"* de Edith Wharton ([`the-verdict.txt`](./the-verdict.txt)), que cuenta con **20,479 caracteres**.
* **Separación con expresiones regulares:** Para ilustrar el proceso antes de pasar a tokenizadores preconstruidos, se usa la librería `re` de Python (`re.split`) para dividir el texto por espacios en blanco y signos de puntuación como comas, puntos, signos de interrogación, comillas o guiones dobles (`--`).
* **Decisiones clave de diseño:**
  * **Se conservan las mayúsculas:** No se convierte todo a minúsculas porque las mayúsculas ayudan al LLM a distinguir nombres propios de comunes, entender la estructura de las frases y generar texto correctamente capitalizado.
  * **Se eliminan los espacios en blanco:** Se filtran los elementos que son solo espacios (`item.strip()`) para reducir requisitos de memoria y cómputo, aunque en aplicaciones sensibles a la estructura exacta (como código Python con indentación) conviene conservarlos.
* **Resultado:** Al aplicar este esquema a todo el relato *"The Verdict"*, se obtienen **4,690 tokens** (sin espacios en blanco).

### *Converting tokens into token IDs* (Convertir tokens en *token IDs*)

* **El paso intermedio hacia los *embeddings*:** Antes de convertir los tokens en vectores de *embedding*, es necesario transformar las cadenas de texto (*strings*) en números enteros llamados **token IDs**.
* **Construcción del vocabulario:** Para asignar estos enteros de forma consistente, primero se construye un **vocabulario** tomando todos los tokens únicos del texto de entrenamiento (`set`), ordenándolos alfabéticamente (`sorted`) y asignando a cada token único un número entero consecutivo. En el caso de *"The Verdict"*, este diccionario tiene un tamaño (`vocab_size`) de **1,130 tokens únicos**.
* **La clase `SimpleTokenizerV1` (*Listing 2.3*):** Como el LLM también devuelve números que luego debemos leer como texto, hace falta un **vocabulario inverso** que traduzca de enteros a cadenas. La clase `SimpleTokenizerV1` implementa:
  * `__init__`: almacena el vocabulario original (`self.str_to_int`) y construye el inverso (`self.int_to_str`).
  * `encode`: divide un texto nuevo en tokens y los traduce a su lista de *token IDs*.
  * `decode`: convierte una lista de *token IDs* de vuelta a texto y usa `re.sub` para eliminar los espacios sobrantes antes de los signos de puntuación.
* **Limitación descubierta:** `SimpleTokenizerV1` codifica y decodifica sin problema fragmentos del relato original, pero al probarlo con una frase que contiene palabras ausentes en *"The Verdict"* (como `"Hello, do you like tea?"`), lanza un `KeyError: 'Hello'`. Ese fallo es el motivo por el que en la **Sección 2.4** se introducen los tokens especiales (`<|unk|>` y `<|endoftext|>`) implementados en `SimpleTokenizerV2`.

### *Adding special context tokens* (Añadir tokens de contexto especiales)

En esta sección se resuelve el fallo que provocaba `SimpleTokenizerV1` con palabras desconocidas y se explica cómo los tokens especiales ayudan al modelo a interpretar la estructura y los límites del texto.

#### 1. Los dos tokens especiales de `SimpleTokenizerV2` (*Listing 2.4*)

Para mejorar la comprensión del contexto y evitar errores con palabras nuevas, el vocabulario se amplía con dos marcadores clave:

* **`<|unk|>` (*unknown*):** Se utiliza para representar palabras nuevas o desconocidas que no formaban parte del conjunto de entrenamiento (y, por tanto, no existen en el vocabulario). En `SimpleTokenizerV2`, cualquier palabra ausente se sustituye por este token durante la codificación, razón por la cual palabras como `"Hello"` o `"palace"` (que no aparecen en *"The Verdict"*) se traducen al ID `1131` (`<|unk|>`).
* **`<|endoftext|>`:** Sirve como marcador de límite para separar fuentes de texto independientes y no relacionadas entre sí. Al entrenar LLMs tipo GPT con múltiples documentos o libros concatenados, insertar `<|endoftext|>` antes de cada nuevo documento indica al modelo que, aunque los textos estén unidos en la secuencia de entrenamiento, pertenecen a contextos distintos.

#### 2. Otros tokens especiales habituales en LLMs

Además de `<|unk|>` y `<|endoftext|>`, la sección detalla otros tres tokens especiales frecuentes en la investigación y en distintas arquitecturas de LLMs:

* **`[BOS]` (*beginning of sequence*):** Marca el inicio de un texto para señalarle al modelo exactamente dónde comienza el contenido.
* **`[EOS]` (*end of sequence*):** Se coloca al final de un texto y resulta especialmente útil al concatenar múltiples textos independientes (por ejemplo, distintos artículos de Wikipedia o libros) para indicar dónde termina uno y empieza el siguiente.
* **`[PAD]` (*padding*):** Cuando se entrena en lotes (*batches*) con un tamaño mayor a uno, los textos del lote suelen tener longitudes distintas; este token rellena los textos más cortos hasta igualar la longitud del texto más largo del lote.

#### 3. El caso particular de los modelos GPT

Raschka cierra la sección con una aclaración importante sobre cómo funcionan los modelos GPT reales en comparación con este esquema general:

* **Solo usan `<|endoftext|>`:** El tokenizador de los modelos GPT no necesita `[BOS]`, `[EOS]` ni `[PAD]`, sino que simplifica todo usando únicamente `<|endoftext|>`. Este token cumple un papel equivalente a `[EOS]` y también se emplea como relleno (*padding*), ya que al entrenar por lotes se aplica una máscara para que el modelo no preste atención a los tokens de relleno (haciendo irrelevante qué token específico se use para rellenar).
* **No usan `<|unk|>`:** Los modelos GPT tampoco utilizan un token `<|unk|>` para palabras fuera del vocabulario. En su lugar, recurren al algoritmo **Byte Pair Encoding (BPE)** (Sección 2.5), que descompone cualquier palabra desconocida en subpalabras o caracteres individuales.

### *Byte pair encoding (BPE)* (tokens no conocidos)

#### Estamos en el punto en que el tokenizador que ya no falla, pero pierde información

Al principio construimos un tokenizador sencillo (`SimpleTokenizerV1`), pero tenía un problema grave: si le pasábamos una palabra que no estaba en su diccionario (como `"Hello"`), el programa lanzaba un error y se detenía (`KeyError`).

Para que no se rompa, creamos **`SimpleTokenizerV2`** añadiendo el token especial **`<|unk|>`** (*unknown*). Ahora el tokenizador **no falla** cuando ve palabras nuevas como `"Hello"` o `"palace"`, pero las sustituye por el mismo comodín (`<|unk|>`, con el ID `1131`).

**¿Cuál es el problema?** Que al hacer eso **perdemos el significado original**. Si luego decodificamos la frase, obtenemos:

> `<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.`

El modelo sabe que ahí había palabras desconocidas, pero no tiene ni idea de si eran `"Hello"` y `"palace"` o cualquier otra cosa.

#### ¿Cómo arreglamos eso? Entra *Byte Pair Encoding (BPE)*

Los modelos como **GPT-2, GPT-3 y el ChatGPT original** no usan `<|unk|>`. En su lugar utilizan **BPE**, que implementamos mediante la librería **`tiktoken`** (cargando el vocabulario de `gpt2`, que tiene **50,257 tokens** en total). Usamos una librería ya creada porque implementar desde cero el algoritmo BPE completo es complejo.

La librería **`tiktoken`** es de código abierto y pertenece a OpenAI ([`github.com/openai/tiktoken`](https://github.com/openai/tiktoken)). Se utiliza como una implementación rápida del tokenizador **Byte Pair Encoding (BPE)** para modelos de OpenAI (como GPT-2, GPT-3 y el modelo original de ChatGPT).

##### ¿Cómo funciona `tiktoken` en la práctica?

1. **Motor en Rust con interfaz en Python:** Aunque se instala y se usa desde Python (`pip install tiktoken`), el algoritmo BPE está implementado por debajo en **Rust**, lo que la hace muy eficiente y rápida.
2. **Carga de un vocabulario predefinido:** En lugar de construir un diccionario desde cero con tu texto, cargas una codificación ya entrenada —por ejemplo, `tiktoken.get_encoding("gpt2")`—. En el caso de GPT-2, ese vocabulario fijo contiene **50,257 tokens**, donde el token especial `<|endoftext|>` ocupa el último ID (`50256`).
3. **Conversión directa en dos métodos (`encode` y `decode`):**
   * **`encode`:** Toma una cadena de texto y realiza la tokenización y la conversión a números (*token IDs*) en un solo paso. Si el texto incluye tokens especiales como `<|endoftext|>`, se habilitan con el parámetro `allowed_special={"<|endoftext|>"}`.
   * **`decode`:** Toma la lista de *token IDs* y reconstruye el texto original.
4. **Manejo de palabras desconocidas mediante BPE:** Como su vocabulario se construyó partiendo de caracteres individuales y fusionando iterativamente las combinaciones más frecuentes en subpalabras y palabras, cuando `tiktoken` encuentra una palabra que no conoce entera, **la descompone en subpalabras más pequeñas o en caracteres individuales** que sí están en su vocabulario. Así evita usar `<|unk|>` y puede reconstruir exactamente cualquier texto al decodificar.

Además de usarse para entrenar o ejecutar modelos tipo GPT, en aplicaciones prácticas también se emplea para **contar con exactitud cuántos tokens tiene un texto** o para **dividir documentos largos en fragmentos (*chunks*)** por número de tokens.

Para entender cómo lo arregla por dentro, conviene separar **cómo se construye su diccionario** de **cómo lo usa después**:

##### A. Cómo se construye el vocabulario BPE (una sola vez)

1. **Empieza por lo más básico:** BPE mete en su diccionario todos los **caracteres individuales** (`"a"`, `"b"`, etc.).
2. **Va pegando piezas frecuentes:** De forma iterativa, busca los pares de caracteres que aparecen juntos muy a menudo y los fusiona en **subpalabras** (por ejemplo, `"d"` y `"e"` se unen en `"de"`, muy común en inglés), y luego fusiona subpalabras frecuentes en palabras completas.

##### B. Qué hace cuando llega una palabra nueva

Cuando BPE se encuentra con una palabra que nunca ha visto (como `"someunknownPlace"` o la cadena inventada `"Akwirw ier"`), **no la reemplaza por `<|unk|>` ni crea un ID nuevo**:

* **La trocea en piezas conocidas:** Como su vocabulario ya tiene subpalabras y todos los caracteres individuales de respaldo, descompone la palabra desconocida en **subpalabras más pequeñas o en letras sueltas que ya tienen su ID en el diccionario**.
* **Ejemplo práctico (`"Akwirw ier"`):** En lugar de poner `<|unk|>`, BPE parte esa expresión en seis piezas que sí conoce: `"Ak"` (`33901`), `"w"` (`86`), `"ir"` (`343`), `"w"` (`86`), `" "` (`220`) e `"ier"` (`959`).
* **Resultado:** Cuando decodificamos esa lista de números, recuperamos exactamente `"Akwirw ier"` sin perder ni una sola letra.

---

## Práctica paso a paso: scripts en este directorio

| Paso | Fichero | Referencia del libro | Qué hace y cómo ejecutarlo |
| :---: | :--- | :--- | :--- |
| 0 | [`the-verdict.txt`](./the-verdict.txt) | Sección 2.2 | Texto completo del relato *"The Verdict"* (`20,479` caracteres) usado como corpus base. |
| 1 | [`001-tokenizer.py`](./001-tokenizer.py) | Sección 2.2 (*Listing 2.1–2.2*) | Lee `the-verdict.txt`, aplica `re.split` para separar palabras y puntuación, filtra espacios y muestra el conteo (`4,690` tokens) y los primeros 30 tokens (`python3 001-tokenizer.py`). |
| 2 | [`002-tokenizer2.py`](./002-tokenizer2.py) | Secciones 2.3–2.4 (*Listing 2.3–2.4*) | Define la clase `SimpleTokenizerV2` con `encode` y `decode`, reemplazando cualquier token fuera del vocabulario por <code>&lt;&#124;unk&#124;&gt;</code> para evitar `KeyError`. |
| 3 | [`002-tokenizer2-test.py`](./002-tokenizer2-test.py) | Sección 2.4 | Construye el vocabulario desde `the-verdict.txt` añadiendo <code>&lt;&#124;endoftext&#124;&gt;</code> y <code>&lt;&#124;unk&#124;&gt;</code>, une dos frases con <code>&lt;&#124;endoftext&#124;&gt;</code> y ejecuta `encode` + `decode` (`python3 002-tokenizer2-test.py`). |
| 4 | [`003-tiktoken.py`](./003-tiktoken.py) | Sección 2.5 | Carga el tokenizador BPE `gpt2` de `tiktoken` (`50,257` tokens), codifica texto con palabras desconocidas (`someunknownPlace`) y <code>&lt;&#124;endoftext&#124;&gt;</code> (`50256`) y lo decodifica íntegro (`python3 003-tiktoken.py`). |

### Ejemplo de ejecución rápida

```bash
python3 001-tokenizer.py
python3 002-tokenizer2-test.py
python3 003-tiktoken.py
```

Salida esperada de `003-tiktoken.py`:

```text
tiktoken version: 0.14.0
[15496, 11, 466, 345, 588, 8887, 30, 220, 50256, 554, 262, 4252, 18250, 8812, 2114, 286, 617, 34680, 27271, 13]
Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace.
```

Salida esperada de `002-tokenizer2-test.py`:

```text
[1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984, 722, 988, 1131, 7]
<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.
```

#### Interpretación de la salida

Esta salida muestra el ciclo completo de **codificación** (`encode`) y **decodificación** (`decode`) de `002-tokenizer2-test.py`:

##### 1. Primera línea: los *token IDs* (`tokenizer.encode(text)`)

```text
[1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984, 722, 988, 1131, 7]
```

El vocabulario base de *"The Verdict"* tiene **1,130 tokens únicos** (IDs `0` a `1129`, ordenados alfabéticamente — por eso los signos de puntuación tienen IDs muy bajos) y al final se añadieron los dos tokens especiales:

* **`1130`** → `<|endoftext|>`
* **`1131`** → `<|unk|>`

Token a token, la frase `"Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace."` se traduce así:

| Token | ID | Por qué tiene ese ID |
| :--- | :---: | :--- |
| `Hello` | `1131` | No aparece en *"The Verdict"* → sustituido por <code>&lt;&#124;unk&#124;&gt;</code> |
| `,` `do` `you` `like` `tea` `?` | `5, 355, 1126, 628, 975, 10` | Existen en el vocabulario base |
| <code>&lt;&#124;endoftext&#124;&gt;</code> | `1130` | Marcador de separación entre `text1` y `text2` |
| `In` `the` `sunlit` `terraces` `of` `the` | `55, 988, 956, 984, 722, 988` | Existen en el vocabulario base (nota cómo `the` repite `988`) |
| `palace` | `1131` | No aparece en *"The Verdict"* → sustituido por <code>&lt;&#124;unk&#124;&gt;</code> |
| `.` | `7` | Signo de puntuación del vocabulario base |

##### 2. Segunda línea: el texto reconstruido (`tokenizer.decode(...)`)

```text
<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.
```

* Traduce cada entero de vuelta a texto usando `int_to_str` y elimina los espacios sobrantes antes de la puntuación (`re.sub`), dejando `<|unk|>,`, `tea?` y `<|unk|>.` pegados correctamente.
* Demuestra **dos cosas a la vez**:
  1. **Éxito:** `SimpleTokenizerV2` ya no lanza `KeyError` ante palabras nuevas.
  2. **Limitación:** tanto `"Hello"` como `"palace"` se convierten en `1131` (`<|unk|>`), perdiéndose la palabra original al decodificar — justo el problema que resuelve **Byte Pair Encoding (BPE)** en la Sección 2.5.

---

## Referencias

* **Libro:** Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning Publications — Capítulo 2 (*Working with Text Data*):
  * Sección 2.1: *Understanding word embeddings*
  * Sección 2.2: *Tokenizing text* (corpus `the-verdict.txt`)
  * Sección 2.3: *Converting tokens into token IDs* (*Listing 2.3*, `SimpleTokenizerV1`)
  * Sección 2.4: *Adding special context tokens* (*Listing 2.4*, `SimpleTokenizerV2`, `<|unk|>`, `<|endoftext|>`)
  * Sección 2.5: *Byte pair encoding* (BPE con `tiktoken`, vocabulario `gpt2` de 50,257 tokens)
