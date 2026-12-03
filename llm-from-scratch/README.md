# Build a Large Language Model — Guía paso a paso

![Build an LLM from Scratch — 3 Stages](./images/llm_from_scratch_3_stages.png)

Cuaderno práctico de estudio basado en el libro *Build a Large Language Model (From Scratch)* de **Sebastian Raschka** (Manning). Aquí resumimos la teoría de cada capítulo y describimos los scripts `.py` que vamos construyendo paso a paso.

En cada seccion aprenderemos un concepto fundamental e iremos
implementando la arquitectura de la ilustracion anterior.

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

## Trabajando con datos de texto

En estas secciones vamos a estudiar la primera parte del flujo de preparación de datos de un LLM: Se explica por qué el texto debe convertirse en números y cómo se pasa del texto sin procesar a los identificadores numéricos que alimentarán la capa de *embeddings*.

### CONCEPTO 1: *Understanding word embeddings* (Comprender los *word embeddings*)

Un embedding es una lista de números (un vector) que un modelo de inteligencia artificial crea para representar el significado de un dato —como una palabra, una frase, una imagen o un audio— de forma que dos cosas con significados parecidos queden cerca entre sí en un espacio matemático.

A diferencia de un vector cualquiera (como unas coordenadas GPS), el embedding se aprende a partir de datos para capturar relaciones semánticas y de contexto. Por ejemplo, "cómo cancelar una suscripción" y "darme de baja" no comparten palabras, pero generan vectores cercanos porque significan algo similar.

* **Por qué hacen falta los *embeddings*:** Las redes neuronales profundas —incluidos los LLMs— no pueden procesar texto sin procesar directamente, ya que el texto es categórico e incompatible con las operaciones matemáticas usadas para implementar y entrenar estas redes. Por ello, es necesario representar las palabras como vectores de valores continuos mediante un proceso llamado **embedding**.
* **Modelos específicos por tipo de dato:** Un *embedding* mapea objetos discretos (palabras, imágenes o documentos completos) a puntos dentro de un espacio vectorial continuo. Cada formato de datos (audio, vídeo o texto) requiere su propio modelo de *embedding*; un modelo diseñado para texto no sirve para audio ni vídeo.
* **De Word2Vec a los LLMs:** Aunque existen *embeddings* de frases o documentos (muy usados en *retrieval-augmented generation*), los LLMs tipo GPT generan texto palabra a palabra, esto se denomina *word embeddings*. En enfoques clásicos como **Word2Vec**, una red neuronal aprende *embeddings* prediciendo el contexto de una palabra (o viceversa), logrando que términos con significados similares aparezcan agrupados cerca en el espacio vectorial. Word2Vec es una técnica y herramienta clásica de procesamiento del lenguaje natural (creada por investigadores de Google en 2013) que sirve para transformar palabras en embeddings analizando el contexto en el que aparecen dentro de grandes cantidades de texto. Su idea central es sencilla: dos palabras que suelen aparecer rodeadas de las mismas palabras tienen significados parecidos. Por ejemplo, si "perro" y "gato" aparecen frecuentemente junto a "ladrar/maullar", "mascota", "veterinario" o "comida", Word2Vec les asignará vectores muy cercanos.
* **Dimensionalidad y entrenamiento propio:** Los *word embeddings* pueden tener desde una hasta miles de dimensiones; una mayor dimensionalidad captura relaciones más sutiles a costa de eficiencia computacional. A diferencia de usar *embeddings* preentrenados fijos como Word2Vec, los LLMs suelen generar sus propios *embeddings* en la capa de entrada y **actualizarlos durante el entrenamiento** para optimizarlos específicamente para su tarea y sus datos.

### CONCEPTO 2: *Tokenizing text* (Tokenizar el texto)

* **Qué es tokenizar:** Es el paso previo de preprocesamiento en el que el texto de entrada se divide en unidades individuales llamadas **tokens**, que corresponden a palabras individuales o caracteres especiales (incluidos los signos de puntuación).
* **El conjunto de datos de ejemplo:** Para poder ejecutar los ejemplos en hardware de consumo en un tiempo razonable, el libro utiliza el relato de dominio público *"The Verdict"* de Edith Wharton ([`the-verdict.txt`](./the-verdict.txt)), que cuenta con **20,479 caracteres**.
* **Separación con expresiones regulares:** Para ilustrar el proceso antes de pasar a tokenizadores preconstruidos, se usa la librería `re` de Python (`re.split`) para dividir el texto por espacios en blanco y signos de puntuación como comas, puntos, signos de interrogación, comillas o guiones dobles (`--`).
* **Decisiones clave de diseño:**
  * **Se conservan las mayúsculas:** No se convierte todo a minúsculas porque las mayúsculas ayudan al LLM a distinguir nombres propios de comunes, entender la estructura de las frases y generar texto correctamente capitalizado.
  * **Se eliminan los espacios en blanco:** Se filtran los elementos que son solo espacios (`item.strip()`) para reducir requisitos de memoria y cómputo, aunque en aplicaciones sensibles a la estructura exacta (como código Python con indentación) conviene conservarlos.
* **Resultado:** Al aplicar este esquema a todo el relato *"The Verdict"*, se obtienen **4,690 tokens** (sin espacios en blanco).

### CONCEPTO 3: *Converting tokens into token IDs* (Convertir tokens en *token IDs*)

* **El paso intermedio hacia los *embeddings*:** Antes de convertir los tokens en vectores de *embedding*, es necesario transformar las cadenas de texto (*strings*) en números enteros llamados **token IDs**.
* **Construcción del vocabulario:** Para asignar estos enteros de forma consistente, primero se construye un **vocabulario** tomando todos los tokens únicos del texto de entrenamiento (`set`), ordenándolos alfabéticamente (`sorted`) y asignando a cada token único un número entero consecutivo. En el caso de *"The Verdict"*, este diccionario tiene un tamaño (`vocab_size`) de **1,130 tokens únicos**.
* **La clase `SimpleTokenizerV1` (*Listing 2.3*):** Como el LLM también devuelve números que luego debemos leer como texto, hace falta un **vocabulario inverso** que traduzca de enteros a cadenas. La clase `SimpleTokenizerV1` implementa:
  * `__init__`: almacena el vocabulario original (`self.str_to_int`) y construye el inverso (`self.int_to_str`).
  * `encode`: divide un texto nuevo en tokens y los traduce a su lista de *token IDs*.
  * `decode`: convierte una lista de *token IDs* de vuelta a texto y usa `re.sub` para eliminar los espacios sobrantes antes de los signos de puntuación.
* **Limitación descubierta:** `SimpleTokenizerV1` codifica y decodifica sin problema fragmentos del relato original, pero al probarlo con una frase que contiene palabras ausentes en *"The Verdict"* (como `"Hello, do you like tea?"`), lanza un `KeyError: 'Hello'`. Ese fallo es el motivo por el que en la **Sección 2.4** se introducen los tokens especiales (`<|unk|>` y `<|endoftext|>`) implementados en `SimpleTokenizerV2`.

### CONCEPTO 4: *Adding special context tokens* (Añadir tokens de contexto especiales)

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

### CONCEPTO 5: *Byte pair encoding (BPE)* (tokens no conocidos)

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

***El vocabulario fijo de GPT-2 que usamos con tiktoken, tiene todas las palabras del mundo?***

**No tiene todas las palabras del mundo.** El vocabulario fijo de GPT-2 tiene exactamente **50,257 tokens**[1].

El truco por el que cualquier palabra nueva o inventada acaba teniendo números es que **no recibe un único ID para la palabra entera, sino una secuencia de IDs correspondientes a piezas más pequeñas que sí están en el diccionario**[2][3].

### 1\. ¿Qué hay realmente dentro de esos 50,257 tokens?

En lugar de intentar guardar todas las palabras existentes, el algoritmo **Byte Pair Encoding (BPE)** construye ese diccionario de abajo hacia arriba en dos niveles:

* **La base (los ladrillos mínimos):** Primero mete en el vocabulario **todos los caracteres individuales** (`"a"`, `"b"`, etc.)[4] e incluso **bytes individuales** como último respaldo para caracteres raros, símbolos o emojis[5][6].
* **Las fusiones frecuentes:** Después, analiza grandes cantidades de texto y va **fusionando de forma iterativa** los pares de caracteres o bytes que aparecen juntos con más frecuencia para crear **subpalabras** (por ejemplo, unir `"d"` y `"e"` en `"de"`)[4][7], y luego fusiona subpalabras muy frecuentes en **palabras completas**[4], hasta alcanzar el límite de 50,257 tokens[1][7].

Por eso, en ese vocabulario conviven:

1. **Palabras enteras muy comunes** (que se ganaron su propio ID por aparecer muchísimo).
2. **Subpalabras y prefijos/sufijos** frecuentes[4][8].
3. **Caracteres sueltos y bytes** que garantizan que siempre haya una pieza básica disponible[4][5].

---

### 2\. ¿Cómo consigue un ID una palabra que el modelo nunca ha visto?

Cuando le pasas una palabra que no existe en esos 50,257 tokens (como `"someunknownPlace"` o la cadena inventada `"Akwirw ier"`), `tiktoken` hace lo siguiente[1]:

1. Busca si la palabra completa está en su lista. Como no está, **la va partiendo en los fragmentos conocidos más grandes posibles** (subpalabras)[2].
2. Si algún trozo sigue sin existir, lo parte aún más hasta caer en **caracteres individuales** (o bytes), que **siempre** tienen un ID asignado en el diccionario[2].

Así, la palabra desconocida `"Akwirw ier"` no obtiene un ID nuevo, sino **una lista de 6 IDs que ya existían**: `"Ak"` (`33901`), `"w"` (`86`), `"ir"` (`343`), `"w"` (`86`), `" "` (`220`) e `"ier"` (`959`)[3]. Incluso un emoji que no esté como símbolo único se descompone en varios tokens de bytes (por ejemplo, tres IDs distintos) que luego `decode` vuelve a ensamblar sin problema[6].

---

En resumen: **GPT-2 no conoce todas las palabras del mundo, pero conoce todos los "átomos" (caracteres y bytes) con los que se puede escribir cualquier palabra**, y por eso ninguna palabra se queda sin representación numérica[2].

---

## Práctica paso a paso: scripts en este directorio

En esta sección recorremos cada fichero de código en orden, explicando **por qué se crea**, **qué enseñanza demuestra**, su **salida real** y **cómo interpretarla**.

* Corpus base compartido: [`the-verdict.txt`](./the-verdict.txt) (*Sección 2.2*) — relato de dominio público *"The Verdict"* de Edith Wharton (`20,479` caracteres) elegido por su tamaño manejable para ejecutar experimentos en hardware de consumo.

---

### 1. [`001-tokenizer.py`](./001-tokenizer.py) — *Tokenización básica con expresiones regulares* (*Sección 2.2, Listings 2.1–2.2*)

* **Por qué se crea:** Antes de usar librerías externas, necesitamos ver cómo se parte un texto sin procesar en unidades discretas (*tokens*) usando Python puro (`re.split`).
* **Qué demuestra / enseñanza:**
  * Los signos de puntuación (comas, puntos, guiones dobles `--`) son **tokens propios**, separados de las palabras.
  * Se conservan las mayúsculas (para distinguir nombres propios y estructura) y se filtran los espacios en blanco (`item.strip()`) para ahorrar memoria y cómputo.

**Ejecución y salida:**

```bash
python3 001-tokenizer.py
```

```text
Total number of character: 20479
Total number of tokens: 4690
['I', 'HAD', 'always', 'thought', 'Jack', 'Gisburn', 'rather', 'a', 'cheap', 'genius', '--', 'though', 'a', 'good', 'fellow', 'enough', '--', 'so', 'it', 'was', 'no', 'great', 'surprise', 'to', 'me', 'to', 'hear', 'that', ',', 'in']
```

**Interpretación de la salida:**

* El relato completo pasa de **20,479 caracteres** a **4,690 tokens** sin espacios en blanco.
* En los primeros 30 tokens se comprueba que `--` y `,` aparecen como elementos independientes y que `'I'`, `'HAD'`, `'Jack'`, `'Gisburn'` mantienen su capitalización original.

---

### 2. [`002-tokenizer2.py`](./002-tokenizer2.py) — *Vocabulario bidireccional y control de desconocidos (`SimpleTokenizerV2`)* (*Secciones 2.3–2.4, Listings 2.3–2.4*)

* **Por qué se crea:** Un LLM solo entiende números y también devuelve números, así que necesitamos encapsular en una clase (`SimpleTokenizerV2`) la traducción bidireccional texto ↔ *token IDs* (`encode` y `decode`) evitando el `KeyError` que lanzaba `SimpleTokenizerV1` ante palabras fuera del diccionario.
* **Qué demuestra / enseñanza:**
  * Construye dos diccionarios complementarios: `str_to_int` (para `encode`) e `int_to_str` (para `decode`).
  * Sustituye cualquier palabra ausente del vocabulario por el token especial `<|unk|>` para que el programa no se rompa.
  * Al decodificar, usa `re.sub` para eliminar los espacios artificiales que quedan antes de los signos de puntuación al unir tokens con `" ".join(...)`.

*(Este fichero define la clase reutilizable `SimpleTokenizerV2`; se prueba en el siguiente script.)*

---

### 3. [`002-tokenizer2-test.py`](./002-tokenizer2-test.py) — *Prueba de `<|unk|>` y `<|endoftext|>`* (*Sección 2.4*)

* **Por qué se crea:** Poner a prueba `SimpleTokenizerV2` sobre un caso real que `SimpleTokenizerV1` no podía procesar: unir dos textos independientes con `<|endoftext|>` e incluir palabras que no existen en *"The Verdict"* (`"Hello"` y `"palace"`).
* **Qué demuestra / enseñanza:** Demuestra que el tokenizador ya es robusto frente a errores (`KeyError`), pero hace evidente la **pérdida de información** que provoca colapsar palabras distintas en `<|unk|>`.

**Ejecución y salida:**

```bash
python3 002-tokenizer2-test.py
```

```text
[1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984, 722, 988, 1131, 7]
<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.
```

**Interpretación de la salida:**

##### 1. Primera línea: los *token IDs* (`tokenizer.encode(text)`)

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

* Traduce cada entero de vuelta a texto usando `int_to_str` y elimina los espacios sobrantes antes de la puntuación (`re.sub`), dejando `<|unk|>,`, `tea?` y `<|unk|>.` pegados correctamente.
* Demuestra **dos cosas a la vez**:
  1. **Éxito:** `SimpleTokenizerV2` ya no lanza `KeyError` ante palabras nuevas.
  2. **Limitación:** tanto `"Hello"` como `"palace"` se convierten en `1131` (`<|unk|>`), perdiéndose la palabra original al decodificar — justo el problema que resuelve **Byte Pair Encoding (BPE)** en la Sección 2.5.

---

### 4. [`003-tiktoken.py`](./003-tiktoken.py) — *Tokenización BPE real con `tiktoken` (`gpt2`)* (*Sección 2.5*)

* **Por qué se crea:** Sustituir nuestro tokenizador artesanal por la implementación BPE de producción usada en GPT-2 (`tiktoken`), comprobando en la práctica cómo resuelve las palabras desconocidas sin recurrir a `<|unk|>`.
* **Qué demuestra / enseñanza:**
  * Ya no construimos un diccionario propio desde `the-verdict.txt`: cargamos el vocabulario fijo de `gpt2` (**50,257 tokens**).
  * El parámetro `allowed_special={"<|endoftext|>"}` habilita explícitamente el reconocimiento de tokens especiales de límite de documento.
  * Cualquier palabra inexistente en el diccionario se descompone en **subpalabras conocidas**, permitiendo una reconstrucción exacta al decodificar.

**Ejecución y salida:**

```bash
python3 003-tiktoken.py
```

```text
tiktoken version: 0.14.0
[15496, 11, 466, 345, 588, 8887, 30, 220, 50256, 554, 262, 4252, 18250, 8812, 2114, 286, 617, 34680, 27271, 13]
Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace.
```

**Interpretación de la salida:**

* **`50256`** es el último ID del vocabulario de GPT-2 (`0`–`50256`) y corresponde exactamente al token especial `<|endoftext|>`.
* **`220`** representa el espacio en blanco que precede a `<|endoftext|>` (en BPE los espacios iniciales suelen formar parte de los tokens: por ejemplo, `" do"` = `466`, `" you"` = `345`, `" like"` = `588`).
* **`" someunknownPlace"`** no existe como palabra única en el diccionario, pero BPE la trocea en tres piezas conocidas: **`617`** (`" some"`), **`34680`** (`"unknown"`) y **`27271`** (`"Place"`).
* Al ejecutar `tokenizer.decode(integers)`, la frase se recupera **letra por letra sin pérdida alguna** (`Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace.`), superando la limitación de `<|unk|>` de `SimpleTokenizerV2`.

---