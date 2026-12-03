from importlib.metadata import version
import tiktoken

# Comprueba la versión instalada de tiktoken (tokenizador BPE de OpenAI)
print("tiktoken version:", version("tiktoken"))

# Carga el vocabulario preentrenado de GPT-2 (50,257 tokens; <|endoftext|> = 50256)
tokenizer = tiktoken.get_encoding("gpt2")

# Texto de prueba con palabras fuera de "The Verdict" ("Hello", "someunknownPlace")
# y el token especial <|endoftext|> para separar dos fragmentos independientes
text = (
    "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
    " of someunknownPlace."
)

# Codifica el texto a token IDs en un solo paso, habilitando <|endoftext|>
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)

# Decodifica los token IDs de vuelta al texto original sin perder información
# (BPE trocea "someunknownPlace" en subpalabras conocidas en vez de usar <|unk|>)
strings = tokenizer.decode(integers)
print(strings)
