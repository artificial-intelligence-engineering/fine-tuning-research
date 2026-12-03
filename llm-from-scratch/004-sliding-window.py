from pathlib import Path
import tiktoken

# Carga el tokenizador BPE preentrenado de GPT-2 (50,257 tokens)
tokenizer = tiktoken.get_encoding("gpt2")

# Lee el relato completo "The Verdict" y lo codifica con BPE
verdict_path = Path(__file__).parent / "the-verdict.txt"
with verdict_path.open("r", encoding="utf-8") as f:
    raw_text = f.read()

enc_text = tokenizer.encode(raw_text)
print("Total BPE tokens:", len(enc_text))

# Descarta los primeros 50 tokens para trabajar sobre un pasaje más ilustrativo
enc_sample = enc_text[50:]

# Construye un ejemplo de pares input-target con ventana de contexto de tamaño 4
# (y es x desplazado +1 posición a la derecha)
context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1:context_size + 1]
print(f"x: {x}")
print(f"y:      {y}")

print("\n--- Pares input -> target (token IDs) ---")
for i in range(1, context_size + 1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(context, "---->", desired)

print("\n--- Pares input -> target (texto decodificado) ---")
for i in range(1, context_size + 1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))
