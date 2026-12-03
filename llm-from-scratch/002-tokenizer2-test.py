import importlib.util
import re
from pathlib import Path

# Load SimpleTokenizerV2 from 002-tokenizer2.py
base_dir = Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    "tokenizer_v2", base_dir / "002-tokenizer2.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SimpleTokenizerV2 = module.SimpleTokenizerV2

# Build vocabulary from the-verdict.txt + special tokens
with (base_dir / "the-verdict.txt").open("r", encoding="utf-8") as f:
    raw_text = f.read()

preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
all_tokens = sorted(set(preprocessed))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token: integer for integer, token in enumerate(all_tokens)}

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))

tokenizer = SimpleTokenizerV2(vocab)
print(tokenizer.encode(text))
# Salida: [1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984, 722, 988, 1131, 7]
print(tokenizer.decode(tokenizer.encode(text)))
# Salida: <|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.
