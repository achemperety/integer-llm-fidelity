"""Test fixture: train a tiny byte-level BPE (vocab 300) so the runner can be exercised end-to-end on the tiny model.
Usage: python make_tiny_tokenizer.py <prompts_json> <tiny_model_dir>"""
import json
import sys

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

doc = json.load(open(sys.argv[1]))
texts = [p["text"] for p in doc["prompts"]] + [p["text"] for p in doc["calibration"]]
tok = Tokenizer(models.BPE(unk_token=None))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<s>", "</s>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(texts, tr)
tok.save(sys.argv[2] + "/tokenizer.json")
print("vocab", tok.get_vocab_size())
