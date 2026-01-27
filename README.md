## My Implementation of a transformer architecture in c++ with Eigen.

# Notable features
Basic autograd, multi-head self attention, BPE Encoding, Adams Optimizer

# Training
```bash
make
./output/train -i data/shakespeare.txt -b models/bpe.bin -o models/shakespeare_gpt.bin
```
# Running
```bash
make inference
./output/inference -i data/shakespeare.txt -b models/bpe.bin -m models/shakespeare_gpt.bin -p "prompt"
```
