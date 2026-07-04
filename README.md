# C++ Transformer

## My Implementation of a transformer architecture in C++ with Eigen.

This repository contains a simple implementation of a Transformer architecture written in C++, using the Eigen library for linear algebra.

# Notable features
* Basic autograd
* Multi-head self-attention
* BPE Encoding
* Adam Optimizer

# Building
```bash
make
```

For macOS, use the specific Makefile:
```bash
make -f MACOSMakefile
```

# Training
```bash
./output/train -i data/shakespeare.txt -b models/bpe.bin -o models/shakespeare_gpt.bin
```
# Running
```bash
./output/inference -i data/shakespeare.txt -b models/bpe.bin -m models/shakespeare_gpt.bin -p "prompt"
```

# Testing
There is a basic XOR test you can run to verify functionality:
```bash
make xor-test
./output/xor-test
```
