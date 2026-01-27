CXX = g++
# Removed -Xpreprocessor and Homebrew paths. 
# GCC handles -fopenmp natively.
CXXFLAGS = -std=c++17 -Isrc/core -Isrc/nn -Isrc/tokenizer -Ilib -Wall -O3 -march=native -ffast-math -funroll-loops -fopenmp

# GCC requires -fopenmp in the linker flags to link the correct libraries automatically.
# Removed -L/opt/homebrew... and -lomp
LDFLAGS = -fopenmp

# Directories
OBJDIR = build
BINDIR = output

# Source Directories
SRC_CORE = src/core
SRC_TOK = src/tokenizer
SRC_APPS = src/apps

# Create directories if they don't exist
$(shell mkdir -p $(OBJDIR) $(BINDIR))

# Targets
all: $(BINDIR)/train $(BINDIR)/inference $(BINDIR)/xor-test

# Object lists
TRAIN_OBJS = $(OBJDIR)/train.o $(OBJDIR)/tensor.o $(OBJDIR)/bpe.o
INFERENCE_OBJS = $(OBJDIR)/inference.o $(OBJDIR)/tensor.o $(OBJDIR)/bpe.o
XOR_TEST_OBJS = $(OBJDIR)/xor-test.o $(OBJDIR)/tensor.o

# Build rules
$(BINDIR)/train: $(TRAIN_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(TRAIN_OBJS) $(LDFLAGS)

$(BINDIR)/inference: $(INFERENCE_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(INFERENCE_OBJS) $(LDFLAGS)

$(BINDIR)/xor-test: $(XOR_TEST_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(XOR_TEST_OBJS) $(LDFLAGS)

# Compile rules for each subdirectory
$(OBJDIR)/%.o: $(SRC_APPS)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/%.o: $(SRC_CORE)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/%.o: $(SRC_TOK)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(OBJDIR)/* $(BINDIR)/*
