CXX = g++
CXXFLAGS = -std=c++17 -I. -Wall -O2

TARGET = main
TRAIN_TARGET = train

SRCS = main.cpp tensor.cpp
TRAIN_SRCS = train.cpp tensor.cpp
OBJS = $(SRCS:.cpp=.o)
TRAIN_OBJS = $(TRAIN_SRCS:.cpp=.o)

all: $(TARGET) $(TRAIN_TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(OBJS)

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(CXX) $(CXXFLAGS) -o $(TRAIN_TARGET) $(TRAIN_OBJS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(TARGET) $(OBJS)
