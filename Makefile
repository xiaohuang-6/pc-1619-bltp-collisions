CXX ?= g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -pedantic

TARGET := cpp/bltp_check
SRC := cpp/bltp_check.cpp

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $< -lm

run: $(TARGET)
	./$(TARGET) > data/cpp_results.json

clean:
	rm -f $(TARGET)
