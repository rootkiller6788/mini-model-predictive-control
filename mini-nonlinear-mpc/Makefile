CC = gcc
CFLAGS = -std=c11 -Wall -Wextra -O2 -Iinclude
LDFLAGS = -lm
LIB = build/libnmpc.a
SRCS = $(wildcard src/*.c)
OBJS = $(patsubst src/%.c,build/%.o,$(SRCS))
TEST_SRC = tests/test_nmpc.c
TEST_BIN = build/test_nmpc
EXAMPLE_SRCS = $(wildcard examples/*.c)
EXAMPLE_BINS = $(patsubst examples/%.c,build/%,$(EXAMPLE_SRCS))

.PHONY: all builddir clean test examples demo

all: builddir $(LIB)

builddir:
	@mkdir -p build

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

build/%.o: src/%.c
	$(CC) $(CFLAGS) -c $< -o $@

test: all
	$(CC) $(CFLAGS) -o $(TEST_BIN) $(TEST_SRC) -Lbuild -lnmpc $(LDFLAGS)
	./$(TEST_BIN)

examples: all $(EXAMPLE_BINS)
	@echo "All examples built."

build/%: examples/%.c $(LIB)
	$(CC) $(CFLAGS) -o $@ $< -Lbuild -lnmpc $(LDFLAGS)

demo: examples
	@echo "=== Running pendulum_nmpc_demo ==="
	./build/pendulum_nmpc_demo
	@echo ""
	@echo "=== Running cstr_nmpc_demo ==="
	./build/cstr_nmpc_demo
	@echo ""
	@echo "=== Running quadrotor_nmpc_demo ==="
	./build/quadrotor_nmpc_demo

clean:
	rm -rf build
