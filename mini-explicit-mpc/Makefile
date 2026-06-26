CC = gcc
CFLAGS = -std=c11 -Wall -Wextra -O2 -Iinclude -Wno-misleading-indentation -Wno-unused-function -Wno-unused-variable
LDFLAGS = -lm
LIB = build/libexplicit_mpc.a
SRCS = $(wildcard src/*.c)
OBJS = $(patsubst src/%.c,build/%.o,$(SRCS))
TEST_SRC = tests/test_explicit_mpc.c
TEST_BIN = build/test_explicit_mpc
EXAMPLE_SRCS = $(wildcard examples/*.c)
EXAMPLE_BINS = $(patsubst examples/%.c,build/%,$(EXAMPLE_SRCS))
DEMO_SRCS = $(wildcard demos/*.c)
DEMO_BINS = $(patsubst demos/%.c,build/%,$(DEMO_SRCS))
BENCH_SRCS = $(wildcard benches/*.c)
BENCH_BINS = $(patsubst benches/%.c,build/%,$(BENCH_SRCS))

.PHONY: all builddir clean test examples demo bench

all: builddir $(LIB)

builddir:
	@mkdir -p build

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

build/%.o: src/%.c
	$(CC) $(CFLAGS) -c $< -o $@

test: all
	$(CC) $(CFLAGS) -o $(TEST_BIN) $(TEST_SRC) -Lbuild -lexplicit_mpc $(LDFLAGS)
	./$(TEST_BIN)

examples: all $(EXAMPLE_BINS)
	@echo "All examples built."

build/%: examples/%.c $(LIB)
	$(CC) $(CFLAGS) -o $@ $< -Lbuild -lexplicit_mpc $(LDFLAGS)

demo: all $(DEMO_BINS)
	@for d in $(DEMO_BINS); do echo "=== $$d ==="; ./$$d; done

bench: all $(BENCH_BINS)
	@for b in $(BENCH_BINS); do echo "=== $$b ==="; ./$$b; done

clean:
	rm -rf build
