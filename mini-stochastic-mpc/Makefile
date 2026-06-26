CC = gcc
CFLAGS = -Wall -Wextra -std=c99 -O2 -Iinclude
LDFLAGS = -lm

SRCS = $(wildcard src/*.c)
OBJS = $(SRCS:.c=.o)
LIB = libstochasticmpc.a

.PHONY: all clean test lib

all: lib

lib: $(LIB)

$(LIB): $(OBJS)
	ar rcs $@ $(OBJS)

src/%.o: src/%.c include/*.h
	$(CC) $(CFLAGS) -c $< -o $@

test: test_build
	./test_runner

test_build: $(LIB) tests/*.c
	$(CC) $(CFLAGS) tests/test_runner.c -L. -lstochasticmpc -o test_runner $(LDFLAGS)

examples: $(LIB) examples/*.c
	@for f in examples/*.c; do \
		name=$$(basename $$f .c); \
		$(CC) $(CFLAGS) $$f -L. -lstochasticmpc -o examples/$$name $(LDFLAGS) && echo "Built examples/$$name"; \
	done

clean:
	rm -f src/*.o $(LIB) test_runner examples/*.exe
