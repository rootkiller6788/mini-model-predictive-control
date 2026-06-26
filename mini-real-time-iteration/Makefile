# Makefile for mini-real-time-iteration
# Real-Time Iteration (RTI) scheme for Nonlinear MPC (Diehl et al.)
CC       = gcc
CFLAGS   = -std=c11 -Wall -Wextra -O2 -g -Iinclude
LDFLAGS  = -lm
AR       = ar
ARFLAGS  = rcs

SRC_DIR  = src
INC_DIR  = include
TST_DIR  = tests
EXM_DIR  = examples
BLD_DIR  = build

SRCS = $(SRC_DIR)/rti_types.c \
       $(SRC_DIR)/rti_multiple_shooting.c \
       $(SRC_DIR)/rti_qp_solver.c \
       $(SRC_DIR)/rti_condensing.c \
       $(SRC_DIR)/rti_sensitivity.c \
       $(SRC_DIR)/rti_scheme.c

OBJS = $(patsubst $(SRC_DIR)/%.c,$(BLD_DIR)/%.o,$(SRCS))

TEST_SRC = $(TST_DIR)/test_rti.c
TEST_BIN = $(BLD_DIR)/test_rti

EX_SRCS = $(EXM_DIR)/example_cstr.c \
          $(EXM_DIR)/example_pendulum.c \
          $(EXM_DIR)/example_quadrotor.c
EX_BINS = $(patsubst $(EXM_DIR)/%.c,$(BLD_DIR)/%,$(EX_SRCS))

.PHONY: all build_dir clean test examples

all: test examples

build_dir:
	@mkdir -p $(BLD_DIR)

$(BLD_DIR)/%.o: $(SRC_DIR)/%.c | build_dir
	$(CC) $(CFLAGS) -c $< -o $@

$(TEST_BIN): $(OBJS) $(TEST_SRC) | build_dir
	$(CC) $(CFLAGS) -o $@ $(TEST_SRC) $(OBJS) $(LDFLAGS)

test: $(TEST_BIN)
	@echo "=== Running RTI Tests ==="
	$(TEST_BIN)
	@echo "=== Tests Complete ==="

$(BLD_DIR)/example_cstr: $(OBJS) $(EXM_DIR)/example_cstr.c | build_dir
	$(CC) $(CFLAGS) -o $@ $(EXM_DIR)/example_cstr.c $(OBJS) $(LDFLAGS)

$(BLD_DIR)/example_pendulum: $(OBJS) $(EXM_DIR)/example_pendulum.c | build_dir
	$(CC) $(CFLAGS) -o $@ $(EXM_DIR)/example_pendulum.c $(OBJS) $(LDFLAGS)

$(BLD_DIR)/example_quadrotor: $(OBJS) $(EXM_DIR)/example_quadrotor.c | build_dir
	$(CC) $(CFLAGS) -o $@ $(EXM_DIR)/example_quadrotor.c $(OBJS) $(LDFLAGS)

examples: $(EX_BINS)

clean:
	rm -rf $(BLD_DIR)
