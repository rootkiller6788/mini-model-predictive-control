# Distributed Model Predictive Control — Makefile
# Build library, tests, and examples.

CC       = gcc
CFLAGS   = -Wall -Wextra -O2 -std=c99 -Iinclude
LDFLAGS  = -lm

SRC_DIR  = src
TST_DIR  = tests
EXM_DIR  = examples
BLD_DIR  = build

# Source files
CORE_SRC     = $(SRC_DIR)/dmpc_core.c
OPT_SRC      = $(SRC_DIR)/dmpc_optimizer_qp.c
PRIMAL_SRC   = $(SRC_DIR)/dmpc_decomposition_primal.c
DUAL_SRC     = $(SRC_DIR)/dmpc_decomposition_dual_admm.c
CONSENSUS_SRC = $(SRC_DIR)/dmpc_consensus_impl.c
STABILITY_SRC = $(SRC_DIR)/dmpc_stability_analysis.c
COMM_SRC     = $(SRC_DIR)/dmpc_communication_impl.c
APP_SRC      = $(SRC_DIR)/dmpc_applications.c

SRCS = $(CORE_SRC) $(OPT_SRC) $(PRIMAL_SRC) $(DUAL_SRC) \
       $(CONSENSUS_SRC) $(STABILITY_SRC) $(COMM_SRC) $(APP_SRC)

OBJS = $(patsubst $(SRC_DIR)/%.c,$(BLD_DIR)/%.o,$(SRCS))

# Test and example targets
TEST_SRC = $(TST_DIR)/test_dmpc.c
EX1_SRC  = $(EXM_DIR)/example_consensus.c
EX2_SRC  = $(EXM_DIR)/example_formation.c
EX3_SRC  = $(EXM_DIR)/example_tanks.c

TEST_BIN = $(BLD_DIR)/test_dmpc
EX1_BIN  = $(BLD_DIR)/example_consensus
EX2_BIN  = $(BLD_DIR)/example_formation
EX3_BIN  = $(BLD_DIR)/example_tanks

.PHONY: all clean test examples

all: test examples

# Create build directory
$(BLD_DIR):
	mkdir -p $(BLD_DIR)

# Compile library objects
$(BLD_DIR)/%.o: $(SRC_DIR)/%.c | $(BLD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

# Test binary
$(TEST_BIN): $(OBJS) $(TEST_SRC) | $(BLD_DIR)
	$(CC) $(CFLAGS) -o $@ $(TEST_SRC) $(OBJS) $(LDFLAGS)

# Example binaries
$(EX1_BIN): $(OBJS) $(EX1_SRC) | $(BLD_DIR)
	$(CC) $(CFLAGS) -o $@ $(EX1_SRC) $(OBJS) $(LDFLAGS)

$(EX2_BIN): $(OBJS) $(EX2_SRC) | $(BLD_DIR)
	$(CC) $(CFLAGS) -o $@ $(EX2_SRC) $(OBJS) $(LDFLAGS)

$(EX3_BIN): $(OBJS) $(EX3_SRC) | $(BLD_DIR)
	$(CC) $(CFLAGS) -o $@ $(EX3_SRC) $(OBJS) $(LDFLAGS)

# Run test suite
test: $(TEST_BIN)
	@echo "Running DMPC test suite..."
	@$(TEST_BIN)
	@echo ""
	@echo "Test suite complete."

# Build all examples
examples: $(EX1_BIN) $(EX2_BIN) $(EX3_BIN)

# Run all examples
run-examples: examples
	@echo "=== Running all examples ==="
	@echo ""
	@$(EX1_BIN)
	@echo ""
	@$(EX2_BIN)
	@echo ""
	@$(EX3_BIN)

# Check code for filler patterns (per SKILL.md §10)
audit:
	@echo "=== Filler Detection Scan ==="
	@grep -rn "_fn[0-9]" --include="*.c" --include="*.h" . || echo "  _fnN: CLEAN"
	@grep -rn "_aux[0-9]" --include="*.c" --include="*.h" . || echo "  _auxN: CLEAN"
	@grep -rn "_ext[0-9][^a-z]" --include="*.c" --include="*.h" . || echo "  _extN: CLEAN"
	@grep -rn "algorithm variant" --include="*.c" . || echo "  'algorithm variant': CLEAN"
	@grep -rn "supplemental assert" --include="*.c" . || echo "  'supplemental assert': CLEAN"
	@echo "=== Line Count ==="
	@echo -n "include/ lines: "; find include -name "*.h" -exec cat {} + | wc -l
	@echo -n "src/*.c lines: "; find src -name "*.c" -exec cat {} + | wc -l
	@echo -n "Total (include+src .c): "; find . \( -path "*/include/*.h" -o -path "*/src/*.c" \) -exec cat {} + | wc -l

# Clean build artifacts
clean:
	rm -rf $(BLD_DIR)

# Line count
count:
	@echo "=== Line Count Report ==="
	@echo "Header files:"
	@find include -name "*.h" -exec wc -l {} +
	@echo ""
	@echo "Source files:"
	@find src -name "*.c" -exec wc -l {} +
	@echo ""
	@echo -n "include/ + src/ total: "
	@find . \( -path "*/include/*.h" -o -path "*/src/*.c" \) -exec cat {} + | wc -l
