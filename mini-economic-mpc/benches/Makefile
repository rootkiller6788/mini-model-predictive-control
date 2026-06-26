CC=gcc
CFLAGS=-Wall -O2 -std=c99 -I../include
bench: bench_solver.c
	$(CC) $(CFLAGS) $< -o bench_solver -L.. -leconomicmpc -lm
	./bench_solver
clean:
	rm -f bench_solver
