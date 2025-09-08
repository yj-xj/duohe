CC = gcc
CFLAGS = -g -Wall -lm
OMPFLAGS = -fopenmp
OPTFLAGS = -O3 -march=native -ffast-math -funroll-loops -ftree-vectorize -fopt-info-vec

all: nbody_basic omp_nbody_basic omp_nbody_opt

nbody_basic: nbody_basic.c timer.h
	$(CC) $(CFLAGS) -o nbody_basic nbody_basic.c

omp_nbody_basic: omp_nbody_basic.c timer.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -o omp_nbody_basic omp_nbody_basic.c

omp_nbody_opt: omp_nbody_opt.c timer.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(OPTFLAGS) -o omp_nbody_opt omp_nbody_opt.c

clean:
	rm -f nbody_basic omp_nbody_basic omp_nbody_opt *.o 