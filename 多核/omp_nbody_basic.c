/* File:     omp_nbody_basic.c
 * Purpose:  Implement a 2-dimensional n-body solver that uses the 
 *           straightforward n^2 algorithm, parallelized using OpenMP.
 *
 * Compile:  gcc -g -Wall -fopenmp -o omp_nbody_basic omp_nbody_basic.c -lm
 *           If COMPUTE_ENERGY is defined, the program will print 
 *              total potential energy, total kinetic energy and total
 *              energy of the system at each time step.
 *           To turn off output except for timing results, define NO_OUTPUT
 *
 * Run:      ./omp_nbody_basic <number of threads> <number of particles> <number of timesteps>  
 *              <size of timestep> <output frequency> <g|i>
 *              'g': generate initial conditions using a random number
 *                   generator
 *              'i': read initial conditions from stdin
 *           A timestep of 0.01 seems to work reasonably well for
 *           the automatically generated data.
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "timer.h"

#define DIM 2  /* Two-dimensional system */
#define X 0    /* x-coordinate subscript */
#define Y 1    /* y-coordinate subscript */
#define COMPUTE_ENERGY
#define NO_OUTPUT
#define PAD 8  /* 缓存行填充，防止伪共享 */

const double G = 6.673e-11;  /* Gravitational constant. */
                             /* Units are m^3/(kg*s^2)  */

typedef double vect_t[DIM];  /* Vector type for position, etc. */

struct particle_s {
   double m;  /* Mass     */
   vect_t s;  /* Position */
   vect_t v;  /* Velocity */
};

void Usage(char* prog_name);
void Get_args(int argc, char* argv[], int* thread_count_p, int* n_p, int* n_steps_p, 
      double* delta_t_p, int* output_freq_p, char* g_i_p);
void Get_init_cond(struct particle_s curr[], int n);
void Gen_init_cond(struct particle_s curr[], int n);
void Output_state(double time, struct particle_s curr[], int n);
void Compute_forces(vect_t forces[], struct particle_s curr[], int n, int thread_count);
void Update_positions(vect_t forces[], struct particle_s curr[], int n, 
      double delta_t, int thread_count);
void Compute_energy(struct particle_s curr[], int n, double* kin_en_p,
      double* pot_en_p, int thread_count);

/*--------------------------------------------------------------------*/
int main(int argc, char* argv[]) {
   int n;                      /* Number of particles        */
   int n_steps;                /* Number of timesteps        */
   int step;                   /* Current step               */
   int thread_count;           /* Number of OpenMP threads   */
   int output_freq;            /* Frequency of output        */
   double delta_t;             /* Size of timestep           */
   double t;                   /* Current Time               */
   struct particle_s* curr;    /* Current state of system    */
   vect_t* forces;             /* Forces on each particle    */
   char g_i;                   /*_G_en or _i_nput init conds */
#  ifdef COMPUTE_ENERGY
   double kinetic_energy, potential_energy;
#  endif
   double start, finish;       /* For timings                */

   Get_args(argc, argv, &thread_count, &n, &n_steps, &delta_t, &output_freq, &g_i);
   curr = malloc(n*sizeof(struct particle_s));
   forces = malloc(n*sizeof(vect_t));
   
   if (g_i == 'i')
      Get_init_cond(curr, n);
   else
      Gen_init_cond(curr, n);

   GET_TIME(start);
#  ifdef COMPUTE_ENERGY
   Compute_energy(curr, n, &kinetic_energy, &potential_energy, thread_count);
   printf("   PE = %e, KE = %e, Total Energy = %e\n",
         potential_energy, kinetic_energy, kinetic_energy+potential_energy);
#  endif
#  ifndef NO_OUTPUT
   Output_state(0, curr, n);
#  endif
   
   for (step = 1; step <= n_steps; step++) {
      t = step*delta_t;
      
      // 计算所有粒子的力
      Compute_forces(forces, curr, n, thread_count);
      
      // 更新所有粒子的位置和速度
      Update_positions(forces, curr, n, delta_t, thread_count);
      
#     ifdef COMPUTE_ENERGY
      if (step % output_freq == 0)
      {
         Compute_energy(curr, n, &kinetic_energy, &potential_energy, thread_count);
         printf(" istep = %d, PE = %e, KE = %e, Total Energy = %e\n",
               step, potential_energy, kinetic_energy, kinetic_energy+potential_energy);
      }
#     endif
#     ifndef NO_OUTPUT
      if (step % output_freq == 0)
         Output_state(t, curr, n);
#     endif
   }
   
   GET_TIME(finish);
   printf("Elapsed time = %e seconds\n", finish-start);

   free(curr);
   free(forces);
   return 0;
}  /* main */


/*---------------------------------------------------------------------
 * Function: Usage
 * Purpose:  Print instructions for command-line and exit
 * In arg:   
 *    prog_name:  the name of the program as typed on the command-line
 */
void Usage(char* prog_name) {
   fprintf(stderr, "usage: %s <number of threads> <number of particles> <number of timesteps>\n",
         prog_name);
   fprintf(stderr, "   <size of timestep> <output frequency>\n");
   fprintf(stderr, "   <g|i>\n");
   fprintf(stderr, "   'g': program should generate init conds\n");
   fprintf(stderr, "   'i': program should get init conds from stdin\n");
    
   exit(0);
}  /* Usage */


/*---------------------------------------------------------------------
 * Function:  Get_args
 * Purpose:   Get command line args
 * In args:
 *    argc:            number of command line args
 *    argv:            command line args
 * Out args:
 *    thread_count_p:  pointer to thread_count, the number of threads
 *    n_p:             pointer to n, the number of particles
 *    n_steps_p:       pointer to n_steps, the number of timesteps
 *    delta_t_p:       pointer to delta_t, the size of each timestep
 *    output_freq_p:   pointer to output_freq, which is the number of
 *                     timesteps between steps whose output is printed
 *    g_i_p:           pointer to char which is 'g' if the init conds
 *                     should be generated by the program and 'i' if
 *                     they should be read from stdin
 */
void Get_args(int argc, char* argv[], int* thread_count_p, int* n_p, int* n_steps_p, 
      double* delta_t_p, int* output_freq_p, char* g_i_p) {
   if (argc != 7) Usage(argv[0]);
   
   *thread_count_p = strtol(argv[1], NULL, 10);
   *n_p = strtol(argv[2], NULL, 10);
   *n_steps_p = strtol(argv[3], NULL, 10);
   *delta_t_p = strtod(argv[4], NULL);
   *output_freq_p = strtol(argv[5], NULL, 10);
   *g_i_p = argv[6][0];

   if (*thread_count_p <= 0 || *n_p <= 0 || *n_steps_p < 0 || *delta_t_p <= 0) 
      Usage(argv[0]);
   if (*g_i_p != 'g' && *g_i_p != 'i') Usage(argv[0]);
}  /* Get_args */


/*---------------------------------------------------------------------
 * Function:  Get_init_cond
 * Purpose:   Read in initial conditions:  mass, position and velocity
 *            for each particle
 * In args:  
 *    n:      number of particles
 * Out args:
 *    curr:   array of n structs, each struct stores the mass (scalar),
 *            position (vector), and velocity (vector) of a particle
 */
void Get_init_cond(struct particle_s curr[], int n) {
   int part;

   printf("For each particle, enter (in order):\n");
   printf("   its mass, its x-coord, its y-coord, ");
   printf("its x-velocity, its y-velocity\n");
   for (part = 0; part < n; part++) {
      scanf("%lf", &curr[part].m);
      scanf("%lf", &curr[part].s[X]);
      scanf("%lf", &curr[part].s[Y]);
      scanf("%lf", &curr[part].v[X]);
      scanf("%lf", &curr[part].v[Y]);
   }
}  /* Get_init_cond */

/*---------------------------------------------------------------------
 * Function:  Gen_init_cond
 * Purpose:   Generate initial conditions:  mass, position and velocity
 *            for each particle
 * In args:  
 *    n:      number of particles
 * Out args:
 *    curr:   array of n structs, each struct stores the mass (scalar),
 *            position (vector), and velocity (vector) of a particle
 *
 * Note:      The initial conditions place all particles at
 *            equal intervals on the nonnegative x-axis with 
 *            identical masses and zero velocity.
 */
void Gen_init_cond(struct particle_s curr[], int n) {
   int part;
   double mass = 5.0e24;
   double gap = 1.0e5;
   double speed = 3.0e4;

   srand(1);
   for (part = 0; part < n; part++) {
      curr[part].m = mass;
      curr[part].s[X] = part*gap;
      curr[part].s[Y] = 0.0;
      curr[part].v[X] = 0.0;
      if (part % 2 == 0)
         curr[part].v[Y] = speed;
      else
         curr[part].v[Y] = -speed;
   }
}  /* Gen_init_cond */


/*---------------------------------------------------------------------
 * Function:  Output_state
 * Purpose:   Print the current state of the system
 * In args:
 *    time:   current time
 *    curr:   array with n elements, curr[i] stores the state (mass,
 *            position and velocity) of the ith particle
 *    n:      number of particles
 */
void Output_state(double time, struct particle_s curr[], int n) {
   int part;
   printf("%.2f\n", time);
   for (part = 0; part < n; part++) {
      printf("%3d %10.3e ", part, curr[part].s[X]);
      printf("%10.3e ", curr[part].s[Y]);
      printf("%10.3e ", curr[part].v[X]);
      printf("%10.3e\n", curr[part].v[Y]);
   }
   printf("\n");
}  /* Output_state */


/*---------------------------------------------------------------------
 * Function:  Compute_forces
 * Purpose:   Compute the total force on each particle
 * In args:
 *    curr:   array with n elements, curr[i] stores the state (mass,
 *            position and velocity) of the ith particle
 *    n:      number of particles
 *    thread_count: number of threads to use
 * Out arg:
 *    forces: array with n elements, forces[i] stores the force vector
 *            on the ith particle
 */
void Compute_forces(vect_t forces[], struct particle_s curr[], int n, int thread_count) {
   int i, j;
   double x_diff, y_diff;
   double dist, dist_cubed;
   double dum;
   
   #pragma omp parallel num_threads(thread_count) default(none) \
       shared(curr, forces, n) private(i, j, x_diff, y_diff, dist, dist_cubed, dum)
   {
      // 按粒子并行划分计算任务
      #pragma omp for schedule(guided)
      for (i = 0; i < n; i++) {
         forces[i][X] = forces[i][Y] = 0.0;
         
         // 计算粒子i受到的所有其他粒子的力
         for (j = 0; j < n; j++) {
            if (i != j) {
               // 计算粒子i受到粒子j的引力
               x_diff = curr[i].s[X] - curr[j].s[X];
               y_diff = curr[i].s[Y] - curr[j].s[Y];
               dist = sqrt(x_diff*x_diff + y_diff*y_diff);
               dist_cubed = dist*dist*dist;
               dum = -G*curr[i].m*curr[j].m/dist_cubed;
               
               // 累加到合力
               forces[i][X] += dum * x_diff;
               forces[i][Y] += dum * y_diff;
            }
         }
      }
   }
}  /* Compute_forces */


/*---------------------------------------------------------------------
 * Function:  Update_positions
 * Purpose:   Update the velocity and position for all particles
 * In args:
 *    forces:  forces[i] stores the total force on the ith particle
 *    n:       number of particles
 *    delta_t: step size
 *    thread_count: number of threads to use
 * In/out arg:
 *    curr:    curr[i] stores the mass, position and velocity of the
 *             ith particle
 */
void Update_positions(vect_t forces[], struct particle_s curr[], 
      int n, double delta_t, int thread_count) {
   int i;
   double fact;
   
   #pragma omp parallel num_threads(thread_count) default(none) \
       shared(curr, forces, n, delta_t) private(i, fact)
   {
      #pragma omp for
      for (i = 0; i < n; i++) {
         fact = delta_t/curr[i].m;
         
         // 先更新速度
         curr[i].v[X] += fact * forces[i][X];
         curr[i].v[Y] += fact * forces[i][Y];
         
         // 再更新位置
         curr[i].s[X] += delta_t * curr[i].v[X];
         curr[i].s[Y] += delta_t * curr[i].v[Y];
      }
   }
}  /* Update_positions */


/*---------------------------------------------------------------------
 * Function:  Compute_energy
 * Purpose:   Compute the kinetic and potential energy in the system
 * In args:
 *    curr:   array with n elements, curr[i] stores the state (mass,
 *            position and velocity) of the ith particle
 *    n:      number of particles
 *    thread_count: number of threads to use
 * Out args:
 *    kin_en_p: pointer to kinetic energy of the system
 *    pot_en_p: pointer to potential energy of the system
 */
void Compute_energy(struct particle_s curr[], int n, double* kin_en_p,
      double* pot_en_p, int thread_count) {
   int i, j;
   double ke = 0.0;
   double pe = 0.0;
   double loc_ke, loc_pe;
   double speed_sqr;
   double dist;
   double x_diff, y_diff;
   
   #pragma omp parallel num_threads(thread_count) default(none) \
       shared(curr, n, ke, pe) private(i, j, loc_ke, loc_pe, speed_sqr, dist, x_diff, y_diff)
   {
      // 每个线程计算自己的局部动能和势能
      loc_ke = 0.0;
      loc_pe = 0.0;
      
      // 计算动能部分
      #pragma omp for schedule(guided)
      for (i = 0; i < n; i++) {
         // 动能 += (1/2)*m*v^2
         speed_sqr = curr[i].v[X]*curr[i].v[X] + curr[i].v[Y]*curr[i].v[Y];
         loc_ke += 0.5*curr[i].m*speed_sqr;
      }
      
      // 计算势能部分 - 避免重复计算，只计算i<j的情况
      #pragma omp for schedule(guided)
      for (i = 0; i < n; i++) {
         for (j = 0; j < i; j++) {
            x_diff = curr[i].s[X] - curr[j].s[X];
            y_diff = curr[i].s[Y] - curr[j].s[Y];
            dist = sqrt(x_diff*x_diff + y_diff*y_diff);
            loc_pe -= G*curr[i].m*curr[j].m/dist;
         }
      }
      
      // 合并所有线程的结果
      #pragma omp atomic
      ke += loc_ke;
      
      #pragma omp atomic
      pe += loc_pe;
   }
   
   *kin_en_p = ke;
   *pot_en_p = pe;
}  /* Compute_energy */
``` 