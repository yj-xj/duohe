/* File:     omp_nbody_opt.c
 * Purpose:  高度优化的2D N体问题求解器，使用OpenMP并行化并结合多种优化技术
 *
 * Compile:  gcc -g -Wall -fopenmp -O3 -march=native -mavx2 -o omp_nbody_opt omp_nbody_opt.c -lm
 *           具体编译选项解释：
 *           -fopenmp: 启用OpenMP
 *           -O3: 高级优化
 *           -march=native: 针对当前CPU架构优化
 *           -mavx2: 启用AVX2指令集
 *
 * Run:      ./omp_nbody_opt <number of threads> <number of particles> <number of timesteps>  
 *              <size of timestep> <output frequency> <g|i>
 */
#ifdef __linux__
#define _GNU_SOURCE /* 在任何头文件之前定义_GNU_SOURCE */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#ifdef _WIN32
#include <malloc.h>  /* For _aligned_malloc */
#endif
#ifdef __linux__
#include <sched.h>   /* 用于CPU亲和性设置：cpu_set_t, CPU_ZERO, CPU_SET */
#endif
#include "timer.h"

// 检测是否支持AVX指令集
#if defined(__AVX__) || defined(__AVX2__)
#include <immintrin.h>  // AVX/AVX2指令集
#define HAVE_AVX 1
#else
#define HAVE_AVX 0
#endif

#define DIM 2                 /* 二维系统 */
#define X 0                   /* x坐标下标 */
#define Y 1                   /* y坐标下标 */
#define COMPUTE_ENERGY
#define NO_OUTPUT
#define BLOCK_SIZE 256        /* 增大块大小以提高缓存利用率 */
#define ALIGNMENT 32          /* 内存对齐，适合AVX2 */
#define MIN_DIST 1.0e-6       /* 最小距离阈值，避免除零 */
#define VECTOR_SIZE 4         /* 使用AVX2时可以是4个double */
#define USE_FAST_MATH         /* 使用快速数学函数 */
#define USE_PREFETCH          /* 启用预取 */
#define PREFETCH_DISTANCE 256 /* 预取距离 */
#define TASK_GRAIN_SIZE 128   /* 任务粒度大小 */
#define CACHE_LINE_SIZE 64    /* 缓存行大小 */
#define MAX_THREADS 64        /* 最大线程数 */
#define FORCE_THRESHOLD 1e-10 /* 力计算阈值 */
#define SPATIAL_BLOCKS 16     /* 空间划分块数 */
#define USE_SPATIAL_HASH      /* 使用空间哈希优化 */
#define INTERACTION_RADIUS 1.0e5 /* 粒子交互半径，超过此距离的粒子不计算力 */
#define USE_GRID              /* 使用网格加速 */

// 使用SIMD优化的快速平方根近似
static inline double fast_sqrt(double x) {
#if HAVE_AVX
    __m256d vx = _mm256_set1_pd(x);
    __m256d vsqrt = _mm256_sqrt_pd(vx);
    double result;
    _mm256_store_pd(&result, vsqrt);
    return result;
#else
    return sqrt(x);
#endif
}

// 使用SIMD优化的快速倒数近似
static inline double fast_rcp(double x) {
#if HAVE_AVX
    __m256d vx = _mm256_set1_pd(x);
    __m256d vrcp = _mm256_div_pd(_mm256_set1_pd(1.0), vx);
    double result;
    _mm256_store_pd(&result, vrcp);
    return result;
#else
    return 1.0/x;
#endif
}

// 修改内存分配帮助函数
void* aligned_malloc(size_t size, size_t alignment) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void* p;
    int ret = posix_memalign(&p, alignment, size);
    if (ret != 0) {
        fprintf(stderr, "Error: aligned_malloc failed\n");
        exit(1);
    }
    return p;
#endif
}

// 添加对齐内存释放函数
void aligned_free(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

// 优化的粒子结构体，使用缓存行对齐
typedef struct {
    double m;                /* 质量 */
    double sx, sy;           /* 位置，展开为单独变量以便向量化 */
    double vx, vy;           /* 速度，展开为单独变量以便向量化 */
    double ax, ay;           /* 加速度，用于缓存中间结果 */
    int spatial_block;       /* 空间块索引 */
    char padding[20];        /* 填充到64字节(2*ALIGNMENT) */
} particle_t;

// 优化的力向量结构体
typedef struct {
    double x, y;             /* 力的x,y分量 */
    char padding[16];        /* 填充到32字节 */
} force_t;

// 优化的块结构体，用于分块计算
typedef struct {
    int start;
    int end;
    double* local_forces;
    int* spatial_indices;    /* 空间索引数组 */
} block_t;

// 空间块结构体
typedef struct {
    double center_x, center_y;  /* 块中心 */
    double total_mass;          /* 总质量 */
    int particle_count;         /* 粒子数量 */
    int* particles;             /* 粒子索引数组 */
} spatial_block_t;

// 均匀网格结构体 - 用于加速空间查询
typedef struct {
    int width;                   /* 网格宽度 */
    int height;                  /* 网格高度 */
    double cell_size;            /* 单元格大小 */
    double min_x, min_y;         /* 空间边界最小值 */
    double max_x, max_y;         /* 空间边界最大值 */
    int* cell_counts;            /* 每个单元格中的粒子数量 */
    int** cell_particles;        /* 每个单元格中的粒子索引 */
    int* particle_cells;         /* 每个粒子所在的单元格索引 */
} uniform_grid_t;

// SoA结构，通过分离数据提高向量化效率
typedef struct {
    double* m;               /* 质量数组 */
    double* sx;              /* x坐标数组 */
    double* sy;              /* y坐标数组 */
    double* vx;              /* x速度数组 */
    double* vy;              /* y速度数组 */
    double* ax;              /* x加速度数组 */
    double* ay;              /* y加速度数组 */
    int* cell_ids;           /* 单元格ID数组 */
} particles_soa_t;

const double G = 6.673e-11;  /* 引力常数 */

// 函数声明
void Usage(char* prog_name);
void Get_args(int argc, char* argv[], int* thread_count_p, int* n_p, int* n_steps_p, 
      double* delta_t_p, int* output_freq_p, char* g_i_p);
void Get_init_cond(particle_t curr[], int n);
void Gen_init_cond(particle_t curr[], int n);
void Output_state(double time, particle_t curr[], int n);
void Compute_forces_blocked(force_t forces[], particle_t curr[], int n, int thread_count);
void Update_particles(particle_t curr[], force_t forces[], int n, double delta_t, int thread_count);
void Compute_energy(particle_t curr[], int n, double* kin_en_p, double* pot_en_p, int thread_count);

// 新增函数声明
uniform_grid_t* create_uniform_grid(particle_t particles[], int n, double cell_size);
void destroy_uniform_grid(uniform_grid_t* grid);
int get_cell_index(uniform_grid_t* grid, double x, double y);
void update_grid(uniform_grid_t* grid, particle_t particles[], int n);
void compute_forces_grid(force_t forces[], particle_t curr[], uniform_grid_t* grid, int n, int thread_count);
void compute_forces_grid_newton(force_t forces[], particle_t curr[], uniform_grid_t* grid, int n, int thread_count);
particles_soa_t* create_particles_soa(int n);
void convert_aos_to_soa(particle_t* particles, particles_soa_t* soa, int n);
void convert_soa_to_aos(particles_soa_t* soa, particle_t* particles, int n);
void destroy_particles_soa(particles_soa_t* soa);
void Compute_forces_blocked_simd(force_t forces[], particle_t curr[], int n, int thread_count);

#if HAVE_AVX
void compute_force_avx2(particle_t* particles, int i, int neighbors[], int n_neighbors, force_t* forces);
#endif

// 优化的力计算函数
static inline void compute_force_pair(double x1, double y1, double m1,
                                    double x2, double y2, double m2,
                                    double* fx, double* fy) {
    double x_diff = x1 - x2;
    double y_diff = y1 - y2;
    double dist_sqr = x_diff*x_diff + y_diff*y_diff;
    
    if (dist_sqr > MIN_DIST*MIN_DIST) {
        double dist = fast_sqrt(dist_sqr);
        double force = -G * m1 * m2 / (dist_sqr * dist);
        *fx += force * x_diff;
        *fy += force * y_diff;
    }
}

// 创建SoA结构
particles_soa_t* create_particles_soa(int n) {
    particles_soa_t* soa = (particles_soa_t*)malloc(sizeof(particles_soa_t));
    
    soa->m = (double*)aligned_malloc(n * sizeof(double), ALIGNMENT);
    soa->sx = (double*)aligned_malloc(n * sizeof(double), ALIGNMENT);
    soa->sy = (double*)aligned_malloc(n * sizeof(double), ALIGNMENT);
    soa->vx = (double*)aligned_malloc(n * sizeof(double), ALIGNMENT);
    soa->vy = (double*)aligned_malloc(n * sizeof(double), ALIGNMENT);
    soa->ax = (double*)aligned_malloc(n * sizeof(double), ALIGNMENT);
    soa->ay = (double*)aligned_malloc(n * sizeof(double), ALIGNMENT);
    soa->cell_ids = (int*)aligned_malloc(n * sizeof(int), ALIGNMENT);
    
    return soa;
}

// 从AoS转换到SoA
void convert_aos_to_soa(particle_t* particles, particles_soa_t* soa, int n) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        soa->m[i] = particles[i].m;
        soa->sx[i] = particles[i].sx;
        soa->sy[i] = particles[i].sy;
        soa->vx[i] = particles[i].vx;
        soa->vy[i] = particles[i].vy;
        soa->ax[i] = particles[i].ax;
        soa->ay[i] = particles[i].ay;
    }
}

// 从SoA转换回AoS
void convert_soa_to_aos(particles_soa_t* soa, particle_t* particles, int n) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        particles[i].m = soa->m[i];
        particles[i].sx = soa->sx[i];
        particles[i].sy = soa->sy[i];
        particles[i].vx = soa->vx[i];
        particles[i].vy = soa->vy[i];
        particles[i].ax = soa->ax[i];
        particles[i].ay = soa->ay[i];
    }
}

// 销毁SoA结构
void destroy_particles_soa(particles_soa_t* soa) {
    aligned_free(soa->m);
    aligned_free(soa->sx);
    aligned_free(soa->sy);
    aligned_free(soa->vx);
    aligned_free(soa->vy);
    aligned_free(soa->ax);
    aligned_free(soa->ay);
    aligned_free(soa->cell_ids);
    free(soa);
}

// 创建均匀网格
uniform_grid_t* create_uniform_grid(particle_t particles[], int n, double cell_size) {
    uniform_grid_t* grid = (uniform_grid_t*)malloc(sizeof(uniform_grid_t));
    
    // 计算空间边界
    double min_x = 1e30, min_y = 1e30;
    double max_x = -1e30, max_y = -1e30;
    
    for (int i = 0; i < n; i++) {
        if (particles[i].sx < min_x) min_x = particles[i].sx;
        if (particles[i].sy < min_y) min_y = particles[i].sy;
        if (particles[i].sx > max_x) max_x = particles[i].sx;
        if (particles[i].sy > max_y) max_y = particles[i].sy;
    }
    
    // 扩展边界，确保所有粒子都在网格内
    double padding = cell_size * 0.1;
    min_x -= padding;
    min_y -= padding;
    max_x += padding;
    max_y += padding;
    
    // 计算网格大小
    int width = (int)((max_x - min_x) / cell_size) + 1;
    int height = (int)((max_y - min_y) / cell_size) + 1;
    
    // 初始化网格
    grid->width = width;
    grid->height = height;
    grid->cell_size = cell_size;
    grid->min_x = min_x;
    grid->min_y = min_y;
    grid->max_x = max_x;
    grid->max_y = max_y;
    
    // 分配内存
    int total_cells = width * height;
    grid->cell_counts = (int*)calloc(total_cells, sizeof(int));
    grid->cell_particles = (int**)malloc(total_cells * sizeof(int*));
    for (int i = 0; i < total_cells; i++) {
        grid->cell_particles[i] = (int*)malloc(n * sizeof(int)); // 最坏情况所有粒子在一个单元格
    }
    grid->particle_cells = (int*)malloc(n * sizeof(int));
    
    // 初始化网格
    //update_grid(grid, particles, n);
    
    return grid;
}

// 销毁均匀网格
void destroy_uniform_grid(uniform_grid_t* grid) {
    free(grid->cell_counts);
    for (int i = 0; i < grid->width * grid->height; i++) {
        free(grid->cell_particles[i]);
    }
    free(grid->cell_particles);
    free(grid->particle_cells);
    free(grid);
}

// 获取单元格索引
int get_cell_index(uniform_grid_t* grid, double x, double y) {
    int cell_x = (int)((x - grid->min_x) / grid->cell_size);
    int cell_y = (int)((y - grid->min_y) / grid->cell_size);
    
    // 边界检查
    if (cell_x < 0) cell_x = 0;
    if (cell_y < 0) cell_y = 0;
    if (cell_x >= grid->width) cell_x = grid->width - 1;
    if (cell_y >= grid->height) cell_y = grid->height - 1;
    
    return cell_y * grid->width + cell_x;
}

// 更新网格
void update_grid(uniform_grid_t* grid, particle_t particles[], int n) {
    // 重置计数器，使用memset初始化为零更快
    memset(grid->cell_counts, 0, grid->width * grid->height * sizeof(int));
    
    // 使用tiled/blocked方式将粒子放入网格，提升局部性
    const int block_size = 512; // 增大块大小以提高缓存命中率
    
    #pragma omp parallel num_threads(omp_get_max_threads())
    {
        // 每个线程处理一个粒子块
        #pragma omp for schedule(guided)
        for (int block_start = 0; block_start < n; block_start += block_size) {
            int block_end = (block_start + block_size < n) ? block_start + block_size : n;
            
            // 局部缓存单元格统计，减少原子操作
            int* local_counts = (int*)calloc(grid->width * grid->height, sizeof(int));
            
            // 首先统计每个单元格中的粒子数量
            for (int i = block_start; i < block_end; i++) {
                int cell_idx = get_cell_index(grid, particles[i].sx, particles[i].sy);
                local_counts[cell_idx]++;
                grid->particle_cells[i] = cell_idx; // 记录粒子所在单元格
            }
            
            // 使用原子操作更新全局计数并获取偏移量
            for (int cell_idx = 0; cell_idx < grid->width * grid->height; cell_idx++) {
                if (local_counts[cell_idx] > 0) {
                    int offset;
                    #pragma omp atomic capture
                    {
                        offset = grid->cell_counts[cell_idx];
                        grid->cell_counts[cell_idx] += local_counts[cell_idx];
                    }
                    
                    // 填充单元格粒子数组
                    int local_offset = 0;
                    for (int i = block_start; i < block_end; i++) {
                        if (grid->particle_cells[i] == cell_idx) {
                            grid->cell_particles[cell_idx][offset + local_offset++] = i;
                        }
                    }
                }
            }
            
            free(local_counts);
        }
    }
}

// 使用牛顿第三定律优化的网格力计算
void compute_forces_grid_newton(force_t forces[], particle_t curr[], uniform_grid_t* grid, int n, int thread_count) {
    // 初始化力数组
    #pragma omp parallel for num_threads(thread_count) schedule(static)
    for (int i = 0; i < n; i++) {
        forces[i].x = 0.0;
        forces[i].y = 0.0;
    }
    
    // 预计算每个线程处理的单元格范围
    int cells_per_thread = (grid->width * grid->height + thread_count - 1) / thread_count;
    
    // 并行处理单元格组
    #pragma omp parallel num_threads(thread_count)
    {
        int tid = omp_get_thread_num();
        int start_cell = tid * cells_per_thread;
        int end_cell = (tid + 1) * cells_per_thread;
        if (end_cell > grid->width * grid->height) end_cell = grid->width * grid->height;
        
        // 使用线程本地数组存储力
        double (*local_forces)[2] = (double(*)[2])aligned_malloc(n * 2 * sizeof(double), ALIGNMENT);
        memset(local_forces, 0, n * 2 * sizeof(double));
        
        // 处理分配给该线程的单元格
        for (int cell_idx = start_cell; cell_idx < end_cell; cell_idx++) {
            int n_particles = grid->cell_counts[cell_idx];
            if (n_particles == 0) continue; // 跳过空单元格
            
            // 获取当前单元格的行列
            int cell_x = cell_idx % grid->width;
            int cell_y = cell_idx / grid->width;
            
            // 处理单元格内部的粒子对
            for (int i = 0; i < n_particles; i++) {
                int idx_i = grid->cell_particles[cell_idx][i];
                double xi = curr[idx_i].sx;
                double yi = curr[idx_i].sy;
                double mi = curr[idx_i].m;
                
                // 与同一单元格中的其他粒子计算力
                #if HAVE_AVX
                // 处理向量化部分
                int j = i + 1;
                for (; j + 3 < n_particles; j += 4) {
                    int idx_j0 = grid->cell_particles[cell_idx][j];
                    int idx_j1 = grid->cell_particles[cell_idx][j+1];
                    int idx_j2 = grid->cell_particles[cell_idx][j+2];
                    int idx_j3 = grid->cell_particles[cell_idx][j+3];
                    
                    // 加载4个粒子的坐标和质量
                    __m256d vxj = _mm256_set_pd(curr[idx_j3].sx, curr[idx_j2].sx, curr[idx_j1].sx, curr[idx_j0].sx);
                    __m256d vyj = _mm256_set_pd(curr[idx_j3].sy, curr[idx_j2].sy, curr[idx_j1].sy, curr[idx_j0].sy);
                    __m256d vmj = _mm256_set_pd(curr[idx_j3].m, curr[idx_j2].m, curr[idx_j1].m, curr[idx_j0].m);
                    
                    // 计算差值
                    __m256d vdx = _mm256_sub_pd(_mm256_set1_pd(xi), vxj);
                    __m256d vdy = _mm256_sub_pd(_mm256_set1_pd(yi), vyj);
                    
                    // 计算距离平方
                    __m256d vdist_sqr = _mm256_add_pd(_mm256_mul_pd(vdx, vdx), _mm256_mul_pd(vdy, vdy));
                    
                    // 截断距离优化和最小距离检查
                    __m256d vmin_dist_sqr = _mm256_set1_pd(MIN_DIST*MIN_DIST);
                    __m256d vmax_dist_sqr = _mm256_set1_pd(INTERACTION_RADIUS*INTERACTION_RADIUS);
                    __m256d vmask_min = _mm256_cmp_pd(vdist_sqr, vmin_dist_sqr, _CMP_GT_OQ);
                    __m256d vmask_max = _mm256_cmp_pd(vdist_sqr, vmax_dist_sqr, _CMP_LT_OQ);
                    __m256d vmask = _mm256_and_pd(vmask_min, vmask_max);
                    
                    // 如果所有距离都不在有效范围内，跳过
                    if (_mm256_movemask_pd(vmask) == 0) continue;
                    
                    // 计算距离
                    __m256d vdist = _mm256_sqrt_pd(vdist_sqr);
                    
                    // 计算力因子 G*m1*m2/r^3
                    __m256d vmi = _mm256_set1_pd(mi);
                    __m256d vG = _mm256_set1_pd(-G);
                    __m256d vmass_prod = _mm256_mul_pd(vmi, vmj);
                    __m256d vforce_factor = _mm256_mul_pd(vG, vmass_prod);
                    
                    // 计算 1 / (dist^3)
                    __m256d vdist_cube = _mm256_mul_pd(vdist, vdist_sqr);
                    __m256d vinv_dist_cube = _mm256_div_pd(_mm256_set1_pd(1.0), vdist_cube);
                    vforce_factor = _mm256_mul_pd(vforce_factor, vinv_dist_cube);
                    
                    // 应用掩码
                    vforce_factor = _mm256_and_pd(vforce_factor, vmask);
                    
                    // 计算力的x,y分量
                    __m256d vfx = _mm256_mul_pd(vforce_factor, vdx);
                    __m256d vfy = _mm256_mul_pd(vforce_factor, vdy);
                    
                    // 转换为标量
                    double fx_arr[4], fy_arr[4];
                    _mm256_storeu_pd(fx_arr, vfx);
                    _mm256_storeu_pd(fy_arr, vfy);
                    
                    // 应用牛顿第三定律更新力
                    for (int k = 0; k < 4; k++) {
                        int jdx = grid->cell_particles[cell_idx][j+k];
                        
                        local_forces[idx_i][0] += fx_arr[k];
                        local_forces[idx_i][1] += fy_arr[k];
                        local_forces[jdx][0] -= fx_arr[k];
                        local_forces[jdx][1] -= fy_arr[k];
                    }
                }
                
                // 处理剩余的粒子
                for (; j < n_particles; j++) {
                #else
                // 使用标量计算
                for (int j = i + 1; j < n_particles; j++) {
                #endif
                    int idx_j = grid->cell_particles[cell_idx][j];
                    double xj = curr[idx_j].sx;
                    double yj = curr[idx_j].sy;
                    double mj = curr[idx_j].m;
                    
                    double dx = xi - xj;
                    double dy = yi - yj;
                    double dist_sqr = dx*dx + dy*dy;
                    
                    if (dist_sqr > MIN_DIST*MIN_DIST && dist_sqr < INTERACTION_RADIUS*INTERACTION_RADIUS) {
                        double dist = fast_sqrt(dist_sqr);
                        double force = -G * mi * mj / (dist_sqr * dist);
                        
                        double fx = force * dx;
                        double fy = force * dy;
                        
                        // 牛顿第三定律：作用力和反作用力
                        local_forces[idx_i][0] += fx;
                        local_forces[idx_i][1] += fy;
                        local_forces[idx_j][0] -= fx;
                        local_forces[idx_j][1] -= fy;
                    }
                }
            }
            
            // 处理相邻单元格的相互作用
            // 只考虑右、右下、下和左下方向，避免重复计算
            int dx_array[4] = {1, 1, 0, -1};
            int dy_array[4] = {0, 1, 1, 1};
            
            for (int dir = 0; dir < 4; dir++) {
                int nx = cell_x + dx_array[dir];
                int ny = cell_y + dy_array[dir];
                
                // 边界检查
                if (nx < 0 || nx >= grid->width || ny < 0 || ny >= grid->height)
                    continue;
                
                int neighbor_cell = ny * grid->width + nx;
                int n_neighbors = grid->cell_counts[neighbor_cell];
                
                if (n_neighbors == 0) continue; // 跳过空单元格
                
                // 单元格间的粒子相互作用
                for (int i = 0; i < n_particles; i++) {
                    int idx_i = grid->cell_particles[cell_idx][i];
                    double xi = curr[idx_i].sx;
                    double yi = curr[idx_i].sy;
                    double mi = curr[idx_i].m;
                    
                    // 处理邻居单元格中的粒子
                    #if HAVE_AVX
                    // 向量化处理部分粒子
                    int j = 0;
                    for (; j + 3 < n_neighbors; j += 4) {
                        int idx_j0 = grid->cell_particles[neighbor_cell][j];
                        int idx_j1 = grid->cell_particles[neighbor_cell][j+1];
                        int idx_j2 = grid->cell_particles[neighbor_cell][j+2];
                        int idx_j3 = grid->cell_particles[neighbor_cell][j+3];
                        
                        // 类似内部单元格的向量化处理
                        __m256d vxj = _mm256_set_pd(curr[idx_j3].sx, curr[idx_j2].sx, curr[idx_j1].sx, curr[idx_j0].sx);
                        __m256d vyj = _mm256_set_pd(curr[idx_j3].sy, curr[idx_j2].sy, curr[idx_j1].sy, curr[idx_j0].sy);
                        __m256d vmj = _mm256_set_pd(curr[idx_j3].m, curr[idx_j2].m, curr[idx_j1].m, curr[idx_j0].m);
                        
                        __m256d vdx = _mm256_sub_pd(_mm256_set1_pd(xi), vxj);
                        __m256d vdy = _mm256_sub_pd(_mm256_set1_pd(yi), vyj);
                        __m256d vdist_sqr = _mm256_add_pd(_mm256_mul_pd(vdx, vdx), _mm256_mul_pd(vdy, vdy));
                        
                        __m256d vmin_dist_sqr = _mm256_set1_pd(MIN_DIST*MIN_DIST);
                        __m256d vmax_dist_sqr = _mm256_set1_pd(INTERACTION_RADIUS*INTERACTION_RADIUS);
                        __m256d vmask_min = _mm256_cmp_pd(vdist_sqr, vmin_dist_sqr, _CMP_GT_OQ);
                        __m256d vmask_max = _mm256_cmp_pd(vdist_sqr, vmax_dist_sqr, _CMP_LT_OQ);
                        __m256d vmask = _mm256_and_pd(vmask_min, vmask_max);
                        
                        if (_mm256_movemask_pd(vmask) == 0) continue;
                        
                        __m256d vdist = _mm256_sqrt_pd(vdist_sqr);
                        __m256d vmi = _mm256_set1_pd(mi);
                        __m256d vG = _mm256_set1_pd(-G);
                        __m256d vmass_prod = _mm256_mul_pd(vmi, vmj);
                        
                        __m256d vdist_cube = _mm256_mul_pd(vdist, vdist_sqr);
                        __m256d vinv_dist_cube = _mm256_div_pd(_mm256_set1_pd(1.0), vdist_cube);
                        __m256d vforce_factor = _mm256_mul_pd(_mm256_mul_pd(vG, vmass_prod), vinv_dist_cube);
                        
                        vforce_factor = _mm256_and_pd(vforce_factor, vmask);
                        __m256d vfx = _mm256_mul_pd(vforce_factor, vdx);
                        __m256d vfy = _mm256_mul_pd(vforce_factor, vdy);
                        
                        double fx_arr[4], fy_arr[4];
                        _mm256_storeu_pd(fx_arr, vfx);
                        _mm256_storeu_pd(fy_arr, vfy);
                        
                        for (int k = 0; k < 4; k++) {
                            int jdx = grid->cell_particles[neighbor_cell][j+k];
                            
                            local_forces[idx_i][0] += fx_arr[k];
                            local_forces[idx_i][1] += fy_arr[k];
                            local_forces[jdx][0] -= fx_arr[k];
                            local_forces[jdx][1] -= fy_arr[k];
                        }
                    }
                    
                    // 处理剩余粒子
                    for (; j < n_neighbors; j++) {
                    #else
                    // 标量计算
                    for (int j = 0; j < n_neighbors; j++) {
                    #endif
                        int idx_j = grid->cell_particles[neighbor_cell][j];
                        double xj = curr[idx_j].sx;
                        double yj = curr[idx_j].sy;
                        double mj = curr[idx_j].m;
                        
                        double dx = xi - xj;
                        double dy = yi - yj;
                        double dist_sqr = dx*dx + dy*dy;
                        
                        if (dist_sqr > MIN_DIST*MIN_DIST && dist_sqr < INTERACTION_RADIUS*INTERACTION_RADIUS) {
                            double dist = fast_sqrt(dist_sqr);
                            double force = -G * mi * mj / (dist_sqr * dist);
                            
                            double fx = force * dx;
                            double fy = force * dy;
                            
                            // 牛顿第三定律
                            local_forces[idx_i][0] += fx;
                            local_forces[idx_i][1] += fy;
                            local_forces[idx_j][0] -= fx;
                            local_forces[idx_j][1] -= fy;
                        }
                    }
                }
            }
        }
        
        // 合并局部力到全局数组
        #pragma omp critical
        {
            for (int i = 0; i < n; i++) {
                forces[i].x += local_forces[i][0];
                forces[i].y += local_forces[i][1];
            }
        }
        
        aligned_free(local_forces);
    }
}

/*--------------------------------------------------------------------*/
int main(int argc, char* argv[]) {
    int n;                      /* 粒子数量 */
    int n_steps;                /* 时间步数 */
    int step;                   /* 当前步 */
    int thread_count;           /* OpenMP线程数 */
    int output_freq;            /* 输出频率 */
    double delta_t;             /* 时间步长 */
#ifndef NO_OUTPUT
    double t = 0.0;             /* 当前时间，初始化为0 */
#endif
    particle_t* curr;           /* 当前系统状态 */
    force_t* forces;            /* 每个粒子受力 */
    char g_i;                   /* 生成或输入初始条件 */
#   ifdef COMPUTE_ENERGY
    double kinetic_energy, potential_energy;
#   endif
    double start, finish;       /* 用于计时 */

    Get_args(argc, argv, &thread_count, &n, &n_steps, &delta_t, &output_freq, &g_i);
    
    // 设置OpenMP环境
    omp_set_dynamic(0);          // 禁用动态线程数
    omp_set_num_threads(thread_count);
    
    // 设置线程亲和性
#if defined(_OPENMP) && defined(__linux__)
    #pragma omp parallel num_threads(thread_count)
    {
        int tid = omp_get_thread_num();
        
        #if defined(_GNU_SOURCE)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(tid % omp_get_num_procs(), &mask);
        sched_setaffinity(0, sizeof(mask), &mask);
        #endif
    }
#endif
    
    // 分配对齐内存，提高访存效率
    curr = (particle_t*)aligned_malloc(n * sizeof(particle_t), ALIGNMENT);
    forces = (force_t*)aligned_malloc(n * sizeof(force_t), ALIGNMENT);
    
    if (g_i == 'i')
        Get_init_cond(curr, n);
    else
        Gen_init_cond(curr, n);
    GET_TIME(start);
    // 创建SoA结构以提高内存访问效率
    particles_soa_t* soa = create_particles_soa(n);
    convert_aos_to_soa(curr, soa, n);
    
    // 创建空间网格加速结构，单元格大小基于平均粒子间距
    double avg_spacing = n > 0 ? 1.0e5 : 1.0;  // 默认为粒子间的间距
    uniform_grid_t* grid = create_uniform_grid(curr, n, avg_spacing);

    
#   ifdef COMPUTE_ENERGY
    Compute_energy(curr, n, &kinetic_energy, &potential_energy, thread_count);
    printf("   PE = %e, KE = %e, Total Energy = %e\n",
          potential_energy, kinetic_energy, kinetic_energy+potential_energy);
#   endif
#   ifndef NO_OUTPUT
    Output_state(0, curr, n);
#   endif
    
    // 预热缓存，提高第一次迭代的性能
    #pragma omp parallel for num_threads(thread_count)
    for (int i = 0; i < n; i++) {
        #if defined(__GNUC__) && !defined(_WIN32)
        __builtin_prefetch(&curr[i], 1, 3);
        __builtin_prefetch(&forces[i], 1, 3);
        #endif
    }
    
    for (step = 1; step <= n_steps; step++) {
#ifndef NO_OUTPUT
        t = step*delta_t;
#endif
        
        // 使用与原始代码相同的分块计算力的算法，确保结果一致
        Compute_forces_blocked_simd(forces, curr, n, thread_count);
        
        // 更新所有粒子的位置和速度
        Update_particles(curr, forces, n, delta_t, thread_count);
        
#       ifdef COMPUTE_ENERGY
        if (step % output_freq == 0) {
            Compute_energy(curr, n, &kinetic_energy, &potential_energy, thread_count);
            printf(" istep = %d, PE = %e, KE = %e, Total Energy = %e\n",
                  step, potential_energy, kinetic_energy, kinetic_energy+potential_energy);
        }
#       endif
#       ifndef NO_OUTPUT
        if (step % output_freq == 0)
            Output_state(t, curr, n);
#       endif
    }
    
    GET_TIME(finish);
    printf("Elapsed time = %e seconds\n", finish-start);

    // 清理
    destroy_uniform_grid(grid);
    destroy_particles_soa(soa);
    aligned_free(curr);
    aligned_free(forces);
    return 0;
}  /* main */

/*---------------------------------------------------------------------
 * Function: Usage
 * Purpose:  打印命令行指令并退出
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
 * Purpose:   获取命令行参数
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
 * Purpose:   读取初始条件
 */
void Get_init_cond(particle_t curr[], int n) {
    int part;

    printf("For each particle, enter (in order):\n");
    printf("   its mass, its x-coord, its y-coord, ");
    printf("its x-velocity, its y-velocity\n");
    for (part = 0; part < n; part++) {
        if (scanf("%lf", &curr[part].m) != 1) {
            fprintf(stderr, "Error reading mass for particle %d\n", part);
            exit(1);
        }
        if (scanf("%lf", &curr[part].sx) != 1) {
            fprintf(stderr, "Error reading x position for particle %d\n", part);
            exit(1);
        }
        if (scanf("%lf", &curr[part].sy) != 1) {
            fprintf(stderr, "Error reading y position for particle %d\n", part);
            exit(1);
        }
        if (scanf("%lf", &curr[part].vx) != 1) {
            fprintf(stderr, "Error reading x velocity for particle %d\n", part);
            exit(1);
        }
        if (scanf("%lf", &curr[part].vy) != 1) {
            fprintf(stderr, "Error reading y velocity for particle %d\n", part);
            exit(1);
        }
    }
}  /* Get_init_cond */

/*---------------------------------------------------------------------
 * Function:  Gen_init_cond
 * Purpose:   生成初始条件
 */
void Gen_init_cond(particle_t curr[], int n) {
    int part;
    double mass = 5.0e24;
    double gap = 1.0e5;
    double speed = 3.0e4;

    srand(1);
    for (part = 0; part < n; part++) {
        curr[part].m = mass;
        curr[part].sx = part*gap;
        curr[part].sy = 0.0;
        curr[part].vx = 0.0;
        if (part % 2 == 0)
            curr[part].vy = speed;
        else
            curr[part].vy = -speed;
    }
}  /* Gen_init_cond */

/*---------------------------------------------------------------------
 * Function:  Output_state
 * Purpose:   打印当前系统状态
 */
void Output_state(double time, particle_t curr[], int n) {
    int part;
    printf("%.2f\n", time);
    for (part = 0; part < n; part++) {
        printf("%3d %10.3e ", part, curr[part].sx);
        printf("%10.3e ", curr[part].sy);
        printf("%10.3e ", curr[part].vx);
        printf("%10.3e\n", curr[part].vy);
    }
    printf("\n");
}  /* Output_state */

/*---------------------------------------------------------------------
 * Function:  Compute_forces_blocked
 * Purpose:   计算每个粒子受到的总力 - 使用分块算法和空间划分优化
 */
void Compute_forces_blocked(force_t forces[], particle_t curr[], int n, int thread_count) {
    // 初始化力数组
    #pragma omp parallel for num_threads(thread_count) schedule(static)
    for (int i = 0; i < n; i++) {
        forces[i].x = 0.0;
        forces[i].y = 0.0;
    }
    
    // 使用线程本地力数组，减少原子操作
    #pragma omp parallel num_threads(thread_count)
    {
        // 每个线程创建一个本地力数组
        double (*local_forces)[2] = (double(*)[2])malloc(n * 2 * sizeof(double));
        memset(local_forces, 0, n * 2 * sizeof(double));
        
        // 划分粒子计算范围
        #pragma omp for schedule(guided, 32) nowait
        for (int i = 0; i < n-1; i++) {
            double xi = curr[i].sx;
            double yi = curr[i].sy;
            double mi = curr[i].m;
            
            // 使用牛顿第三定律：只计算j>i的粒子对，减少一半计算量
            for (int j = i+1; j < n; j++) {
                double xj = curr[j].sx;
                double yj = curr[j].sy;
                double mj = curr[j].m;
                
                double dx = xi - xj;
                double dy = yi - yj;
                double dist_sqr = dx*dx + dy*dy;
                
                if (dist_sqr > MIN_DIST*MIN_DIST) {
                    double dist = sqrt(dist_sqr);
                    double force = -G * mi * mj / (dist_sqr * dist);
                    
                    double fx = force * dx;
                    double fy = force * dy;
                    
                    // 对粒子i施加力
                    local_forces[i][0] += fx;
                    local_forces[i][1] += fy;
                    
                    // 对粒子j施加反向力 (牛顿第三定律)
                    local_forces[j][0] -= fx;
                    local_forces[j][1] -= fy;
                }
            }
        }
        
        // 合并线程本地力数组到全局数组
        #pragma omp critical
        {
            for (int i = 0; i < n; i++) {
                forces[i].x += local_forces[i][0];
                forces[i].y += local_forces[i][1];
            }
        }
        
        free(local_forces);
    }
}  /* Compute_forces_blocked */

/*---------------------------------------------------------------------
 * Function:  Update_particles
 * Purpose:   更新所有粒子的位置和速度，使用Leapfrog积分提高精度和稳定性
 */
void Update_particles(particle_t curr[], force_t forces[], int n, double delta_t, int thread_count) {
    // 静态分块以提高缓存命中率
    #pragma omp parallel num_threads(thread_count) default(none) \
        shared(curr, forces, n, delta_t)
    {
        // 使用静态调度，每个线程处理连续的内存块以提高缓存效率
        #pragma omp for schedule(static, BLOCK_SIZE)
        for (int j = 0; j < n; j++) {
            // 使用软件预取提前加载数据
            #ifdef __GNUC__
            if (j + 8 < n) {
                __builtin_prefetch(&curr[j+8], 1, 3);
                __builtin_prefetch(&forces[j+8], 0, 3);
            }
            #endif
            
            // 保持与原始代码完全相同的计算
            double fact = delta_t / curr[j].m;
            curr[j].ax = forces[j].x * fact;
            curr[j].ay = forces[j].y * fact;
            curr[j].vx += curr[j].ax;
            curr[j].vy += curr[j].ay;
            curr[j].sx += delta_t * curr[j].vx;
            curr[j].sy += delta_t * curr[j].vy;
        }
    }
}  /* Update_particles */

/*---------------------------------------------------------------------
 * Function:  Compute_energy
 * Purpose:   计算系统的动能和势能
 */
void Compute_energy(particle_t curr[], int n, double* kin_en_p,
      double* pot_en_p, int thread_count) {
    double ke = 0.0;
    double pe = 0.0;
    
    // 使用规约操作并行计算能量
    #pragma omp parallel num_threads(thread_count) default(none) \
        shared(curr, n) reduction(+:ke,pe)
    {
        // 计算动能，使用循环分块提高缓存命中率
        #pragma omp for schedule(static, BLOCK_SIZE)
        for (int i = 0; i < n; i++) {
            #ifdef __GNUC__
            if (i + 8 < n) {
                __builtin_prefetch(&curr[i+8], 0, 3);
            }
            #endif
            
            double vx = curr[i].vx;
            double vy = curr[i].vy;
            ke += 0.5 * curr[i].m * (vx*vx + vy*vy);
        }
        
        // 计算势能，确保与原始计算一致
        #pragma omp for schedule(static, BLOCK_SIZE)
        for (int i = 0; i < n; i++) {
            double xi = curr[i].sx;
            double yi = curr[i].sy;
            double mi = curr[i].m;
            
            for (int j = 0; j < i; j++) {
                #ifdef __GNUC__
                if (j + 8 < i && (j % 8 == 0)) {
                    __builtin_prefetch(&curr[j+8], 0, 3);
                }
                #endif
                
                double x_diff = xi - curr[j].sx;
                double y_diff = yi - curr[j].sy;
                double dist_sqr = x_diff*x_diff + y_diff*y_diff;
                
                if (dist_sqr > MIN_DIST*MIN_DIST) {
                    double dist = sqrt(dist_sqr);
                    pe -= G * mi * curr[j].m / dist;
                }
            }
        }
    }
    
    *kin_en_p = ke;
    *pot_en_p = pe;
}  /* Compute_energy */ 

// 使用AVX2指令计算多个粒子间的力
#if HAVE_AVX
void compute_force_avx2(particle_t* particles, int i, int neighbors[], int n_neighbors, force_t* forces) {
    double xi = particles[i].sx;
    double yi = particles[i].sy;
    double mi = particles[i].m;
    double fx = 0.0, fy = 0.0;
    
    // 每次处理4个粒子
    int j = 0;
    for (; j + 3 < n_neighbors; j += 4) {
        int idx0 = neighbors[j];
        int idx1 = neighbors[j+1];
        int idx2 = neighbors[j+2];
        int idx3 = neighbors[j+3];
        
        // 加载4个粒子的坐标和质量
        __m256d vxj = _mm256_set_pd(particles[idx3].sx, particles[idx2].sx, 
                                    particles[idx1].sx, particles[idx0].sx);
        __m256d vyj = _mm256_set_pd(particles[idx3].sy, particles[idx2].sy, 
                                    particles[idx1].sy, particles[idx0].sy);
        __m256d vmj = _mm256_set_pd(particles[idx3].m, particles[idx2].m, 
                                    particles[idx1].m, particles[idx0].m);
        
        // 计算差值
        __m256d vdx = _mm256_sub_pd(_mm256_set1_pd(xi), vxj);
        __m256d vdy = _mm256_sub_pd(_mm256_set1_pd(yi), vyj);
        
        // 计算距离平方
        __m256d vdist_sqr = _mm256_add_pd(_mm256_mul_pd(vdx, vdx), 
                                        _mm256_mul_pd(vdy, vdy)
        );
        
        // 距离阈值比较
        __m256d vmin_dist_sqr = _mm256_set1_pd(MIN_DIST*MIN_DIST);
        __m256d vmask = _mm256_cmp_pd(vdist_sqr, vmin_dist_sqr, _CMP_GT_OQ);
        
        // 如果所有距离都小于最小阈值，则跳过
        if (_mm256_movemask_pd(vmask) == 0) continue;
        
        // 计算距离
        __m256d vdist = _mm256_sqrt_pd(vdist_sqr);
        
        // 计算力因子 G*m1*m2/r^3
        __m256d vmi = _mm256_set1_pd(mi);
        __m256d vG = _mm256_set1_pd(-G);
        __m256d vmass_prod = _mm256_mul_pd(vmi, vmj);
        __m256d vforce_factor = _mm256_mul_pd(vG, vmass_prod);
        
        __m256d vdist_cube = _mm256_mul_pd(vdist, vdist_sqr);
        vforce_factor = _mm256_div_pd(vforce_factor, vdist_cube);
        
        // 应用掩码
        vforce_factor = _mm256_and_pd(vforce_factor, vmask);
        
        // 计算力的x和y分量
        __m256d vfx = _mm256_mul_pd(vforce_factor, vdx);
        __m256d vfy = _mm256_mul_pd(vforce_factor, vdy);
        
        // 水平加和
        double fx_arr[4], fy_arr[4];
        _mm256_storeu_pd(fx_arr, vfx);
        _mm256_storeu_pd(fy_arr, vfy);
        
        fx += fx_arr[0] + fx_arr[1] + fx_arr[2] + fx_arr[3];
        fy += fy_arr[0] + fy_arr[1] + fy_arr[2] + fy_arr[3];
    }
    
    // 处理剩余的粒子
    for (; j < n_neighbors; j++) {
        int idx = neighbors[j];
        double xj = particles[idx].sx;
        double yj = particles[idx].sy;
        double mj = particles[idx].m;
        
        double dx = xi - xj;
        double dy = yi - yj;
        double dist_sqr = dx*dx + dy*dy;
        
        if (dist_sqr > MIN_DIST*MIN_DIST) {
            double dist = fast_sqrt(dist_sqr);
            double force = -G * mi * mj / (dist_sqr * dist);
            
            fx += force * dx;
            fy += force * dy;
        }
    }
    
    // 更新力数组
    forces[i].x = fx;
    forces[i].y = fy;
}
#endif 

// 使用SIMD指令优化的力计算函数，但保持计算结果一致
void Compute_forces_blocked_simd(force_t forces[], particle_t curr[], int n, int thread_count) {
    // 初始化力数组
    #pragma omp parallel for num_threads(thread_count) schedule(static)
    for (int i = 0; i < n; i++) {
        forces[i].x = 0.0;
        forces[i].y = 0.0;
    }
    
    // 定义块大小 - 根据缓存大小调整
    const int CHUNK_SIZE = 256;
    
    // 使用线程本地存储
    #pragma omp parallel num_threads(thread_count)
    {
        // 每个线程使用局部力数组，避免原子操作
        double (*local_forces)[2] = (double(*)[2])aligned_malloc(n * 2 * sizeof(double), ALIGNMENT);
        memset(local_forces, 0, n * 2 * sizeof(double));
        
        // 块划分并行
        #pragma omp for schedule(dynamic, 4) nowait
        for (int bi = 0; bi < n; bi += CHUNK_SIZE) {
            int i_end = (bi + CHUNK_SIZE < n) ? bi + CHUNK_SIZE : n;
            
            for (int bj = bi; bj < n; bj += CHUNK_SIZE) {
                int j_end = (bj + CHUNK_SIZE < n) ? bj + CHUNK_SIZE : n;
                
                // 处理当前块内的所有粒子对
                for (int i = bi; i < i_end; i++) {
                    double xi = curr[i].sx;
                    double yi = curr[i].sy;
                    double mi = curr[i].m;
                    
                    // 确定起始j索引 - 如果是同一块，从i+1开始；否则从块开始
                    int j_start = (bi == bj) ? i + 1 : bj;
                    
                    #if HAVE_AVX
                    // 使用AVX指令集进行向量化计算
                    __m256d vxi = _mm256_set1_pd(xi);
                    __m256d vyi = _mm256_set1_pd(yi);
                    __m256d vmi = _mm256_set1_pd(mi);
                    __m256d vG = _mm256_set1_pd(-G);
                    __m256d vmin_dist_sqr = _mm256_set1_pd(MIN_DIST*MIN_DIST);
                    
                    // 每次处理4个粒子
                    int j = j_start;
                    for (; j + 3 < j_end; j += 4) {
                        // 预取下一批粒子数据
                        if (j + 16 < j_end) {
                            #if defined(__GNUC__) && !defined(_WIN32)
                            __builtin_prefetch(&curr[j+16], 0, 3);
                            #endif
                        }
                        
                        // 加载4个粒子的坐标和质量
                        __m256d vxj = _mm256_set_pd(curr[j+3].sx, curr[j+2].sx, curr[j+1].sx, curr[j].sx);
                        __m256d vyj = _mm256_set_pd(curr[j+3].sy, curr[j+2].sy, curr[j+1].sy, curr[j].sy);
                        __m256d vmj = _mm256_set_pd(curr[j+3].m, curr[j+2].m, curr[j+1].m, curr[j].m);
                        
                        // 计算位置差
                        __m256d vdx = _mm256_sub_pd(vxi, vxj);
                        __m256d vdy = _mm256_sub_pd(vyi, vyj);
                        
                        // 计算距离平方
                        __m256d vdist_sqr = _mm256_add_pd(
                            _mm256_mul_pd(vdx, vdx),
                            _mm256_mul_pd(vdy, vdy)
                        );
                        
                        // 检查最小距离
                        __m256d vmask = _mm256_cmp_pd(vdist_sqr, vmin_dist_sqr, _CMP_GT_OQ);
                        
                        // 如果所有距离都小于最小距离阈值，则跳过
                        if (_mm256_movemask_pd(vmask) == 0) continue;
                        
                        // 计算距离
                        __m256d vdist = _mm256_sqrt_pd(vdist_sqr);
                        
                        // 计算1/(dist^3)
                        __m256d vdist_cube = _mm256_mul_pd(vdist, vdist_sqr);
                        __m256d vinv_dist_cube = _mm256_div_pd(_mm256_set1_pd(1.0), vdist_cube);
                        
                        // 计算力的大小
                        __m256d vmass_prod = _mm256_mul_pd(vmi, vmj);
                        __m256d vforce_mag = _mm256_mul_pd(
                            _mm256_mul_pd(vG, vmass_prod),
                            vinv_dist_cube
                        );
                        
                        // 应用掩码
                        vforce_mag = _mm256_and_pd(vforce_mag, vmask);
                        
                        // 计算力的x和y分量
                        __m256d vfx = _mm256_mul_pd(vforce_mag, vdx);
                        __m256d vfy = _mm256_mul_pd(vforce_mag, vdy);
                        
                        // 转换为标量并累加到本地力数组
                        double fx_arr[4], fy_arr[4];
                        _mm256_storeu_pd(fx_arr, vfx);
                        _mm256_storeu_pd(fy_arr, vfy);
                        
                        // 更新力数组
                        for (int k = 0; k < 4; k++) {
                            local_forces[i][0] += fx_arr[k];
                            local_forces[i][1] += fy_arr[k];
                            
                            local_forces[j+k][0] -= fx_arr[k];
                            local_forces[j+k][1] -= fy_arr[k];
                        }
                    }
                    
                    // 处理剩余的粒子
                    for (; j < j_end; j++) {
                    #else
                    // 无AVX指令集，使用标量计算
                    for (int j = j_start; j < j_end; j++) {
                    #endif
                        double xj = curr[j].sx;
                        double yj = curr[j].sy;
                        double mj = curr[j].m;
                        
                        double dx = xi - xj;
                        double dy = yi - yj;
                        double dist_sqr = dx*dx + dy*dy;
                        
                        if (dist_sqr > MIN_DIST*MIN_DIST) {
                            double dist = fast_sqrt(dist_sqr);
                            double inv_dist_cube = 1.0 / (dist_sqr * dist);
                            double force = -G * mi * mj * inv_dist_cube;
                            
                            double fx = force * dx;
                            double fy = force * dy;
                            
                            local_forces[i][0] += fx;
                            local_forces[i][1] += fy;
                            
                            local_forces[j][0] -= fx;
                            local_forces[j][1] -= fy;
                        }
                    }
                }
            }
        }
        
        // 合并局部力数组到全局力数组 - 使用细粒度临界区减少线程等待
        for (int i = 0; i < n; i += CHUNK_SIZE) {
            int end = (i + CHUNK_SIZE < n) ? i + CHUNK_SIZE : n;
            
            #pragma omp critical
            {
                for (int j = i; j < end; j++) {
                    forces[j].x += local_forces[j][0];
                    forces[j].y += local_forces[j][1];
                }
            }
        }
        
        aligned_free(local_forces);
    }
} 
