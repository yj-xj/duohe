#!/bin/bash

# 编译所有程序
make clean
make all

# 测试参数
THREADS=(1 2 4 8 16)  # 线程数量
PARTICLES=10000       # 粒子数量
TIMESTEPS=10          # 时间步数
TIMESTEP=0.01         # 时间步长
OUTPUT_FREQ=1         # 输出频率
GEN_INIT="g"          # 使用自动生成的初始条件

echo "====== N体问题性能测试 ======"
echo

# 测试串行版本
echo "*** 测试串行版本 ***"
./nbody_basic $PARTICLES $TIMESTEPS $TIMESTEP $OUTPUT_FREQ $GEN_INIT
echo

# 测试基本OpenMP并行版本
echo "*** 测试基本OpenMP并行版本 ***"
for t in ${THREADS[@]}; do
    echo "线程数: $t"
    ./omp_nbody_basic $t $PARTICLES $TIMESTEPS $TIMESTEP $OUTPUT_FREQ $GEN_INIT
done
echo

# 测试优化OpenMP并行版本
echo "*** 测试优化OpenMP并行版本 ***"
for t in ${THREADS[@]}; do
    echo "线程数: $t"
    ./omp_nbody_opt $t $PARTICLES $TIMESTEPS $TIMESTEP $OUTPUT_FREQ $GEN_INIT
done
echo

echo "====== 测试完成 ======" 