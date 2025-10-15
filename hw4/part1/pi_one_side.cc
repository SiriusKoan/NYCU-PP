#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/types.h>
#include <unistd.h>

#define ll long long int

ll x, y, z;

void init_rand(int rank) {
    x = time(NULL) / 2 + rank;
}

int32_t fastrand() {
    // https://stackoverflow.com/questions/1046714/what-is-a-good-rand_om-number-generator-for-a-game
    ll t;
    x ^= x << 16;
    x ^= x >> 5;
    x ^= x << 1;
    t = x;
    x = y;
    y = z;
    z = t ^ x ^ y;
    return z & 0x7fffffff;
}

int main(int argc, char **argv)
{
    // --- DON'T TOUCH ---
    MPI_Init(&argc, &argv);
    double start_time = MPI_Wtime();
    double pi_result;
    long long int tosses = atoi(argv[1]);
    int world_rank, world_size;
    // ---

    MPI_Win win;

    // TODO: MPI init
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    init_rand(world_rank);
    long long int tosses_per_process = tosses / world_size;
    long long int number_in_circle[world_size];
    long long int total_number_in_circle = 0;
    long long int N = 0;

    
    // printf("rank %d: %lld / %lld\n", world_rank, N, tosses_per_process);

    if (world_rank == 0)
    {
        // Master
        // MPI_Alloc_mem(sizeof(long long int) * world_size, MPI_INFO_NULL, number_in_circle);
        // number_in_circle[0] = N;
        // MPI_Win_create(number_in_circle, sizeof(long long int) * world_size, sizeof(long long int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);
        long long int tmp = 0;
        for (long long int toss = 0; toss < tosses_per_process; toss++)
        {
            double x = double(fastrand()) / 2147483648;
            double y = double(fastrand()) / 2147483648;
            double distance_squared = x * x + y * y;
            if (distance_squared <= 1)
            {
                tmp++;
                // total_number_in_circle++;
            }
        }
        MPI_Alloc_mem(sizeof(long long int), MPI_INFO_NULL, &total_number_in_circle);
        total_number_in_circle = tmp;
        MPI_Win_create(&total_number_in_circle, sizeof(long long int), sizeof(long long int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);
    }
    else
    {
        // Workers
        long long int tmp = 0;
        for (long long int toss = 0; toss < tosses_per_process; toss++)
        {
            double x = double(fastrand()) / 2147483648;
            double y = double(fastrand()) / 2147483648;
            double distance_squared = x * x + y * y;
            if (distance_squared <= 1)
            {
                tmp++;
            }
        }

        MPI_Win_create(NULL, 0, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &win);

        MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 0, 0, win);
        MPI_Accumulate(&tmp, 1, MPI_LONG_LONG_INT, 0, 0, 1, MPI_LONG_LONG_INT, MPI_SUM, win);
        MPI_Win_unlock(0, win);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    /*
    if (world_rank == 0) {
        for (int i = 0; i < world_size; i++)
        {
            MPI_Win_lock(MPI_LOCK_EXCLUSIVE, i, 0, win);
            MPI_Get(&number_in_circle[i], 1, MPI_LONG_LONG_INT, i, 0, 1, MPI_LONG_LONG_INT, win);
            MPI_Win_unlock(i, win);
        }
    }
    */
    MPI_Win_free(&win);

    if (world_rank == 0)
    {
        // TODO: handle PI result
        pi_result = double(total_number_in_circle) / tosses * 4;

        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }
    
    MPI_Finalize();
    return 0;
}