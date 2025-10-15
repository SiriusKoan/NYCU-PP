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

    // TODO: MPI init
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    init_rand(world_rank);
    long long int tosses_per_process = tosses / world_size;
    long long int total_number_in_circle[world_size];
    long long int number_in_circle = 0;

    // TODO: use MPI_Gather
    for (long long int toss = 0; toss < tosses_per_process; toss++)
    {
        double x = double(fastrand()) / 2147483648;
        double y = double(fastrand()) / 2147483648;
        double distance_squared = x * x + y * y;
        if (distance_squared <= 1)
        {
            number_in_circle++;
        }
    }
    MPI_Gather(&number_in_circle, 1, MPI_LONG_LONG_INT, total_number_in_circle, 1, MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD);

    if (world_rank == 0)
    {
        // TODO: PI result
        long long int sum = 0;
        for (int i = 0; i < world_size; i++)
        {
            sum += total_number_in_circle[i];
        }
        pi_result = double(sum) / tosses * 4;

        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }
    
    MPI_Finalize();
    return 0;
}
