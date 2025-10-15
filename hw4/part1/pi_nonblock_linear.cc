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

    // TODO: init MPI
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    init_rand(world_rank);
    long long int tosses_per_process = tosses / world_size;
    long long int total_number_in_circle = 0;
    long long int recv_number_in_circle[world_size];

    if (world_rank > 0)
    {
        // TODO: handle workers
        long long int number_in_circle = 0;
        double x, y, distance_squared;
        for (long long int toss = 0; toss < tosses_per_process; toss++)
        {
            x = double(fastrand()) / 2147483648;
            y = double(fastrand()) / 2147483648;
            distance_squared = x * x + y * y;
            if (distance_squared <= 1)
                number_in_circle++;
        }
        // printf("rank %d: %lld / %lld\n", world_rank, number_in_circle, tosses_per_process);
        MPI_Send(&number_in_circle, 1, MPI_LONG_LONG_INT, 0, 0, MPI_COMM_WORLD);
    }
    else if (world_rank == 0)
    {
        // TODO: non-blocking MPI communication.
        // Use MPI_Irecv, MPI_Wait or MPI_Waitall.
        double x, y, distance_squared;
        for (long long int toss = 0; toss < tosses_per_process; toss++)
        {
            x = double(fastrand()) / 2147483648;
            y = double(fastrand()) / 2147483648;
            distance_squared = x * x + y * y;
            if (distance_squared <= 1)
                total_number_in_circle++;
        }
        // printf("rank %d: %lld / %lld\n", world_rank, total_number_in_circle, tosses_per_process);

        MPI_Request requests[world_size];
        MPI_Status statuses[world_size];
        for (int rank = 1; rank < world_size; rank++)
        {
            MPI_Irecv(&recv_number_in_circle[rank], 1, MPI_LONG_LONG_INT, rank, 0, MPI_COMM_WORLD, &requests[rank]);
        }

        MPI_Waitall(world_size - 1, requests + 1, statuses + 1);
    }

    if (world_rank == 0)
    {
        // TODO: process PI result
        // printf("total_number_in_circle: %lld / %lld\n", total_number_in_circle, tosses_per_process * world_size);
        for (int rank = 1; rank < world_size; rank++)
        {
            total_number_in_circle += recv_number_in_circle[rank];
        }
        pi_result = 4 * (double)total_number_in_circle / ((double)tosses);

        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }

    MPI_Finalize();
    return 0;
}
