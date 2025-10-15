#include <mpi.h>

int rank, world_size;
int start_row, end_row;
// char processor_name[MPI_MAX_PROCESSOR_NAME];

void init_mpi() {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    // fprintf(stderr, "MPI init: rank = %d, world_size = %d\n", rank, world_size);
    // MPI_Get_processor_name(processor_name, &world_size);
    // fprintf(stderr, "MPI init: processor_name = %s\n", processor_name);
}

// broadcast n, m, l and matrices
void distribute_data(int **a_mat_ptr, int **b_mat_ptr, int n, int m, int l) {
    for (int i = 1; i < world_size; i++) {
        int partition = n / world_size;
        int start_row = i * partition;
        int end_row;
        if (i == world_size - 1) {
            end_row = n;
        }
        else {
            end_row = (i + 1) * partition;
        }
        // int rows = end_row - start_row;
        MPI_Send(&n, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
        // MPI_Send(&rows, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
        MPI_Send(&m, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
        MPI_Send(&l, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
        MPI_Send(&start_row, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
        MPI_Send(&end_row, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
        // MPI_Send(*a_mat_ptr + start_row * rows, n * rows, MPI_INT, i, 0, MPI_COMM_WORLD);
        MPI_Send(*a_mat_ptr, n * m, MPI_INT, i, 0, MPI_COMM_WORLD);
        MPI_Send(*b_mat_ptr, m * l, MPI_INT, i, 0, MPI_COMM_WORLD);
        fprintf(stderr, "rank %d sent to rank %d: %d to %d\n", rank, i, start_row, end_row - 1);
    }
}

void receive_data(int **a_mat_ptr, int **b_mat_ptr, int *n_ptr, int *m_ptr, int *l_ptr, int *start_row_ptr, int *end_row_ptr) {
    MPI_Recv(n_ptr, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(m_ptr, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(l_ptr, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(start_row_ptr, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(end_row_ptr, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    *a_mat_ptr = (int *)malloc(sizeof(int) * (*n_ptr) * (*m_ptr));
    *b_mat_ptr = (int *)malloc(sizeof(int) * (*m_ptr) * (*l_ptr));
    MPI_Recv(*a_mat_ptr, (*n_ptr) * (*m_ptr), MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(*b_mat_ptr, (*m_ptr) * (*l_ptr), MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // fprintf(stderr, "rank %d received\n");
}

void construct_matrices(int *n_ptr, int *m_ptr, int *l_ptr, int **a_mat_ptr, int **b_mat_ptr) {
    // get MPI info
    init_mpi();
    // read matrices
    if (rank == 0) {
        scanf("%d %d %d", n_ptr, m_ptr, l_ptr);
        *a_mat_ptr = (int *)malloc(sizeof(int) * (*n_ptr) * (*m_ptr));
        *b_mat_ptr = (int *)malloc(sizeof(int) * (*m_ptr) * (*l_ptr));
        // n by m matrix A
        // fprintf(stderr, "A: %dx%d\n", *n_ptr, *m_ptr);
        for (int i = 0; i < *n_ptr; i++) {
            for (int j = 0; j < *m_ptr; j++) {
                scanf("%d", *a_mat_ptr + i * (*m_ptr) + j);
            }
        }
        // m by l matrix B
        // fprintf(stderr, "B: %dx%d\n", *m_ptr, *l_ptr);
        for (int i = 0; i < *m_ptr; i++) {
            for (int j = 0; j < *l_ptr; j++) {
                scanf("%d", *b_mat_ptr + i * (*l_ptr) + j);
            }
        }
    }
    // sync data
    if (rank == 0) {
        // distribute data
        distribute_data(a_mat_ptr, b_mat_ptr, *n_ptr, *m_ptr, *l_ptr);
    }
    else {
        // receive data
        receive_data(a_mat_ptr, b_mat_ptr, n_ptr, m_ptr, l_ptr, &start_row, &end_row);
    }
}

void matrix_multiply(const int n, const int m, const int l, const int *a_mat, const int *b_mat) {
    int partition = n / world_size;
    int start_row = rank * partition;
    int end_row;
    if (rank == world_size - 1) {
        end_row = n;
    }
    else {
        end_row = (rank + 1) * partition;
    }
    fprintf(stderr, "rank %d: %d to %d\n", rank, start_row, end_row - 1);
    int *c_mat = (int *)malloc(sizeof(int) * n * l);
    for (int i = start_row; i < end_row; i++) {
        for (int j = 0; j < l; j++) {
            c_mat[i * l + j] = 0;
            for (int k = 0; k < m; k++) {
                c_mat[i * l + j] += a_mat[i * m + k] * b_mat[k * l + j];
            }
        }
    }
    if (rank == 0) {
        for (int i = 1; i < world_size; i++) {
            fprintf(stderr, "Expected size from %d: %d\n", i, (i == world_size - 1 ? n - i * partition : partition) * l);
            MPI_Recv(c_mat + i * partition * l, (i == world_size - 1 ? n - i * partition : partition) * l, MPI_INT, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // fprintf(stderr, "Received from rank %d\n", rank, i);
        }
        // fprintf(stderr, "Constructing matrix C: %dx%d\n", n, l);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < l; j++) {
                printf("%d ", c_mat[i * l + j]);
            }
            printf("\n");
        }
    }
    else {
        fprintf(stderr, "rank %d send size: %d=%dx%d\n", rank, (end_row - start_row) * l, end_row - start_row, l);
        MPI_Send(c_mat + start_row * l, (end_row - start_row) * l, MPI_INT, 0, 0, MPI_COMM_WORLD);
    }
    free(c_mat);
}

void destruct_matrices(int *a_mat, int *b_mat) {
    if (rank == 0) {
        free(a_mat);
        free(b_mat);
    }
}