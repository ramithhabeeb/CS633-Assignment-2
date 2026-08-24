#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * CS633 Assignment 2
 *
 * 3D domain decomposition with d-point stencil, halo exchange,
 * and isovalue edge-crossing count.
 *
 * Data layout: We use "extended" arrays of size (nx+2h)*(ny+2h)*(nz+2h)
 * per field. The actual data sits in the middle, surrounded by ghost cells
 * on each face. After halo exchange, neighbor data is unpacked into the
 * ghost cells so stencil access is just direct array indexing.
 *
 * Optimizations:
 * - Non-blocking MPI (Isend/Irecv) for halo exchange
 * - Interior stencil overlapped with communication (interior points
 *   don't need ghost cells, so we compute them while halos are in flight)
 * - The first stencil is done before the main loop so that each loop
 *   iteration only needs one halo exchange (reused for both isovalue
 *   counting and the boundary stencil)
 *
 * Input: d ppn px py pz nx ny nz T seed F isovalue
 * Output: T lines of F isovalue counts, then the time
 */

// globals so helper functions can access grid info without long param lists
int nx, ny, nz, px, py, pz, h;
int enx, eny, enz; // extended grid size (with ghost cells)
int F, arrSize, extSize;
int myrank;
int has_left, has_right, has_down, has_up, has_back, has_front;
int left, right, down, up, back, front;
int face_x, face_y, face_z;

// halo send/recv buffers (flat, all F fields packed contiguously)
double *send_left, *send_right, *recv_left, *recv_right;
double *send_down, *send_up, *recv_down, *recv_up;
double *send_back, *send_front, *recv_back, *recv_front;

// converts local coordinates (x,y,z) to index in the extended array.
// the h offset means local (0,0,0) maps to position (h,h,h) in memory,
// and we can pass negative coords to access ghost cells on the left/down/back.
int get_idx(int x, int y, int z) {
    return (z + h) * eny * enx + (y + h) * enx + (x + h);
}

// pack h layers in the x-direction starting from x=x_start into buf
void pack_x(double *field, double *buf, int x_start) {
    int i = 0;
    for (int dh = 0; dh < h; dh++)
        for (int z = 0; z < nz; z++)
            for (int y = 0; y < ny; y++)
                buf[i++] = field[get_idx(x_start + dh, y, z)];
}

// same but for y-direction face
void pack_y(double *field, double *buf, int y_start) {
    int i = 0;
    for (int dh = 0; dh < h; dh++)
        for (int z = 0; z < nz; z++)
            for (int x = 0; x < nx; x++)
                buf[i++] = field[get_idx(x, y_start + dh, z)];
}

// same but for z-direction face
void pack_z(double *field, double *buf, int z_start) {
    int i = 0;
    for (int dh = 0; dh < h; dh++)
        for (int y = 0; y < ny; y++)
            for (int x = 0; x < nx; x++)
                buf[i++] = field[get_idx(x, y, z_start + dh)];
}

// packs boundary faces of all fields into send buffers, then posts
// non-blocking receives and sends. returns the number of active requests.
// tags: recv tag X matches the send tag X from the opposite neighbor,
// e.g. we recv from left with tag 0, left sends to us (its right) with tag 0.
int do_halo_exchange(double **data, MPI_Request *reqs) {
    int nreq = 0;
    // pack each field's face data into send buffers
    for (int f = 0; f < F; f++) {
        if (has_left) pack_x(data[f], send_left + f * face_x, 0);
        if (has_right) pack_x(data[f], send_right + f * face_x, nx - h);
        if (has_down) pack_y(data[f], send_down + f * face_y, 0);
        if (has_up) pack_y(data[f], send_up + f * face_y, ny - h);
        if (has_back) pack_z(data[f], send_back + f * face_z, 0);
        if (has_front) pack_z(data[f], send_front + f * face_z, nz - h);
    }
    // post receives before sends for better overlap
    if (has_left) MPI_Irecv(recv_left, F*face_x, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_right) MPI_Irecv(recv_right, F*face_x, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_down) MPI_Irecv(recv_down, F*face_y, MPI_DOUBLE, down, 2, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_up) MPI_Irecv(recv_up, F*face_y, MPI_DOUBLE, up, 3, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_back) MPI_Irecv(recv_back, F*face_z, MPI_DOUBLE, back, 4, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_front) MPI_Irecv(recv_front, F*face_z, MPI_DOUBLE, front, 5, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_left) MPI_Isend(send_left, F*face_x, MPI_DOUBLE, left, 1, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_right) MPI_Isend(send_right, F*face_x, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_down) MPI_Isend(send_down, F*face_y, MPI_DOUBLE, down, 3, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_up) MPI_Isend(send_up, F*face_y, MPI_DOUBLE, up, 2, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_back) MPI_Isend(send_back, F*face_z, MPI_DOUBLE, back, 5, MPI_COMM_WORLD, &reqs[nreq++]);
    if (has_front) MPI_Isend(send_front, F*face_z, MPI_DOUBLE, front, 4, MPI_COMM_WORLD, &reqs[nreq++]);
    return nreq;
}

// after Waitall, this copies the received halo data into the ghost cell
// region of the extended arrays. the loop order matches pack_x/y/z so
// the flat buffer index lines up correctly.
void fill_ghost_cells(double **data) {
    for (int f = 0; f < F; f++) {
        int idx;
        // x-direction ghosts
        if (has_left) {
            idx = f * face_x;
            for (int dh = 0; dh < h; dh++)
                for (int z = 0; z < nz; z++)
                    for (int y = 0; y < ny; y++)
                        data[f][get_idx(-h + dh, y, z)] = recv_left[idx++];
        }
        if (has_right) {
            idx = f * face_x;
            for (int dh = 0; dh < h; dh++)
                for (int z = 0; z < nz; z++)
                    for (int y = 0; y < ny; y++)
                        data[f][get_idx(nx + dh, y, z)] = recv_right[idx++];
        }
        // y-direction ghosts
        if (has_down) {
            idx = f * face_y;
            for (int dh = 0; dh < h; dh++)
                for (int z = 0; z < nz; z++)
                    for (int x = 0; x < nx; x++)
                        data[f][get_idx(x, -h + dh, z)] = recv_down[idx++];
        }
        if (has_up) {
            idx = f * face_y;
            for (int dh = 0; dh < h; dh++)
                for (int z = 0; z < nz; z++)
                    for (int x = 0; x < nx; x++)
                        data[f][get_idx(x, ny + dh, z)] = recv_up[idx++];
        }
        // z-direction ghosts
        if (has_back) {
            idx = f * face_z;
            for (int dh = 0; dh < h; dh++)
                for (int y = 0; y < ny; y++)
                    for (int x = 0; x < nx; x++)
                        data[f][get_idx(x, y, -h + dh)] = recv_back[idx++];
        }
        if (has_front) {
            idx = f * face_z;
            for (int dh = 0; dh < h; dh++)
                for (int y = 0; y < ny; y++)
                    for (int x = 0; x < nx; x++)
                        data[f][get_idx(x, y, nz + dh)] = recv_front[idx++];
        }
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 13) {
        if (myrank == 0) printf("Usage: %s d ppn px py pz nx ny nz T seed F isovalue\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    // parse command line args
    int d = atoi(argv[1]);
    int ppn = atoi(argv[2]);
    px = atoi(argv[3]); py = atoi(argv[4]); pz = atoi(argv[5]);
    nx = atoi(argv[6]); ny = atoi(argv[7]); nz = atoi(argv[8]);
    int T = atoi(argv[9]);
    int seed = atoi(argv[10]);
    F = atoi(argv[11]);
    double isovalue = atof(argv[12]);

    // for d=7, stencil reaches 1 cell in each direction (h=1)
    // for d=13, reaches 2 cells (h=2), etc. formula: d = 6h+1
    h = (d - 1) / 6;
    arrSize = nx * ny * nz;
    // extended dimensions include h ghost cells on each side
    enx = nx + 2 * h; eny = ny + 2 * h; enz = nz + 2 * h;
    extSize = enx * eny * enz;

    // figure out this process's position in the 3D process grid
    int pi = myrank % px;
    int pj = (myrank / px) % py;
    int pk = myrank / (px * py);

    // find neighbor ranks, -1 means we're at the global boundary
    left = (pi > 0) ? myrank - 1 : -1;
    right = (pi < px - 1) ? myrank + 1 : -1;
    down = (pj > 0) ? myrank - px : -1;
    up = (pj < py - 1) ? myrank + px : -1;
    back = (pk > 0) ? myrank - px * py : -1;
    front = (pk < pz - 1) ? myrank + px * py : -1;
    has_left = (left >= 0); has_right = (right >= 0);
    has_down = (down >= 0); has_up = (up >= 0);
    has_back = (back >= 0); has_front = (front >= 0);

    // allocate extended arrays, calloc zeros the ghost regions
    double **data = (double **)malloc(F * sizeof(double *));
    double **data_new = (double **)malloc(F * sizeof(double *));
    for (int i = 0; i < F; i++) {
        data[i] = (double *)calloc(extSize, sizeof(double));
        data_new[i] = (double *)calloc(extSize, sizeof(double));
    }

    // initialize data as specified in the assignment
    // j is a flat counter 0..arrSize-1 used in the formula
    // we iterate z->y->x which matches the flat index ordering
    srand(seed);
    for (int i = 0; i < F; i++) {
        int j = 0;
        for (int z = 0; z < nz; z++)
            for (int y = 0; y < ny; y++)
                for (int x = 0; x < nx; x++, j++)
                    data[i][get_idx(x, y, z)] =
                        (double)rand() * (myrank + 1) / (110426.0 + i + j);
    }

    // halo face sizes per field (h layers of each face)
    face_x = h * ny * nz;
    face_y = nx * h * nz;
    face_z = nx * ny * h;

    // allocate send and recv buffers for all 6 faces, sized for F fields
    send_left = (double *)malloc(F * face_x * sizeof(double));
    send_right = (double *)malloc(F * face_x * sizeof(double));
    recv_left = (double *)malloc(F * face_x * sizeof(double));
    recv_right = (double *)malloc(F * face_x * sizeof(double));
    send_down = (double *)malloc(F * face_y * sizeof(double));
    send_up = (double *)malloc(F * face_y * sizeof(double));
    recv_down = (double *)malloc(F * face_y * sizeof(double));
    recv_up = (double *)malloc(F * face_y * sizeof(double));
    send_back = (double *)malloc(F * face_z * sizeof(double));
    send_front = (double *)malloc(F * face_z * sizeof(double));
    recv_back = (double *)malloc(F * face_z * sizeof(double));
    recv_front = (double *)malloc(F * face_z * sizeof(double));

    long long *my_count = (long long *)calloc(F, sizeof(long long));
    long long *total_count = (long long *)calloc(F, sizeof(long long));
    MPI_Request reqs[24]; // max 6 recv + 6 send = 12, but 24 to be safe
    int nreq;

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    // ---- Prep: compute first stencil S0 -> S1 outside the loop ----
    // We do this separately so that inside the main loop, each iteration
    // only needs ONE halo exchange (reused for both isovalue counting
    // and the next boundary stencil). This cuts total exchanges roughly in half.

    nreq = do_halo_exchange(data, reqs);

    // while halos are in flight, we can safely compute the interior stencil
    // because interior points (x in [h, nx-h), etc.) only access local data
    for (int f = 0; f < F; f++)
        for (int z = h; z < nz - h; z++)
            for (int y = h; y < ny - h; y++)
                for (int x = h; x < nx - h; x++) {
                    double sum = data[f][get_idx(x, y, z)];
                    int cnt = 1;
                    for (int dd = 1; dd <= h; dd++) {
                        sum += data[f][get_idx(x-dd, y, z)];
                        sum += data[f][get_idx(x+dd, y, z)];
                        sum += data[f][get_idx(x, y-dd, z)];
                        sum += data[f][get_idx(x, y+dd, z)];
                        sum += data[f][get_idx(x, y, z-dd)];
                        sum += data[f][get_idx(x, y, z+dd)];
                        cnt += 6;
                    }
                    data_new[f][get_idx(x, y, z)] = sum / cnt;
                }

    // now wait for halos and unpack into ghost cells
    MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    fill_ghost_cells(data);

    // boundary stencil for points near the edge of the local domain
    // these need ghost cell data from neighbors
    // at global boundaries (no neighbor), we just skip that direction
    // and divide by fewer neighbors as per the assignment
    for (int f = 0; f < F; f++)
        for (int z = 0; z < nz; z++)
            for (int y = 0; y < ny; y++)
                for (int x = 0; x < nx; x++) {
                    if (x >= h && x < nx-h && y >= h && y < ny-h && z >= h && z < nz-h)
                        continue; // already computed above
                    double sum = data[f][get_idx(x, y, z)];
                    int cnt = 1;
                    for (int dd = 1; dd <= h; dd++) {
                        if (x-dd >= 0 || has_left) { sum += data[f][get_idx(x-dd, y, z)]; cnt++; }
                        if (x+dd < nx || has_right) { sum += data[f][get_idx(x+dd, y, z)]; cnt++; }
                        if (y-dd >= 0 || has_down) { sum += data[f][get_idx(x, y-dd, z)]; cnt++; }
                        if (y+dd < ny || has_up) { sum += data[f][get_idx(x, y+dd, z)]; cnt++; }
                        if (z-dd >= 0 || has_back) { sum += data[f][get_idx(x, y, z-dd)]; cnt++; }
                        if (z+dd < nz || has_front) { sum += data[f][get_idx(x, y, z+dd)]; cnt++; }
                    }
                    data_new[f][get_idx(x, y, z)] = sum / cnt;
                }

    // swap: data now holds S1
    { double **tmp = data; data = data_new; data_new = tmp; }

    // ---- Main time-stepping loop ----
    // At the start of iteration t, data holds state S_t.
    // We exchange halos for S_t, then:
    //   - overlap interior stencil for S_{t+1} with the exchange
    //   - after halos arrive, count isovalues on S_t
    //   - compute boundary stencil for S_{t+1}
    //   - swap so data holds S_{t+1}
    // On the last iteration (t=T), we skip the stencil since we don't need S_{T+1}.
    for (int t = 1; t <= T; t++) {
        nreq = do_halo_exchange(data, reqs);

        // overlap interior stencil with halo exchange (skip on last step)
        if (t < T) {
            for (int f = 0; f < F; f++)
                for (int z = h; z < nz - h; z++)
                    for (int y = h; y < ny - h; y++)
                        for (int x = h; x < nx - h; x++) {
                            double sum = data[f][get_idx(x, y, z)];
                            int cnt = 1;
                            for (int dd = 1; dd <= h; dd++) {
                                sum += data[f][get_idx(x-dd, y, z)];
                                sum += data[f][get_idx(x+dd, y, z)];
                                sum += data[f][get_idx(x, y-dd, z)];
                                sum += data[f][get_idx(x, y+dd, z)];
                                sum += data[f][get_idx(x, y, z-dd)];
                                sum += data[f][get_idx(x, y, z+dd)];
                                cnt += 6;
                            }
                            data_new[f][get_idx(x, y, z)] = sum / cnt;
                        }
        }

        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        fill_ghost_cells(data);

        // isovalue counting using edge-crossing method
        // for each grid point, check if the isovalue lies between it and its
        // +x, +y, +z neighbors (sign change in (value - isovalue)).
        // we only check positive directions to avoid double counting edges.
        // also count nodes that sit exactly on the isovalue separately
        // since d0=0 makes the product zero (not caught by sign change check).
        for (int f = 0; f < F; f++) {
            long long count = 0;
            for (int z = 0; z < nz; z++)
                for (int y = 0; y < ny; y++)
                    for (int x = 0; x < nx; x++) {
                        double v0 = data[f][get_idx(x, y, z)];
                        double d0 = v0 - isovalue;

                        if (v0 == isovalue) count++;

                        if (x + 1 < nx || has_right) {
                            double v1 = data[f][get_idx(x+1, y, z)];
                            if (d0 * (v1 - isovalue) < 0.0) count++;
                        }
                        if (y + 1 < ny || has_up) {
                            double v1 = data[f][get_idx(x, y+1, z)];
                            if (d0 * (v1 - isovalue) < 0.0) count++;
                        }
                        if (z + 1 < nz || has_front) {
                            double v1 = data[f][get_idx(x, y, z+1)];
                            if (d0 * (v1 - isovalue) < 0.0) count++;
                        }
                    }
            my_count[f] = count;
        }

        // gather counts at root and print
        MPI_Reduce(my_count, total_count, F, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        if (myrank == 0) {
            for (int f = 0; f < F; f++) {
                printf("%lld", total_count[f]);
                if (f < F-1) printf(" ");
            }
            printf("\n");
        }

        // boundary stencil for next step (skip on last iteration)
        if (t < T) {
            for (int f = 0; f < F; f++)
                for (int z = 0; z < nz; z++)
                    for (int y = 0; y < ny; y++)
                        for (int x = 0; x < nx; x++) {
                            if (x >= h && x < nx-h && y >= h && y < ny-h && z >= h && z < nz-h)
                                continue;
                            double sum = data[f][get_idx(x, y, z)];
                            int cnt = 1;
                            for (int dd = 1; dd <= h; dd++) {
                                if (x-dd >= 0 || has_left) { sum += data[f][get_idx(x-dd, y, z)]; cnt++; }
                                if (x+dd < nx || has_right) { sum += data[f][get_idx(x+dd, y, z)]; cnt++; }
                                if (y-dd >= 0 || has_down) { sum += data[f][get_idx(x, y-dd, z)]; cnt++; }
                                if (y+dd < ny || has_up) { sum += data[f][get_idx(x, y+dd, z)]; cnt++; }
                                if (z-dd >= 0 || has_back) { sum += data[f][get_idx(x, y, z-dd)]; cnt++; }
                                if (z+dd < nz || has_front) { sum += data[f][get_idx(x, y, z+dd)]; cnt++; }
                            }
                            data_new[f][get_idx(x, y, z)] = sum / cnt;
                        }
            { double **tmp = data; data = data_new; data_new = tmp; }
        }
    }

    // get the max time across all processes (slowest one = actual wallclock)
    double end_time = MPI_Wtime();
    double my_time = end_time - start_time;
    double max_time;
    MPI_Reduce(&my_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (myrank == 0) printf("%lf\n", max_time);

    // cleanup
    for (int i = 0; i < F; i++) { free(data[i]); free(data_new[i]); }
    free(data); free(data_new);
    free(send_left); free(send_right); free(recv_left); free(recv_right);
    free(send_down); free(send_up); free(recv_down); free(recv_up);
    free(send_back); free(send_front); free(recv_back); free(recv_front);
    free(my_count); free(total_count);

    MPI_Finalize();
    return 0;
}
