#include <SDL2/SDL.h>
#include <SDL2/SDL_ttf.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 600
#define COLS 600
#define CELL_SIZE 1

int** aloca_matrice(int r, int c) {
    int* data = (int*)calloc(r * c, sizeof(int));
    int** array = (int**)malloc(r * sizeof(int*));
    for (int i = 0; i < r; i++) array[i] = &(data[i * c]);
    return array;
}

void elibereaza_matrice(int** array) {
    free(array[0]);
    free(array);
}

int main(int argc, char** argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int rows_per_proc = ROWS / size;
    int** local_grid = aloca_matrice(rows_per_proc + 2, COLS);
    int** next_grid = aloca_matrice(rows_per_proc + 2, COLS);

    // ----------------- INITIALIZARE RANDOM + SCATTER -----------------
    int* full_data = NULL;
    if (rank == 0) {
        srand(time(NULL));
        full_data = (int*)malloc(ROWS * COLS * sizeof(int));
        for (int i = 0; i < ROWS * COLS; i++) full_data[i] = rand() % 2;
    }

    MPI_Scatter(full_data, rows_per_proc * COLS, MPI_INT,
                &local_grid[1][0], rows_per_proc * COLS, MPI_INT,
                0, MPI_COMM_WORLD);

    // ----------------- TEST CORECTITUDINE BIT-CU-BIT -----------------
    if (ROWS <= 200 && COLS <= 200) {
        if (rank == 0)
            printf("\n=== TEST CORECTITUDINE BIT-CU-BIT (100 generatii) ===\n");

        // 1. Rank 0 rulează simularea serială
        int* serial_grid = NULL;
        int* serial_next = NULL;

        if (rank == 0) {
            serial_grid = (int*)malloc(ROWS * COLS * sizeof(int));
            serial_next = (int*)malloc(ROWS * COLS * sizeof(int));
            memcpy(serial_grid, full_data, ROWS * COLS * sizeof(int));

            for (int g = 0; g < 100; g++) {
                for (int i = 0; i < ROWS; i++) {
                    for (int j = 0; j < COLS; j++) {
                        int nb = 0;
                        for (int di = -1; di <= 1; di++)
                            for (int dj = -1; dj <= 1; dj++)
                                if (!(di == 0 && dj == 0)) {
                                    int ni = (i + di + ROWS) % ROWS;
                                    int nj = (j + dj + COLS) % COLS;
                                    nb += serial_grid[ni * COLS + nj];
                                }
                        serial_next[i * COLS + j] =
                            serial_grid[i * COLS + j] ? (nb == 2 || nb == 3) : (nb == 3);
                    }
                }
                memcpy(serial_grid, serial_next, ROWS * COLS * sizeof(int));
            }
        }

        // 2. TOATE procesele rulează simularea paralelă
        for (int gen_test = 0; gen_test < 100; gen_test++) {
            MPI_Request reqs[4];
            int up = (rank - 1 + size) % size;
            int down = (rank + 1) % size;

            MPI_Isend(local_grid[1], COLS, MPI_INT, up, 0, MPI_COMM_WORLD, &reqs[0]);
            MPI_Irecv(local_grid[rows_per_proc + 1], COLS, MPI_INT, down, 0, MPI_COMM_WORLD, &reqs[1]);
            MPI_Isend(local_grid[rows_per_proc], COLS, MPI_INT, down, 1, MPI_COMM_WORLD, &reqs[2]);
            MPI_Irecv(local_grid[0], COLS, MPI_INT, up, 1, MPI_COMM_WORLD, &reqs[3]);
            MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

            for (int i = 1; i <= rows_per_proc; i++) {
                for (int j = 0; j < COLS; j++) {
                    int nb = 0;
                    for (int ni = -1; ni <= 1; ni++)
                        for (int nj = -1; nj <= 1; nj++)
                            if (!(ni == 0 && nj == 0) &&
                                local_grid[i + ni][(j + nj + COLS) % COLS])
                                nb++;
                    next_grid[i][j] =
                        local_grid[i][j] ? (nb == 2 || nb == 3) : (nb == 3);
                }
            }

            for (int i = 1; i <= rows_per_proc; i++)
                for (int j = 0; j < COLS; j++)
                    local_grid[i][j] = next_grid[i][j];
        }

        // 3. Rank 0 colectează rezultatul paralel
        int* parallel_full = NULL;
        if (rank == 0)
            parallel_full = (int*)malloc(ROWS * COLS * sizeof(int));

        MPI_Gather(&local_grid[1][0], rows_per_proc * COLS, MPI_INT,
                   parallel_full, rows_per_proc * COLS, MPI_INT,
                   0, MPI_COMM_WORLD);

        // 4. Rank 0 face comparația finală
        if (rank == 0) {
            int identical = memcmp(serial_grid, parallel_full,
                                   ROWS * COLS * sizeof(int)) == 0;

            if (identical)
                printf("Rezultat: PERFECT IDENTIC cu versiunea seriala ✔️\n");
            else
                printf("Rezultat: DIFERIT fata de versiunea seriala ❌\n");

            free(serial_grid);
            free(serial_next);
            free(parallel_full);
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    if (rank == 0 && full_data) free(full_data);

    // ----------------- INITIALIZARE SDL -----------------
    SDL_Window* window = NULL;
    SDL_Renderer* renderer = NULL;
    TTF_Font* font = NULL;

    if (rank == 0) {
        SDL_Init(SDL_INIT_VIDEO);
        TTF_Init();
        window = SDL_CreateWindow("Game of Life MPI - Master SIC",
                                  SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                  COLS * CELL_SIZE, ROWS * CELL_SIZE,
                                  SDL_WINDOW_SHOWN);
        renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
        font = TTF_OpenFont("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18);
    }

    int quit = 0, paused = 0, gen = 0;
    const int max_gens = 100;
    double start_time = MPI_Wtime();

    // ----------------- BUCLE PRINCIPALA MPI + SDL -----------------
    while (gen < max_gens && !quit) {
        if (rank == 0) {
            SDL_Event e;
            while (SDL_PollEvent(&e)) {
                if (e.type == SDL_QUIT) quit = 1;
                if (e.type == SDL_KEYDOWN && e.key.keysym.sym == SDLK_SPACE) {
                    paused = !paused;
                    if (paused) printf("PAUZA la generatia %d\n", gen);
                    else printf("RELUARE simulare\n");
                }
            }
        }

        MPI_Bcast(&quit, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&paused, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (quit) break;

        if (paused) {
            if (rank == 0) {
                if (font) {
                    SDL_Color red = {255, 0, 0, 255};
                    SDL_Surface* surf = TTF_RenderText_Solid(font,
                        "PAUZA - [SPACE] pentru reluare", red);
                    SDL_Texture* tex = SDL_CreateTextureFromSurface(renderer, surf);
                    SDL_Rect textRect = {10, 35, surf->w, surf->h};
                    SDL_RenderCopy(renderer, tex, NULL, &textRect);
                    SDL_RenderPresent(renderer);
                    SDL_FreeSurface(surf);
                    SDL_DestroyTexture(tex);
                }
                SDL_Delay(100);
            }
            continue;
        }

        MPI_Request reqs[4];
        int up = (rank - 1 + size) % size;
        int down = (rank + 1) % size;

        MPI_Isend(local_grid[1], COLS, MPI_INT, up, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(local_grid[rows_per_proc + 1], COLS, MPI_INT, down, 0, MPI_COMM_WORLD, &reqs[1]);
        MPI_Isend(local_grid[rows_per_proc], COLS, MPI_INT, down, 1, MPI_COMM_WORLD, &reqs[2]);
        MPI_Irecv(local_grid[0], COLS, MPI_INT, up, 1, MPI_COMM_WORLD, &reqs[3]);
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

        for (int i = 1; i <= rows_per_proc; i++) {
            for (int j = 0; j < COLS; j++) {
                int nb = 0;
                for (int ni = -1; ni <= 1; ni++)
                    for (int nj = -1; nj <= 1; nj++)
                        if (!(ni == 0 && nj == 0) &&
                            local_grid[i + ni][(j + nj + COLS) % COLS])
                            nb++;
                next_grid[i][j] =
                    local_grid[i][j] ? (nb == 2 || nb == 3) : (nb == 3);
            }
        }

        for (int i = 1; i <= rows_per_proc; i++)
            for (int j = 0; j < COLS; j++)
                local_grid[i][j] = next_grid[i][j];

        gen++;

        if (rank == 0) {
            int* full_display = (int*)malloc(ROWS * COLS * sizeof(int));
            MPI_Gather(&local_grid[1][0], rows_per_proc * COLS, MPI_INT,
                       full_display, rows_per_proc * COLS, MPI_INT,
                       0, MPI_COMM_WORLD);

            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
            SDL_RenderClear(renderer);
            SDL_SetRenderDrawColor(renderer, 0, 255, 0, 255);

            for (int i = 0; i < ROWS; i++)
                for (int j = 0; j < COLS; j++)
                    if (full_display[i * COLS + j]) {
                        SDL_Rect r = {j * CELL_SIZE, i * CELL_SIZE,
                                      CELL_SIZE, CELL_SIZE};
                        SDL_RenderFillRect(renderer, &r);
                    }

            if (font) {
                char info[128];
                sprintf(info, "Gen: %d / %d | Timp: %.2f s | P: %d",
                        gen, max_gens, MPI_Wtime() - start_time, size);
                SDL_Color white = {255, 255, 255, 255};
                SDL_Surface* surf = TTF_RenderText_Solid(font, info, white);
                SDL_Texture* tex = SDL_CreateTextureFromSurface(renderer, surf);
                SDL_Rect textRect = {10, 10, surf->w, surf->h};
                SDL_RenderCopy(renderer, tex, NULL, &textRect);
                SDL_FreeSurface(surf);
                SDL_DestroyTexture(tex);
            }

            SDL_RenderPresent(renderer);
            free(full_display);
            SDL_Delay(10);
        } else {
            MPI_Gather(&local_grid[1][0], rows_per_proc * COLS, MPI_INT,
                       NULL, 0, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }

    // ----------------- MODUL STATISTIC FINAL -----------------
    if (rank == 0) {
        int* final_state = (int*)malloc(ROWS * COLS * sizeof(int));
        MPI_Gather(&local_grid[1][0], rows_per_proc * COLS, MPI_INT,
                   final_state, rows_per_proc * COLS, MPI_INT,
                   0, MPI_COMM_WORLD);

        int live_cells = 0;
        for (int i = 0; i < ROWS * COLS; i++)
            if (final_state[i] == 1) live_cells++;

        float density = (float)live_cells / (ROWS * COLS) * 100.0f;

        printf("\n============================================\n");
        printf("   RAPORT STATISTIC POST-SIMULARE \n");
        printf("============================================\n");
        printf("Generatii rulate:    %d\n", gen);
        printf("Celule vii la final: %d\n", live_cells);
        printf("Densitate ocupare:   %.2f%%\n", density);
        printf("--------------------------------------------\n");

        if (density == 0)
            printf("Verdict final: EXTINCTIE TOTALA\n");
        else if (density < 2.0)
            printf("Verdict final: STAZA (Populatie extrem de redusa)\n");
        else if (density < 10.0)
            printf("Verdict final: ECHILIBRU BIOLOGIC\n");
        else
            printf("Verdict final: EXPANSIUNE / SUPRAPOPULARE\n");

        printf("Timp total executie: %f secunde\n", MPI_Wtime() - start_time);
        printf("============================================\n");

        free(final_state);

        if (font) TTF_CloseFont(font);
        TTF_Quit();
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
    } else {
        MPI_Gather(&local_grid[1][0], rows_per_proc * COLS, MPI_INT,
                   NULL, 0, MPI_INT, 0, MPI_COMM_WORLD);
    }

    elibereaza_matrice(local_grid);
    elibereaza_matrice(next_grid);
    MPI_Finalize();
    return 0;
}
