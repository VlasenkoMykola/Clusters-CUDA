#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <sstream>
#include <random>
#include <stdexcept>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <cmath>
#include <chrono>

// \ - це line continuation щоб макрос був реально одним рядком при компіляції

#define CUDA_CHECK(call)                                                         \
    do {                                                                         \
        cudaError_t err = (call);                                                \
        if (err != cudaSuccess) {                                                \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__        \
                      << " : " << cudaGetErrorString(err) << std::endl;         \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                        \
    } while (0)


//Зчитування файлу MatrixMarket (coordinate) одразу у матрицю (row-major)
std::vector<double> read_matrix_market(const std::string &filename,
                                             int &n_rows,
                                             int &n_cols,
                                             int &nnz_out)
{
    std::ifstream input(filename);
    if (!input) {
        throw std::runtime_error("Cannot open file: " + filename);
    }

    std::string line;

    //Перший рядок повинен починатися з "%%MatrixMarket"
    if (!std::getline(input, line)) {
        throw std::runtime_error("Empty file or read error");
    }
    if (line.rfind("%%MatrixMarket", 0) != 0) {
        throw std::runtime_error("Not a MatrixMarket file");
    }

    //Пропускаємо рядки-коментарі ('%')
    do {
        if (!std::getline(input, line)) {
            throw std::runtime_error("Unexpected EOF while reading header");
        }
    } while (!line.empty() && line[0] == '%');

    //Зчитуємо розміри: num_rows num_cols num_nonzeros
    int num_rows = 0, num_cols = 0, num_nonzeros = 0;
    {
        std::istringstream header_stream(line);
        if (!(header_stream >> num_rows >> num_cols >> num_nonzeros)) {
            throw std::runtime_error("Failed to read matrix size line");
        }
    }

    n_rows  = num_rows;
    n_cols  = num_cols;
    nnz_out = num_nonzeros;

    //Ініціалізуємо матрицю нулями
    std::vector<double> A(static_cast<size_t>(num_rows) * num_cols, 0.0);

    //Зчитуємо трійки (row, col, value) і кладемо в A
    for (int k = 0; k < num_nonzeros; ++k) {
        int row_idx_1, col_idx_1;
        double val;
        if (!(input >> row_idx_1 >> col_idx_1 >> val)) {
            throw std::runtime_error("Error reading matrix entry");
        }

        //Перехід до індексації з нуля
        int i = row_idx_1 - 1;
        int j = col_idx_1 - 1;
        if (i < 0 || i >= num_rows || j < 0 || j >= num_cols) {
            throw std::runtime_error("Index out of range in matrix entries");
        }

        //Для даної лабораторної достатньо просто присвоїти (без урахування дублюючих елементів)
        A[static_cast<size_t>(i) * num_cols + j] = val;
    }

    return A;
}

//множення матриця-вектор на CPU: y = A * x (row-major, n x n)
void matvec_cpu(const std::vector<double> &A,
                      const std::vector<double> &x,
                      std::vector<double> &y,
                      int n)
{
    y.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        const double *Ai = &A[static_cast<size_t>(i) * n];
        for (int j = 0; j < n; ++j) {
            sum += Ai[j] * x[j];
        }
        y[i] = sum;
    }
}

//Обчислення розміру вектора похибки r = A x − b (евклідова норма)
double residual_norm(const std::vector<double> &A,
                           const std::vector<double> &x,
                           const std::vector<double> &b,
                           int n)
{
    std::vector<double> Ax(n);
    matvec_cpu(A, x, Ax, n);

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = Ax[i] - b[i];  //компонент i вектора r = A x - b
        sum += d * d;
    }
    return std::sqrt(sum);       //sqrt(r[0]^2 + ... + r[n-1]^2)
}

//Запис вектора у текстовий файл (одне значення на рядок)
void write_vector_to_file(const std::string &filename,
                          const std::vector<double> &x)
{
    std::ofstream out(filename.c_str());
    if (!out) {
        std::cerr << "Warning: could not open file '" << filename
                  << "' for writing solution vector.\n";
        return;
    }
    for (size_t i = 0; i < x.size(); ++i) {
        out << x[i] << "\n";
    }
}

//Послідовне (однопотокове) обернення матриці на CPU (метод Гауса–Жордана)
bool invert_matrix_cpu(const std::vector<double> &A_in,
                       std::vector<double> &A_inv,
                       int n)
{
    const double EPS = 1e-14;

    std::vector<double> A = A_in;
    A_inv.assign(static_cast<size_t>(n) * n, 0.0);

    //A_inv ← одинична матриця
    for (int i = 0; i < n; ++i) {
        A_inv[static_cast<size_t>(i) * n + i] = 1.0;
    }

    for (int k = 0; k < n; ++k) {
        double pivot = A[static_cast<size_t>(k) * n + k];
        if (std::fabs(pivot) < EPS) {
            std::cerr << "CPU: zero or tiny pivot at row " << k
                      << ", pivot = " << pivot << "\n";
            return false;
        }

        //Нормалізація піводрядка
        for (int j = 0; j < n; ++j) {
            A[static_cast<size_t>(k) * n + j]    /= pivot;
            A_inv[static_cast<size_t>(k) * n + j] /= pivot;
        }

        //Обнулення стовпця k в інших рядках
        for (int i = 0; i < n; ++i) {
            if (i == k) continue;
            double factor = A[static_cast<size_t>(i) * n + k];
            if (factor == 0.0) continue;

            for (int j = 0; j < n; ++j) {
                A[static_cast<size_t>(i) * n + j]    -= factor * A[static_cast<size_t>(k) * n + j];
                A_inv[static_cast<size_t>(i) * n + j] -= factor * A_inv[static_cast<size_t>(k) * n + j];
            }
        }
    }

    return true;
}

//Константа для розміру блоку в одно-вимірному запуску CUDA
const int BLOCK_SIZE_1D = 256;

//CUDA-ядро: запис одиничної матриці у M (розмір n x n)
__global__
void set_identity_kernel(double *M, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) {
        M[i * n + j] = (i == j) ? 1.0 : 0.0;
    }
}

//CUDA-ядро: нормалізація піводрядка k (A[k,*] і Inv[k,*] /= pivot)
__global__
void normalize_pivot_row_kernel(double *A, double *Inv,
                                int n, int k, double pivot)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        A[k * n + j]    /= pivot;
        Inv[k * n + j]  /= pivot;
    }
}

//CUDA-ядро: обнулення стовпця k у всіх рядках i != k
__global__
void eliminate_column_kernel(double *A, double *Inv, int n, int k)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && j < n) {
        if (i == k) return;

        double factor = A[i * n + k];
        if (factor == 0.0) return;

        A[i * n + j]   -= factor * A[k * n + j];
        Inv[i * n + j] -= factor * Inv[k * n + j];
    }
}

//Паралельне обернення матриці A на GPU (CUDA)
bool invert_matrix_gpu(const std::vector<double> &A_in,
                       std::vector<double> &A_inv_out,
                       int n,
                       double &time_ms)
{
    const double EPS = 1e-14;

    double *d_A  = nullptr;
    double *d_Inv = nullptr;

    size_t bytes = static_cast<size_t>(n) * n * sizeof(double);

    CUDA_CHECK(cudaMalloc((void**)&d_A,   bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_Inv, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, A_in.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block2D(16, 16);
    dim3 grid2D((n + block2D.x - 1) / block2D.x,
                (n + block2D.y - 1) / block2D.y);

    set_identity_kernel<<<grid2D, block2D>>>(d_Inv, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaEventRecord(ev_start));

    //Основний цикл по піводах k (0..n-1)
    for (int k = 0; k < n; ++k) {
        double pivot;
        CUDA_CHECK(cudaMemcpy(&pivot, d_A + static_cast<size_t>(k) * n + k,
                              sizeof(double), cudaMemcpyDeviceToHost));
        if (std::fabs(pivot) < EPS) {
            std::cerr << "GPU: zero or tiny pivot at row " << k
                      << ", pivot = " << pivot << "\n";
            CUDA_CHECK(cudaEventRecord(ev_stop));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_stop);
            cudaFree(d_A);
            cudaFree(d_Inv);
            return false;
        }

        int grid1D = (n + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D;
        normalize_pivot_row_kernel<<<grid1D, BLOCK_SIZE_1D>>>(d_A, d_Inv, n, k, pivot);
        CUDA_CHECK(cudaDeviceSynchronize());

        eliminate_column_kernel<<<grid2D, block2D>>>(d_A, d_Inv, n, k);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
    time_ms = static_cast<double>(elapsed_ms);

    A_inv_out.assign(static_cast<size_t>(n) * n, 0.0);
    CUDA_CHECK(cudaMemcpy(A_inv_out.data(), d_Inv, bytes, cudaMemcpyDeviceToHost));

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_A);
    cudaFree(d_Inv);

    return true;
}

//Головна функція: запускаємо послідовний (CPU) та паралельний (GPU) варіанти
int main(int argc, char **argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " matrix.mtx\n";
        return 1;
    }

    std::string filename = argv[1];

    //Зчитуємо матрицю A
    int n_rows = 0, n_cols = 0, nnz = 0;
    std::vector<double> A;
    try {
        A = read_matrix_market(filename, n_rows, n_cols, nnz);
    } catch (const std::exception &e) {
        std::cerr << "Error while reading matrix: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "Matrix loaded: "
              << n_rows << " x " << n_cols
              << ", nnz = " << nnz << std::endl;

    if (n_rows != n_cols) {
        std::cerr << "Matrix must be square to invert.\n";
        return 1;
    }
    int n = n_rows;

    //Генеруємо випадковий вектор b
    std::vector<double> b(n);
    std::mt19937_64 rng(static_cast<unsigned long>(std::time(nullptr)));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        b[i] = dist(rng);
    }

    //Послідовний (CPU, однопотоковий) варіант
    std::vector<double> A_inv_cpu;
    bool   ok_cpu      = false;
    double time_cpu_ms = 0.0;

    {
        auto t1 = std::chrono::high_resolution_clock::now();
        ok_cpu = invert_matrix_cpu(A, A_inv_cpu, n);
        auto t2 = std::chrono::high_resolution_clock::now();
        time_cpu_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    }

    if (!ok_cpu) {
        std::cerr << "CPU inversion failed (singular or ill-conditioned matrix?).\n";
        return 1;
    }

    std::vector<double> x_cpu(n);
    matvec_cpu(A_inv_cpu, b, x_cpu, n);  //x = A^{-1} b (CPU)

    double res_cpu = residual_norm(A, x_cpu, b, n);

    std::cout << "\nПОСЛІДОВНИЙ ВАРІАНТ (CPU, однопотоковий)\n";
    std::cout << "Обчислення x = A^{-1} b на CPU:\n";
    std::cout << "  час обернення матриці A (CPU) = " << time_cpu_ms << " ms\n";
    std::cout << "  контроль точності: розмір вектора похибки A*x - b = "
              << res_cpu << "\n";

    write_vector_to_file("x_cpu.txt", x_cpu);
    std::cout << "  повний вектор розв'язку x (CPU) записано у файл: x_cpu.txt\n";

    //Паралельний (GPU, CUDA) варіант
    std::vector<double> A_inv_gpu;
    bool   ok_gpu      = false;
    double time_gpu_ms = 0.0;

    ok_gpu = invert_matrix_gpu(A, A_inv_gpu, n, time_gpu_ms);
    if (!ok_gpu) {
        std::cerr << "GPU inversion failed (singular or ill-conditioned matrix?).\n";
        return 1;
    }

    std::vector<double> x_gpu(n);
    matvec_cpu(A_inv_gpu, b, x_gpu, n);  //x = A^{-1} b (GPU-варіант A^{-1})

    double res_gpu = residual_norm(A, x_gpu, b, n);

    std::cout << "\nПАРАЛЕЛЬНИЙ ВАРІАНТ (GPU, CUDA)\n";
    std::cout << "Обчислення x = A^{-1} b на GPU:\n";
    std::cout << "  час обернення матриці A (GPU) = " << time_gpu_ms << " ms\n";
    std::cout << "  контроль точності: розмір вектора похибки A*x - b = "
              << res_gpu << "\n";

    write_vector_to_file("x_gpu.txt", x_gpu);
    std::cout << "  повний вектор розв'язку x (GPU) записано у файл: x_gpu.txt\n";

    //Порівняння результатів
    double max_diff_x = 0.0;
    for (int i = 0; i < n; ++i) {
        max_diff_x = std::max(max_diff_x, std::fabs(x_cpu[i] - x_gpu[i]));
    }

    std::cout << "\nПОРІВНЯННЯ РЕЗУЛЬТАТІВ CPU та GPU\n";
    std::cout << "Максимальна різниця між компонентами x_CPU та x_GPU = "
              << max_diff_x << "\n";

    if (time_gpu_ms > 0.0) {
        std::cout << "Прискорення (час_CPU / час_GPU) = "
                  << (time_cpu_ms / time_gpu_ms) << "\n";
    }

    int to_print = std::min(n, 10);
    std::cout << "\nПерші " << to_print
              << " компонент розв'язку x (GPU):\n";
    for (int i = 0; i < to_print; ++i) {
        std::cout << "  x[" << i << "] = " << x_gpu[i] << "\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
